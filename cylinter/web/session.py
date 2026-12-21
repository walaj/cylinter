"""State behind the browser interface: cells, images, cutoffs, checkpoints.

Nothing here knows about HTTP. The numbers shown in the browser follow the
same rules as the napari modules, and filtering itself is done by the
modules' own apply_*_cutoffs() functions.
"""

import json
import logging
import math
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet
import yaml
from matplotlib.figure import Figure
from natsort import natsorted

from ..modules.aggregateData import aggregateData
from ..modules.areaFilter import apply_area_cutoffs, areaFilter
from ..modules.clustering import clustering
from ..modules.curateThumbnails import curateThumbnails
from ..modules.cycleCorrelation import (
    apply_cycle_cutoffs, compute_cycle_ratio, cycleCorrelation,
    find_dna_cycles, melt_last_ratio
)
from ..modules.intensityFilter import apply_intensity_cutoffs, intensityFilter
from ..modules.gating import gating
from ..modules.logTransform import logTransform
from ..modules.metaQC import metaQC
from ..modules.PCA import PCA
from ..modules.pruneOutliers import (
    apply_pruning, plot_facets, pruneOutliers
)
from ..modules.selectROIs import (
    GlobalState, apply_roi_selections, artifact_polygons, selectROIs
)
from ..modules.setContrast import setContrast
from ..pipeline import save_checkpoint
from ..utils import (
    TIFF_LOCK,
    compute_gmm, get_filepath, image_shape, input_check,
    marker_channel_number, open_tiff, prune_outliers, read_markers,
    reorganize_dfcolumns,
    single_channel_pyramid, sort_qc_report
)
from . import regions
from .cache import once_per_key
from .clusters import Clusters
from .contrast import Contrast
from .embedding import Embedding
from .gates import Gates
from .regions import ArtifactFiles, Draft, Selection, UserError
from .results import Results

logger = logging.getLogger(__name__)

TILE_SIZE = 512
AUTOMATED = 'Automated ROI Selections (neg.)'


@dataclass(frozen=True)
class Step:
    module: Callable
    label: str
    input_module: str
    kind: str = 'cutoffs'  # or 'regions', 'percentiles', 'clusters',
                           # 'contrast', 'gates', 'embedding' or 'results'
    axis_label: str = ''
    bins_setting: str = ''

    @property
    def name(self):
        return self.module.__name__


STEPS = OrderedDict((step.name, step) for step in (
    Step(selectROIs, 'Regions', 'aggregateData', kind='regions'),
    Step(intensityFilter, 'Intensity filter', 'selectROIs',
         axis_label='log mean counterstain intensity',
         bins_setting='numBinsIntensity'),
    Step(areaFilter, 'Area filter', 'intensityFilter',
         axis_label='log segmentation area', bins_setting='numBinsArea'),
    Step(cycleCorrelation, 'Cycle correlation', 'areaFilter',
         bins_setting='numBinsCorrelation'),
    Step(pruneOutliers, 'Outliers', 'logTransform', kind='percentiles'),
    Step(metaQC, 'Cluster check', 'pruneOutliers', kind='clusters'),
    Step(setContrast, 'Contrast', 'PCA', kind='contrast'),
    Step(gating, 'Gating', 'setContrast', kind='gates'),
    Step(clustering, 'Clustering', 'gating', kind='embedding'),
    # also runs clustermap and frequencyStats, which come before it
    Step(curateThumbnails, 'Results', 'clustering', kind='results'),
))

# modules without choices: {module: the one before it}
AUTOMATIC = {logTransform: 'cycleCorrelation', PCA: 'metaQC'}


@dataclass(frozen=True)
class Cells:
    x: np.ndarray
    y: np.ndarray
    raw: pd.Series = None  # the column (or ratio) that a filter is based on


def gaussian(x, y):
    """Recover a bell curve from its samples, so it can be drawn at any zoom.

    compute_gmm() samples each component at 100 points of the full data
    range, which is too coarse once the browser zooms in.
    """
    i = int(np.clip(np.argmax(y), 1, len(y) - 2))
    if not (np.asarray(y[i - 1:i + 2]) > 0).all():
        return None
    left, middle, right = np.log(y[i - 1:i + 2])  # a parabola
    step = x[i + 1] - x[i]
    curvature = (left - 2 * middle + right) / step**2
    if not curvature < 0:
        return None
    slope = (right - left) / (2 * step)
    return {'mean': float(x[i] - slope / curvature),
            'sd': float(np.sqrt(-1 / curvature)),
            'peak': float(np.exp(middle - slope**2 / (2 * curvature)))}


class Session:

    def __init__(self, config, config_path):
        self.config = config
        self.config_path = str(config_path)
        self.report_path = os.path.join(config.outDir, 'cylinter_report.yml')
        self.record_path = os.path.join(config.outDir, 'web_state.json')
        self.roi_dir = os.path.join(config.outDir, 'ROIs')
        self.artifact_files = ArtifactFiles(
            os.path.join(self.roi_dir, 'masks', 'classical'))
        self.drafts = {}  # sample: Draft
        self.lock = threading.RLock()  # guards the report, record and job
        self.job = None

        self.layout, markers_path = input_check(config)
        self.markers, self.abx_channels = read_markers(
            markers_filepath=markers_path,
            counterstain_channel=config.counterstainChannel,
            markers_to_exclude=config.markersToExclude, data=None
        )
        self.roi_key = ('Manual ROI Selections (neg.)' if config.delintMode
                        else 'Manual ROI Selections (pos.)')
        self.clusters = Clusters(self)
        self.contrast = Contrast(self)
        self.gates = Gates(self)
        self.embedding = Embedding(self)
        self.results = Results(self)

    def import_cells(self):
        """Run aggregateData (not interactive) if nothing has been run yet."""
        if self._mtime('aggregateData') or self._mtime('selectROIs'):
            return
        logger.info('Importing cell data')
        os.makedirs(self.config.outDir, exist_ok=True)
        save_checkpoint(aggregateData(None, self.config, self.config),
                        self.config, aggregateData)

    def run_automatic(self, module):
        """Run a module that has no choices, if its output is out of date."""
        before = AUTOMATIC[module]
        source = self._mtime(before)
        if source and (self._mtime(module.__name__) or 0) < source:
            logger.info('Running %s', module.__name__)
            data = pd.read_parquet(self.checkpoint(before))
            save_checkpoint(module(data, self.config, self.config),
                            self.config, module)

    # ---------------------------------------------------------------- files

    def checkpoint(self, module_name):
        return self.config.checkpoint_path / f'{module_name}.parquet'

    def _mtime(self, module_name):
        try:
            return self.checkpoint(module_name).stat().st_mtime_ns
        except FileNotFoundError:
            return None

    def _read_report(self):
        try:
            with open(self.report_path) as f:
                return yaml.safe_load(f) or {}
        except FileNotFoundError:
            raise UserError(
                f'{self.report_path} is missing. Run CyLinter from the '
                'aggregateData module to create it.'
            ) from None

    def _read_record(self):
        try:
            with open(self.record_path) as f:
                return json.load(f)
        except (FileNotFoundError, ValueError):
            return {}

    @staticmethod
    def _replace_file(path, text):
        tmp = f'{path}.tmp'
        with open(tmp, 'w') as f:
            f.write(text)
        os.replace(tmp, path)

    # ---------------------------------------------------------------- cells

    @once_per_key(maxsize=4)
    def _cells(self, step_name, mtime):
        """The step's input cells: only the columns shown in the browser."""
        step = STEPS[step_name]
        path = self.checkpoint(step.input_module)
        x, y = self.config.xCoordinateCol, self.config.yCoordinateCol
        columns = self._raw_columns(step, path)
        df = pd.read_parquet(
            path, columns=list(dict.fromkeys(['Sample', x, y, *columns])))
        if len(columns) == 2:
            df['ratio'] = compute_cycle_ratio(df, *columns)
            columns = ['ratio']
        return {
            str(sample): Cells(
                group[x].to_numpy(), group[y].to_numpy(),
                group[columns[0]] if columns else None
            )
            for sample, group in df.groupby('Sample', sort=False, observed=True)
        }

    def _raw_columns(self, step, path):
        counterstain = self.config.counterstainChannel
        if step.kind != 'cutoffs':
            return []
        if step.name == 'areaFilter':
            return ['Area']
        if step.name == 'intensityFilter':
            return [counterstain]
        names = pyarrow.parquet.read_schema(path).names
        return [counterstain, find_dna_cycles(names, counterstain)[1]]

    def _filter_values(self, step_name, cells):
        """Exactly the numbers that the step compares with its cutoffs."""
        if step_name == 'cycleCorrelation':
            return cells.raw
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.log(cells.raw)

    def input_mtime(self, step_name):
        step = STEPS[step_name]
        mtime = self._mtime(step.input_module)
        if mtime is None:
            raise UserError(
                f'The {step.input_module} checkpoint does not exist yet. '
                f'Run that step first.'
            )
        return mtime

    def _step_cells(self, step_name):
        mtime = self.input_mtime(step_name)
        return self._cells(step_name, mtime), mtime

    @once_per_key(maxsize=32)
    def _names(self, module_name, mtime):
        samples = pd.read_parquet(
            self.checkpoint(module_name), columns=['Sample'])['Sample']
        return natsorted(map(str, samples.unique()))

    def sample_names(self, step_name):
        """Samples with cells in this step; much faster than _step_cells()."""
        return self._names(STEPS[step_name].input_module,
                           self.input_mtime(step_name))

    def _sample_cells(self, step_name, sample):
        cells, mtime = self._step_cells(step_name)
        if sample not in cells:
            raise UserError(f'Sample {sample} has no cells in this step.')
        return cells[sample], mtime

    def cells(self, step_name, sample):
        """Bytes: n float64 values, then n float32 (x, y).

        For filters the values are those compared with the cutoffs, in
        ascending order. Sorting makes the kept cells one contiguous run, so
        the browser can count and draw them exactly, for any cutoff, without
        the server. For regions they are unused.
        """
        cells, _ = self._sample_cells(step_name, sample)
        x, y = cells.x, cells.y
        if cells.raw is None:
            values = np.zeros(len(x))
        else:
            values = self._filter_values(step_name, cells).to_numpy('float64')
            order = np.argsort(values, kind='stable')  # NaN last
            x, y, values = x[order], y[order], values[order]
        xy = np.column_stack([x, y]).astype('<f4')
        return values.astype('<f8').tobytes() + xy.tobytes()

    def histogram(self, step_name, sample):
        values = self._histogram_values(step_name, sample)
        counts, edges = np.histogram(values, bins=self._bins(step_name))
        return {'counts': counts.tolist(), 'edges': edges.tolist()}

    def _bins(self, step_name):
        return getattr(self.config, STEPS[step_name].bins_setting)

    def _histogram_values(self, step_name, sample):
        cells, _ = self._sample_cells(step_name, sample)
        if step_name == 'cycleCorrelation':
            return cells.raw
        # the napari modules add 0.001 before the log for the histogram and
        # GMM (but not when filtering)
        return np.log(cells.raw + 0.001)

    def gmm(self, step_name, sample):
        _, mtime = self._sample_cells(step_name, sample)
        return self._gmm(step_name, sample, mtime)

    @once_per_key(maxsize=512)
    def _gmm(self, step_name, sample, mtime):
        """Suggested cutoffs and mixture curves, from the shared GMM code."""
        values = self._histogram_values(step_name, sample)
        edges = np.histogram_bin_edges(values, bins=self._bins(step_name))
        if len(values) < 2:  # too few for a model; equal cutoffs keep all
            return {'cutoffs': [float(edges.min())] * 2, 'curves': []}
        ax = Figure().subplots()
        lower, upper = compute_gmm(
            data=values.values.reshape(-1, 1),
            x_min=edges.min(), x_max=edges.max(), ax=ax
        )
        return {
            'cutoffs': [float(lower), float(upper)],
            'curves': [c for line in ax.get_lines()
                       if (c := gaussian(*line.get_data()))],
        }

    # ------------------------------------------------------------- outliers
    #
    # Markers are pruned in order, so the cells shown for a marker are those
    # that survive the saved cutoffs of the markers before it.

    @once_per_key(maxsize=1)
    def _prune_table(self, mtime):
        config = self.config
        return pd.read_parquet(
            self.checkpoint('logTransform'),
            columns=list(dict.fromkeys([
                'Sample', config.xCoordinateCol, config.yCoordinateCol, 'Area'
            ]))
        ).reset_index(drop=True)

    @once_per_key(maxsize=4)
    def _marker_values(self, marker, mtime):
        return pd.read_parquet(
            self.checkpoint('logTransform'), columns=[marker]
        )[marker].to_numpy()

    @once_per_key(maxsize=256)
    def _survivors(self, pruned, mtime):
        """Packed bits: the cells left after ((marker, lower, upper), ...)."""
        table = self._prune_table(mtime)
        if not pruned:
            return np.packbits(np.ones(len(table), dtype=bool))
        rows = self._unpack(self._survivors(pruned[:-1], mtime), len(table))
        marker = pruned[-1][0]
        left = prune_outliers(pd.DataFrame({
            'Sample': table['Sample'].iloc[rows],
            marker: self._marker_values(marker, mtime)[rows]
        }, index=rows), [pruned[-1]])
        alive = np.zeros(len(table), dtype=bool)
        alive[left.index] = True
        return np.packbits(alive)

    @staticmethod
    def _unpack(bits, count):
        return np.flatnonzero(np.unpackbits(bits, count=count))

    def _pruned_before(self, marker, choices):
        """Saved cutoffs that remove cells before this marker's turn."""
        before = self.abx_channels[:self.abx_channels.index(marker)]
        return tuple((ch, *choices[ch]) for ch in before
                     if choices[ch] not in (None, [0.0, 100.0]))

    def _marker_cells(self, marker):
        """(table rows, values) of the cells that the marker's cutoffs see."""
        if marker not in self.abx_channels:
            raise UserError(f'Unknown marker {marker}.')
        mtime = self.input_mtime('pruneOutliers')
        choices = self._choices('pruneOutliers', self.abx_channels)
        rows = self._unpack(
            self._survivors(self._pruned_before(marker, choices), mtime),
            len(self._prune_table(mtime)))
        return (self._prune_table(mtime).iloc[rows],
                self._marker_values(marker, mtime)[rows])

    def outliers(self, marker, sample):
        """Bytes: n float64 values, ascending, n float32 (x, y), n areas."""
        table, values = self._marker_cells(marker)
        mine = (table['Sample'] == sample).to_numpy()
        values = values[mine].astype('<f8')
        order = np.argsort(values, kind='stable')
        table = table[mine].iloc[order]
        x, y = self.config.xCoordinateCol, self.config.yCoordinateCol
        return (values[order].tobytes() +
                table[[x, y]].to_numpy('<f4').tobytes() +
                table['Area'].to_numpy('<f4').tobytes())

    def facets(self, marker, columns=96, rows=28):
        return self.small_plots(*self._marker_cells(marker), columns, rows)

    @staticmethod
    def small_plots(table, values, columns=96, rows=28):
        """Small signal vs. area plots, on one signal axis, for all samples."""
        if not len(values):
            return {'range': [0, 1], 'columns': columns, 'samples': []}
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
        high = max(high, low + 1e-6)
        tallest = float(np.nanpercentile(table['Area'], 99.5)) * 1.2 or 1.0
        names = table['Sample'].to_numpy()
        plots = []
        for sample in natsorted(pd.unique(names)):
            mine = names == sample
            signal = values[mine]
            counts, _, _ = np.histogram2d(
                np.minimum(table['Area'].to_numpy()[mine], tallest), signal,
                bins=(rows, columns), range=((0, tallest), (low, high)))
            shade = np.log1p(counts) / max(np.log1p(counts.max()), 1e-9)
            plots.append({
                'name': str(sample),
                'density': np.ceil(shade * 100).astype(int).ravel().tolist(),
                # where any percentile falls, close enough to draw a line
                'quantiles': np.nan_to_num(np.percentile(
                    signal, np.linspace(0, 100, 401))).tolist(),
            })
        return {'range': [low, high], 'columns': columns, 'samples': plots}

    # --------------------------------------------------------------- images

    def _layer_source(self, sample, layer):
        """(path, channel) for 'channel:<marker>' or 'outlines'."""
        if sample not in self.config.sampleNames.values():
            raise UserError(f'Sample {sample} is not in the configuration file.')
        kind, _, marker = layer.partition(':')
        if kind == 'channel' and marker in set(self.markers['marker_name']):
            channel = marker_channel_number(self.config, self.markers, marker)
            return get_filepath(self.config, self.layout, sample, 'TIF'), channel
        if layer == 'outlines':
            return get_filepath(self.config, self.layout, sample, 'SEG'), 0
        raise UserError(f'Unknown image layer {layer}.')

    def _image_shape(self, sample):
        return image_shape(self._layer_source(
            sample, f'channel:{self.config.counterstainChannel}')[0])

    @once_per_key(maxsize=24)
    def _pyramid(self, path, channel, mtime):
        """(levels, offset, factor, auto contrast) with pixels as uint16."""
        levels, vmin, vmax, _, _ = single_channel_pyramid(path, channel=channel)
        dtype = levels[0].dtype
        if dtype in (np.dtype('uint8'), np.dtype('uint16')):
            offset, factor = 0.0, 1.0
        else:  # stretch other types over the uint16 range, for display only
            offset = float(vmin)
            factor = 65535.0 / (float(vmax) - offset)
        with TIFF_LOCK:
            thumb = self._to_uint16(np.asarray(levels[-1]), offset, factor)
        low, high = np.percentile(thumb, [1, 99.8])
        return levels, offset, factor, [float(low), float(max(high, low + 1))]

    @staticmethod
    def _to_uint16(array, offset, factor):
        if array.dtype in (np.dtype('uint8'), np.dtype('uint16')):
            return array.astype('<u2')
        scaled = (array.astype('float64') - offset) * factor
        return np.clip(np.nan_to_num(scaled), 0, 65535).astype('<u2')

    def _open_layer(self, sample, layer):
        if layer.startswith('artifact:'):
            info = self._artifact(sample, layer.partition(':')[2])
            mask = (info.mask > 0).astype('uint8')
            return [mask, mask[::4, ::4]], 0.0, 1.0, [0.0, 1.0]
        path, channel = self._layer_source(sample, layer)
        if path is None:
            raise UserError(f'Sample {sample} has no {layer} image.')
        return self._pyramid(str(path), channel, os.path.getmtime(path))

    def image(self, sample):
        counterstain = f'channel:{self.config.counterstainChannel}'
        path, _ = self._layer_source(sample, counterstain)
        _, scale, units = open_tiff(path)
        return {
            'size': list(image_shape(path)), 'tileSize': TILE_SIZE,
            'pixelSize': scale[1] if scale else None,
            'unit': units[1] if units else None,
            'hasOutlines': self._layer_source(sample, 'outlines')[0] is not None,
        }

    def layer(self, sample, layer):
        levels, offset, factor, contrast = self._open_layer(sample, layer)
        kind, _, marker = layer.partition(':')
        if kind == 'channel':  # contrast chosen in setContrast, if any
            try:
                low, high = self._read_report()['setContrast'][marker]
                low, high = ((float(v) - offset) * factor for v in (low, high))
                if low < high:
                    contrast = [low, high]
            except (KeyError, TypeError, ValueError):
                pass
        return {'levels': [list(level.shape) for level in levels],
                'contrast': contrast, 'offset': offset, 'factor': factor}

    def tile(self, sample, layer, level, row, col):
        levels, offset, factor, _ = self._open_layer(sample, layer)
        if not 0 <= level < len(levels):
            raise UserError('Image level out of range.')
        height, width = levels[level].shape
        y, x = row * TILE_SIZE, col * TILE_SIZE
        if not (0 <= y < height and 0 <= x < width):
            raise UserError('Image tile out of range.')
        with TIFF_LOCK:
            array = np.asarray(levels[level][y:y + TILE_SIZE, x:x + TILE_SIZE])
        return self._to_uint16(array, offset, factor).tobytes()

    # -------------------------------------------------------------- choices
    #
    # A step's "choices" are {sample: cutoffs, selection or None}, in a form
    # that survives a round trip through JSON.

    def _choices(self, step_name, samples, report=None):
        report = report or self._read_report()
        if STEPS[step_name].kind == 'regions':
            return {s: self._saved_selection(s, report).fingerprint()
                    for s in samples}
        if STEPS[step_name].kind == 'clusters':
            return {step_name: self.clusters.choices(report)}
        if STEPS[step_name].kind == 'gates':
            return self.gates.choices(report)
        if STEPS[step_name].kind == 'embedding':
            return {step_name: self.embedding.choices(report)}
        if STEPS[step_name].kind == 'results':  # none, but the config counts
            return {step_name: self.results.settings()}
        saved = report.get(step_name) or {}
        choices = {}
        for sample in samples:
            try:
                lower, upper = saved[sample]
                choices[sample] = [float(lower), float(upper)]
            except (KeyError, TypeError, ValueError):
                choices[sample] = None
        return choices

    def _samples(self, step_name):
        if STEPS[step_name].kind == 'regions':
            return [str(s) for s in self.config.samplesForROISelection]
        if STEPS[step_name].kind == 'percentiles':
            return list(self.abx_channels)
        if STEPS[step_name].kind in ('clusters', 'embedding', 'results'):
            return [step_name]  # one set of choices for all samples
        if STEPS[step_name].kind == 'contrast':
            return list(self.contrast.channels)
        if STEPS[step_name].kind == 'gates':
            return self.gates.items()
        return self.sample_names(step_name)

    def _is_reviewed(self, step_name, samples, choices):
        """{sample: whether its choices have been saved}"""
        if STEPS[step_name].kind == 'clusters':
            return {step_name: self.clusters.is_saved(choices[step_name])}
        if STEPS[step_name].kind == 'gates':
            return self.gates.is_saved(choices)
        if STEPS[step_name].kind == 'embedding':
            return {step_name: self.embedding.is_saved(choices[step_name])}
        if STEPS[step_name].kind == 'results':
            return {step_name: True}
        if STEPS[step_name].kind != 'regions':
            return {s: choices[s] is not None for s in samples}
        # "no regions needed" leaves no trace in the QC report, so reviewed
        # samples are recorded; a checkpoint made by napari covers them all
        record = self._read_record()
        if step_name not in record and self._mtime(step_name):
            return dict.fromkeys(samples, True)
        reviewed = record.get('reviewed', {}).get(step_name, [])
        return {
            s: s in reviewed or bool(choices[s]['shapes'] or
                                     choices[s]['artifacts'])
            for s in samples
        }

    def _status(self, step_name, choices, reviewed):
        """'open', 'done', or 'changed' (output no longer matches)."""
        if not all(reviewed.values()):
            return 'open'  # even if an unfiltered checkpoint exists
        return self._output_status(step_name, choices)

    def _output_status(self, step_name, choices):
        output = self._mtime(step_name)
        if output is None:
            return 'open'
        source = self._mtime(STEPS[step_name].input_module)
        record = self._read_record().get(step_name)
        if record and record['output'] == output:
            made_with = record.get('choices', record.get('cutoffs'))
            same = record['input'] == source and made_with == choices
            return 'done' if same else 'changed'
        # written by the napari pipeline, which keeps no record
        return 'done' if output >= source else 'changed'

    def _remember_output(self, step_name, choices):
        """Before the first edit, record what an existing napari-made
        checkpoint was made with, so that it is flagged once that differs."""
        record = self._read_record().get(step_name)
        if (self._output_status(step_name, choices) == 'done' and
                not (record and record['output'] == self._mtime(step_name))):
            self._save_record(
                step_name, self._mtime(STEPS[step_name].input_module), choices
            )

    def _save_record(self, step_name, source, choices):
        record = self._read_record()
        record[step_name] = {
            'input': source, 'output': self._mtime(step_name),
            'choices': choices,
        }
        self._write_record(record)
        if STEPS[step_name].kind == 'regions':
            self._mark_reviewed(step_name, choices)

    def _mark_reviewed(self, step_name, samples):
        record = self._read_record()
        reviewed = record.setdefault('reviewed', {})
        reviewed[step_name] = sorted({*reviewed.get(step_name, []), *samples})
        self._write_record(record)

    def _write_record(self, record):
        self._replace_file(self.record_path, json.dumps(record, indent=1))

    def _write_report(self, report, step_name):
        order = None
        if STEPS[step_name].kind in ('percentiles', 'contrast', 'gates'):
            order = (self.gates.report_order()
                     if STEPS[step_name].kind == 'gates'
                     else self._samples(step_name))
            # markers that have since been excluded go last
            order = list(dict.fromkeys([*order, *report[step_name]]))
        report = sort_qc_report(report, module=step_name, order=order)
        self._replace_file(self.report_path, yaml.dump(
            report, sort_keys=False, allow_unicode=False
        ))

    def _blocker(self, step):
        """Why a step cannot be used, regardless of the steps before it."""
        if self._mtime(step.input_module) is None:
            return f'The {step.input_module} checkpoint is missing.'
        for module, before in AUTOMATIC.items():
            if (step.input_module == module.__name__ and
                    self._mtime(module.__name__) < (self._mtime(before) or 0)):
                return (f'The {module.__name__} checkpoint is older than the '
                        f'{before} one. Restart CyLinter to update it.')
        if step.kind == 'clusters' and self.clusters.missing():
            return ('These checkpoints are missing: '
                    + ', '.join(self.clusters.missing()))
        if step.kind == 'embedding':
            return self.embedding.blocker()
        if step.kind == 'regions':
            config = self.config
            if (config.autoArtifactDetection and
                    config.artifactDetectionMethod != 'classical'):
                return ('Artifact detection with the '
                        f'{config.artifactDetectionMethod} method is only '
                        'available in napari.')
            absent = [s for s in self._samples(step.name)
                      if s not in self.sample_names(step.name)]
            if absent:
                return ('samplesForROISelection lists samples without '
                        'cells: ' + ', '.join(absent))
        return None

    def _step_layers(self, step):
        """Image layers to show at first, with RGB colors."""
        counterstain = self.config.counterstainChannel
        if step.name != 'cycleCorrelation':
            return [{'marker': counterstain, 'color': [1, 1, 1]}]
        # napari's colors: cells present in both cycles look white
        names = pyarrow.parquet.read_schema(
            self.checkpoint(step.input_module)).names
        last = find_dna_cycles(names, counterstain)[1]
        layers = [{'marker': counterstain, 'color': [0, 1, 0]}]
        if last != counterstain:
            layers.append({'marker': last, 'color': [1, 0, 1]})
        return layers

    def state(self):
        with self.lock:
            steps, blocked = [], None
            for step in STEPS.values():
                info = {
                    'name': step.name, 'label': step.label, 'kind': step.kind,
                    'axis': step.axis_label, 'items': [], 'layers': [],
                    'samples': [],
                    'status': 'locked', 'reason': blocked,
                }
                steps.append(info)
                if blocked is not None:
                    continue
                info['reason'] = self._blocker(step)
                if info['reason']:
                    # an output made elsewhere lets the next steps go ahead
                    if self._mtime(step.name) is None:
                        blocked = info['reason']
                    continue
                samples = self._samples(step.name)
                choices = self._choices(step.name, samples)
                reviewed = self._is_reviewed(step.name, samples, choices)
                info['status'] = self._status(step.name, choices, reviewed)
                info['layers'] = self._step_layers(step)
                if step.name == 'cycleCorrelation':
                    names = [layer['marker'] for layer in info['layers']]
                    info['axis'] = f'log10 ({names[0]} / {names[-1]})'
                info['samples'] = self.sample_names(step.name)
                recheck = self._outdated_markers(step, choices)
                # what is reviewed one by one: samples, or markers
                info['items'] = [{
                    'name': s, 'saved': reviewed[s], 'recheck': s in recheck,
                    'cutoffs': (None if step.kind in ('regions', 'results')
                                else choices[s]),
                    'edited': (step.kind == 'regions' and s in self.drafts
                               and self.drafts[s].edited),
                } for s in samples]
                if step.kind == 'clusters':
                    info['clustering'] = self.clusters.describe()
                if step.kind == 'embedding':
                    info['embedding'] = self.embedding.describe()
                    info['samples'] = self.embedding.samples()
                if step.kind == 'gates':
                    info['gating'] = self.gates.describe()
                    if info['gating']['on']:  # some may be left out
                        info['samples'] = info['gating']['samples']
                if step.kind == 'contrast':
                    shown = self.contrast.samples(self._mtime('PCA'))
                    for entry in info['items']:
                        entry['sample'] = shown[entry['name']]
                if info['status'] != 'done':
                    blocked = f'Apply {step.label.lower()} first.'
            return {
                'steps': steps, 'job': self.job, 'config': self.config_path,
                'markers': self.abx_channels,
                'removeInside': self.config.delintMode,
                'detectArtifacts': self.config.autoArtifactDetection,
            }

    def _outdated_markers(self, step, choices):
        """Markers saved before the cutoffs of an earlier marker changed."""
        if step.kind != 'percentiles':
            return set()
        seen = self._read_record().get('pruned_before', {})
        return {
            marker for marker in seen
            if choices.get(marker) is not None and seen[marker] !=
            [list(c) for c in self._pruned_before(marker, choices)]
        }

    def _check_idle(self):
        if self.job and self.job['status'] == 'running':
            raise UserError('CyLinter is busy. Wait for it to finish.')

    def set_cutoffs(self, step_name, sample, lower, upper):
        try:
            lower, upper = float(lower), float(upper)
        except (TypeError, ValueError):
            raise UserError('Cutoffs must be numbers.') from None
        if not (math.isfinite(lower) and math.isfinite(upper)):
            raise UserError('Cutoffs must be finite numbers.')
        if lower > upper:
            raise UserError('The lower cutoff must not exceed the upper cutoff.')
        percentiles = STEPS[step_name].kind == 'percentiles'
        if percentiles and not 0 <= lower < upper <= 100:
            raise UserError('Percentiles must be between 0 and 100, and the '
                            'lower one must be below the upper one.')

        with self.lock:
            self._check_idle()
            if percentiles:
                self._marker_cells(sample)  # here "sample" is a marker
            else:
                self._sample_cells(step_name, sample)
            report = self._read_report()
            self._remember_output(step_name, self._choices(
                step_name, self._samples(step_name), report))
            if report.get(step_name) is None:
                report[step_name] = {}
            report[step_name][sample] = [lower, upper]
            self._write_report(report, step_name)
            if percentiles:
                record = self._read_record()
                record.setdefault('pruned_before', {})[sample] = [
                    list(c) for c in self._pruned_before(
                        sample, self._choices(step_name, self.abx_channels, report))
                ]
                self._write_record(record)

    # -------------------------------------------------------------- regions

    def _saved_selection(self, sample, report=None):
        report = report or self._read_report()
        shapes = (report.get('selectROIs') or {}).get(self.roi_key) or {}
        artifacts = {}
        if self.config.autoArtifactDetection:
            for channel in self.abx_channels:
                info = self.artifact_files.load(channel).get(sample)
                if info is not None:
                    artifacts[channel] = info
        return Selection(regions.parse_shapes(shapes.get(sample) or ()), artifacts)

    def _draft(self, sample):
        if sample not in self._samples('selectROIs'):
            raise UserError(f'Sample {sample} is not in samplesForROISelection.')
        if sample not in self.drafts:
            self.drafts[sample] = Draft(self._saved_selection(sample))
        draft = self.drafts[sample]
        if not draft.edited and not draft.history:
            draft.saved = draft.current = self._saved_selection(sample)
        return draft

    def _artifact(self, sample, channel):
        with self.lock:
            info = self._draft(sample).current.artifacts.get(channel)
        if info is None:
            raise UserError(f'No artifacts have been detected in {channel}.')
        return info

    def regions(self, sample):
        with self.lock:
            draft = self._draft(sample)
            shape = self._image_shape(sample)
            return {
                'shapes': draft.current.shapes, 'edited': draft.edited,
                'canUndo': bool(draft.history),
                'artifacts': {
                    channel: regions.describe(info, shape)
                    for channel, info in draft.current.artifacts.items()
                },
            }

    def removed(self, sample):
        """One byte per cell, in the order of cells(): 1 if it is dropped."""
        cells, _ = self._sample_cells('selectROIs', sample)
        with self.lock:
            selection = self._draft(sample).current
        return regions.removed_cells(
            selection, self._image_shape(sample),
            cells.y.astype(int), cells.x.astype(int), self.config.delintMode
        ).astype('u1').tobytes()

    def edit_regions(self, sample, edit):
        """Apply one edit from the browser to the sample's draft."""
        def number(name, low, high):
            try:
                value = float(edit[name])
            except (KeyError, TypeError, ValueError):
                raise UserError(f'{name} must be a number.') from None
            if not low <= value <= high:
                raise UserError(f'{name} is out of range.')
            return value

        with self.lock:
            self._check_idle()
            draft = self._draft(sample)
            action, channel = edit.get('action'), edit.get('channel')
            if action == 'undo':
                return draft.undo()
            if action == 'save':
                return self._save_regions(sample, draft)
            if action == 'shapes':
                return draft.change(replace(
                    draft.current, shapes=regions.parse_shapes(edit.get('shapes'))))

            if (not self.config.autoArtifactDetection
                    or channel not in self.abx_channels):
                raise UserError('Choose a marker for artifact detection.')
            if action == 'detect':
                sensitivity = None
                if edit.get('sensitivity') is not None:
                    sensitivity = int(number('sensitivity', 0, 255))
                return self._start('detect', self._detect, sample, channel,
                                   sensitivity)
            info = self._artifact(sample, channel)
            if action == 'clear':
                info = None
            elif action == 'tolerance':
                info = regions.set_tolerance(
                    info, edit.get('seed'), int(number('tolerance', 0, 255)))
            elif action == 'add-seed':
                info = regions.add_seed(
                    info, number('y', -1, 1e7), number('x', -1, 1e7),
                    self._image_shape(sample))
            elif action == 'remove-seed':
                info = regions.remove_seed(info, edit.get('seed'))
            else:
                raise UserError('Unknown edit.')
            draft.change(draft.current.with_artifact(channel, info))

    def _detect(self, sample, channel, sensitivity):
        path, index = self._layer_source(sample, f'channel:{channel}')
        levels = self._pyramid(str(path), index, os.path.getmtime(path))[0]
        with TIFF_LOCK:  # the only level that the detector reads
            levels = [level.persist() if i == regions.DOWNSCALE else level
                      for i, level in enumerate(levels)]
        info = regions.detect(levels, sensitivity)
        with self.lock:
            draft = self._draft(sample)
            draft.change(draft.current.with_artifact(channel, info))
        return {'channel': channel, 'found': len(info.seeds)}

    def _save_regions(self, sample, draft):
        report = self._read_report()
        self._remember_output('selectROIs', self._choices(
            'selectROIs', self._samples('selectROIs'), report))
        selection = draft.current

        polygons = []
        for channel in self.abx_channels:
            info = selection.artifacts.get(channel)
            if self.config.autoArtifactDetection:
                self.artifact_files.save(channel, sample, info)
            if info is not None:
                polygons += artifact_polygons(
                    info.mask, self._image_shape(sample), channel)

        saved = report.get('selectROIs') or {}
        for key, value in (
                (self.roi_key, [[kind, [list(v) for v in verts]]
                                for kind, verts in selection.shapes]),
                (AUTOMATED, polygons)):
            samples = {s: v for s, v in (saved.get(key) or {}).items()
                       if s != sample}
            if value:
                samples[sample] = value
            saved[key] = samples
        report['selectROIs'] = {k: v for k, v in saved.items() if v}
        self._write_report(report, 'selectROIs')
        self._mark_reviewed('selectROIs', [sample])
        draft.saved = selection

    # ----------------------------------------------------------------- jobs

    def _start(self, kind, work, *args, **details):
        """Run work(*args) in the background; the browser polls self.job."""
        self.job = {'kind': kind, 'status': 'running', **details}

        def run():
            try:
                job = {'status': 'done', **work(*args)}
            except BaseException as e:  # shared helpers abort with SystemExit
                if not isinstance(e, UserError):
                    logger.exception('%s failed', kind)
                job = {'status': 'error',
                       'message': str(e) or 'See the terminal for details.'}
            with self.lock:
                self.job = {'kind': kind, **details, **job}

        threading.Thread(target=run).start()

    def _note(self, text):
        """Tell the browser what the running job is doing."""
        with self.lock:
            if self.job:
                self.job = {**self.job, 'note': text}

    def start_grouping(self, step_name):
        """Arrange the cells of the cluster check or the clustering step."""
        work = {'metaQC': self.clusters, 'clustering': self.embedding}
        with self.lock:
            self._check_idle()
            step = next(
                s for s in self.state()['steps'] if s['name'] == step_name)
            if step['status'] == 'locked':
                raise UserError(step['reason'])
            self._start('cluster', work[step_name].prepare, step=step_name)

    def start_apply(self, step_name):
        """Filter the data and write the step's checkpoint in the background."""
        with self.lock:
            self._check_idle()
            step = next(
                s for s in self.state()['steps'] if s['name'] == step_name
            )
            if step['status'] == 'locked':
                raise UserError(step['reason'])
            missing = [s['name'] for s in step['items']
                       if s['edited'] or not s['saved']]
            if missing and step['kind'] in ('clusters', 'embedding'):
                raise UserError('Save the cluster settings first.')
            if missing:
                raise UserError(
                    'Save cutoffs or regions for everything first. '
                    'Not saved: ' + ', '.join(missing)
                )
            self._start('apply', self.apply, step_name, step=step_name)

    def apply(self, step_name):
        step = STEPS[step_name]
        source = self._mtime(step.input_module)
        data = pd.read_parquet(self.checkpoint(step.input_module))
        report = self._read_report()
        choices = self._choices(step_name, self._samples(step_name), report)
        before = len(data)
        data = self._run_filter(step_name, data, report)
        save_checkpoint(data, self.config, step.module)
        with self.lock:
            self._save_record(step_name, source, choices)
        if step_name == 'cycleCorrelation':
            self.run_automatic(logTransform)
        if step.kind == 'percentiles':  # slow, so only once the data are safe
            after = len(data)
            del data
            self._plot_pruning(report)
            return {'before': before, 'after': after}
        if step.kind == 'clusters':
            self._note('Saving plots…')
            self.clusters.plot(report)
            result = {'before': before, 'after': len(data),
                      **self.clusters.outcome()}
            del data
            self._note('Saving PCA plots…')
            try:
                self.run_automatic(PCA)
            except Exception as e:  # what was applied is safe
                logger.exception('PCA failed')
                result['warning'] = (
                    f'PCA, which runs next, failed: {e}. '
                    'See the terminal for details.')
            return result
        if step.kind == 'gates':
            result = {'before': before, 'after': len(data),
                      **self.gates.outcome(data)}
            del data
            self.gates.plot(report)
            return result
        if step.kind == 'embedding':
            result = {'before': before, 'after': len(data),
                      **self.embedding.outcome(data)}
            del data
            self._note('Saving plots…')
            self.embedding.plot(report)
            return result
        return {'before': before, 'after': len(data)}

    def _run_filter(self, step_name, data, report):
        """Call the same function that ends the step's napari module."""
        config, markers = self.config, self.markers
        samples = natsorted(data['Sample'].unique())

        def folder(name):
            path = os.path.join(config.outDir, name)
            os.makedirs(path, exist_ok=True)
            return path

        if step_name == 'selectROIs':
            if config.samplesForROISelection:
                layers = {'ROI': (report.get('selectROIs') or {}).get(
                    self.roi_key) or {}}
                if config.autoArtifactDetection:
                    for channel in self.abx_channels:
                        layers[f'{channel}_seeds'] = {}
                        layers[f'{channel}_mask'] = self.artifact_files.load(channel)
                data = apply_roi_selections(
                    data, config, self.layout, markers, self.abx_channels,
                    layers, GlobalState(), folder('ROIs')
                )
            return reorganize_dfcolumns(
                data, markers, config.dimensionEmbedding, config)
        if step_name == 'intensityFilter':
            return apply_intensity_cutoffs(
                data, config, report, markers, samples, folder('intensity'))
        if step_name == 'areaFilter':
            return apply_area_cutoffs(
                data, config, report, markers, samples, folder('area'))
        if step_name == 'metaQC':
            return self.clusters.apply(data, report)
        if step_name == 'setContrast':  # only changes how images are shown
            return reorganize_dfcolumns(
                data, markers, config.dimensionEmbedding, config)
        if step_name == 'gating':
            return self.gates.apply(data, report)
        if step_name == 'clustering':
            return self.embedding.apply(data)
        if step_name == 'curateThumbnails':
            return self.results.apply(data)
        if step_name == 'pruneOutliers':
            return apply_pruning(
                data, config, report, markers, self.abx_channels,
                self.report_path)
        dna_cycles, ratios = melt_last_ratio(data, config)
        return apply_cycle_cutoffs(
            data, config, report, markers, samples, folder('cycles'),
            dna_cycles, ratios)

    def _plot_pruning(self, report):
        """Save the before and after plots that the napari module saves."""
        folder = os.path.join(self.config.outDir, 'pruning', 'plots')
        os.makedirs(folder, exist_ok=True)
        plt.close('all')
        data = pd.read_parquet(
            self.checkpoint('logTransform'),
            columns=['Sample', 'Condition', 'Area', *self.abx_channels])
        for number, marker in enumerate(self.abx_channels, 1):
            self._note(f'Saving plots for {marker} ({number} of '
                       f'{len(self.abx_channels)})')
            lower, upper = report['pruneOutliers'][marker]
            trimmed = prune_outliers(data, [(marker, lower, upper)])
            for frame, name in ((data, 'raw'), (trimmed, 'trimmed')):
                grid = plot_facets(frame, marker, self.config)
                grid.fig.savefig(os.path.join(folder, f'{marker}_{name}.png'),
                                 dpi=600, bbox_inches='tight')
                plt.close(grid.fig)
            data = trimmed
