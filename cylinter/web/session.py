"""State behind the browser interface: cells, images, cutoffs, checkpoints.

Nothing here knows about HTTP. The numbers shown in the browser follow the
same rules as the napari modules, and filtering itself is done by the
modules' own apply_*_cutoffs() functions.
"""

import functools
import json
import logging
import math
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import yaml
from matplotlib.figure import Figure
from natsort import natsorted

from ..modules.areaFilter import apply_area_cutoffs, areaFilter
from ..modules.intensityFilter import apply_intensity_cutoffs, intensityFilter
from ..pipeline import save_checkpoint
from ..utils import (
    compute_gmm, get_filepath, input_check, marker_channel_number, open_tiff,
    read_markers, single_channel_pyramid, sort_qc_report
)

logger = logging.getLogger(__name__)

TILE_SIZE = 512


class UserError(Exception):
    """A problem the user can act on; the message is shown in the browser."""


@dataclass(frozen=True)
class Step:
    module: Callable
    apply: Callable
    label: str
    axis_label: str
    input_module: str
    plot_folder: str
    bins_setting: str

    @property
    def name(self):
        return self.module.__name__


STEPS = OrderedDict((step.name, step) for step in (
    Step(intensityFilter, apply_intensity_cutoffs, 'Intensity filter',
         'log mean counterstain intensity', 'selectROIs', 'intensity',
         'numBinsIntensity'),
    Step(areaFilter, apply_area_cutoffs, 'Area filter',
         'log segmentation area', 'intensityFilter', 'area', 'numBinsArea'),
))


def once_per_key(maxsize):
    """Cache a method; concurrent calls for one key compute it only once."""
    def decorate(func):
        cache, locks, guard = OrderedDict(), {}, threading.Lock()

        @functools.wraps(func)
        def wrapper(*key):
            with guard:
                lock = locks.setdefault(key, threading.Lock())
            with lock:
                with guard:
                    if key in cache:
                        cache.move_to_end(key)
                        return cache[key]
                value = func(*key)
                with guard:
                    cache[key] = value
                    while len(cache) > maxsize:
                        old, _ = cache.popitem(last=False)
                        locks.pop(old, None)
                return value
        return wrapper
    return decorate


class Session:

    def __init__(self, config, config_path):
        self.config = config
        self.config_path = str(config_path)
        self.report_path = os.path.join(config.outDir, 'cylinter_report.yml')
        self.record_path = os.path.join(config.outDir, 'web_state.json')
        self.lock = threading.RLock()  # guards the report, record and job
        self.job = None

        self.layout, markers_path = input_check(config)
        self.markers, _ = read_markers(
            markers_filepath=markers_path,
            counterstain_channel=config.counterstainChannel,
            markers_to_exclude=config.markersToExclude, data=None
        )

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

    @once_per_key(maxsize=2)
    def _cells(self, step_name, mtime):
        """The step's input cells: only the columns shown in the browser."""
        step = STEPS[step_name]
        column = self._column(step)
        x, y = self.config.xCoordinateCol, self.config.yCoordinateCol
        df = pd.read_parquet(
            self.checkpoint(step.input_module), columns=['Sample', x, y, column]
        )
        return {
            str(sample): (group[x].to_numpy(), group[y].to_numpy(), group[column])
            for sample, group in df.groupby('Sample', sort=False, observed=True)
        }

    def _column(self, step):
        if step.name == 'intensityFilter':
            return self.config.counterstainChannel
        return 'Area'

    def _step_cells(self, step_name):
        step = STEPS[step_name]
        mtime = self._mtime(step.input_module)
        if mtime is None:
            raise UserError(
                f'The {step.input_module} checkpoint does not exist yet. '
                f'Run that step first.'
            )
        return self._cells(step_name, mtime), mtime

    def _sample_cells(self, step_name, sample):
        cells, mtime = self._step_cells(step_name)
        if sample not in cells:
            raise UserError(f'Sample {sample} has no cells in this step.')
        return cells[sample], mtime

    def cells(self, step_name, sample):
        """Bytes: n float64 log values (ascending), then n float32 (x, y).

        Values are exactly those the filter compares with the cutoffs.
        Sorting them makes the kept cells one contiguous run, so the browser
        can count and draw them exactly, for any cutoff, without the server.
        """
        (x, y, values), _ = self._sample_cells(step_name, sample)
        with np.errstate(divide='ignore', invalid='ignore'):
            values = np.log(values.to_numpy(dtype='float64'))
        order = np.argsort(values, kind='stable')  # NaN last
        xy = np.column_stack([x[order], y[order]]).astype('<f4')
        return values[order].astype('<f8').tobytes() + xy.tobytes()

    def histogram(self, step_name, sample):
        values = self._histogram_values(step_name, sample)
        counts, edges = np.histogram(values, bins=self._bins(step_name))
        return {'counts': counts.tolist(), 'edges': edges.tolist()}

    def _bins(self, step_name):
        return getattr(self.config, STEPS[step_name].bins_setting)

    def _histogram_values(self, step_name, sample):
        # the napari modules add 0.001 before the log for the histogram and
        # GMM (but not when filtering)
        (_, _, values), _ = self._sample_cells(step_name, sample)
        return np.log(values + 0.001)

    def gmm(self, step_name, sample):
        _, mtime = self._sample_cells(step_name, sample)
        return self._gmm(step_name, sample, mtime)

    @once_per_key(maxsize=512)
    def _gmm(self, step_name, sample, mtime):
        """Suggested cutoffs and mixture curves, from the shared GMM code."""
        values = self._histogram_values(step_name, sample)
        edges = np.histogram_bin_edges(values, bins=self._bins(step_name))
        ax = Figure().subplots()
        lower, upper = compute_gmm(
            data=values.values.reshape(-1, 1),
            x_min=edges.min(), x_max=edges.max(), ax=ax
        )
        return {
            'cutoffs': [float(lower), float(upper)],
            'curves': [
                {'x': line.get_xdata().tolist(), 'y': line.get_ydata().tolist()}
                for line in ax.get_lines()
            ],
        }

    # --------------------------------------------------------------- images

    def _layer_source(self, sample, layer):
        if sample not in self.config.sampleNames.values():
            raise UserError(f'Sample {sample} is not in the configuration file.')
        if layer == 'counterstain':
            channel = marker_channel_number(
                self.config, self.markers, self.config.counterstainChannel
            )
            return get_filepath(self.config, self.layout, sample, 'TIF'), channel
        if layer == 'outlines':
            return get_filepath(self.config, self.layout, sample, 'SEG'), 0
        raise UserError(f'Unknown image layer {layer}.')

    @once_per_key(maxsize=8)
    def _pyramid(self, path, channel, mtime):
        """(levels, offset, factor, auto contrast) with pixels as uint16."""
        levels, vmin, vmax, _, _ = single_channel_pyramid(path, channel=channel)
        dtype = levels[0].dtype
        if dtype in (np.dtype('uint8'), np.dtype('uint16')):
            offset, factor = 0.0, 1.0
        else:  # stretch other types over the uint16 range, for display only
            offset = float(vmin)
            factor = 65535.0 / (float(vmax) - offset)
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
        path, channel = self._layer_source(sample, layer)
        if path is None:
            return None
        return self._pyramid(str(path), channel, os.path.getmtime(path))

    def image(self, sample):
        layers = {}
        for layer in ('counterstain', 'outlines'):
            opened = self._open_layer(sample, layer)
            if opened is not None:
                levels, _, _, contrast = opened
                layers[layer] = {
                    'levels': [list(level.shape) for level in levels],
                    'contrast': contrast,
                }
        _, scale, units = open_tiff(self._layer_source(sample, 'counterstain')[0])
        return {
            'layers': layers, 'tileSize': TILE_SIZE,
            'pixelSize': scale[1] if scale else None,
            'unit': units[1] if units else None,
        }

    def tile(self, sample, layer, level, row, col):
        opened = self._open_layer(sample, layer)
        if opened is None:
            raise UserError(f'Sample {sample} has no {layer} image.')
        levels, offset, factor, _ = opened
        if not 0 <= level < len(levels):
            raise UserError('Image level out of range.')
        height, width = levels[level].shape
        y, x = row * TILE_SIZE, col * TILE_SIZE
        if not (0 <= y < height and 0 <= x < width):
            raise UserError('Image tile out of range.')
        array = np.asarray(levels[level][y:y + TILE_SIZE, x:x + TILE_SIZE])
        return self._to_uint16(array, offset, factor).tobytes()

    # -------------------------------------------------------------- cutoffs

    def _cutoffs(self, step_name, samples, report=None):
        """{sample: [lower, upper] or None} from the QC report."""
        saved = (report or self._read_report()).get(step_name) or {}
        cutoffs = {}
        for sample in samples:
            try:
                lower, upper = saved[sample]
                cutoffs[sample] = [float(lower), float(upper)]
            except (KeyError, TypeError, ValueError):
                cutoffs[sample] = None
        return cutoffs

    def _status(self, step_name, cutoffs):
        """'open', 'done', or 'changed' (output no longer matches)."""
        if None in cutoffs.values():
            return 'open'  # even if an unfiltered checkpoint exists
        return self._output_status(step_name, cutoffs)

    def _output_status(self, step_name, cutoffs):
        output = self._mtime(step_name)
        if output is None:
            return 'open'
        source = self._mtime(STEPS[step_name].input_module)
        record = self._read_record().get(step_name)
        if record and record['output'] == output:
            same = (record['input'] == source and record['cutoffs'] == cutoffs)
            return 'done' if same else 'changed'
        # written by the napari pipeline, which keeps no record
        return 'done' if output >= source else 'changed'

    def _save_record(self, step_name, source, cutoffs):
        record = self._read_record()
        record[step_name] = {
            'input': source, 'output': self._mtime(step_name),
            'cutoffs': cutoffs,
        }
        self._replace_file(self.record_path, json.dumps(record, indent=1))

    def state(self):
        with self.lock:
            steps, blocked = [], None
            for step in STEPS.values():
                info = {
                    'name': step.name, 'label': step.label,
                    'axis': step.axis_label, 'samples': [],
                    'status': 'locked', 'reason': blocked,
                }
                if blocked is None and self._mtime(step.input_module) is None:
                    blocked = info['reason'] = (
                        f'Run {step.input_module} in CyLinter first.'
                    )
                if blocked is None:
                    cells, _ = self._step_cells(step.name)
                    samples = natsorted(cells)
                    cutoffs = self._cutoffs(step.name, samples)
                    info['status'] = self._status(step.name, cutoffs)
                    info['samples'] = [
                        {'name': s, 'cells': len(cells[s][0]),
                         'cutoffs': cutoffs[s]} for s in samples
                    ]
                    if info['status'] != 'done':
                        blocked = f'Apply the {step.label.lower()} first.'
                steps.append(info)
            return {
                'steps': steps, 'job': self.job, 'config': self.config_path,
                'counterstain': self.config.counterstainChannel,
            }

    def _check_idle(self):
        if self.job and self.job['status'] == 'running':
            raise UserError('A filter is being applied. Wait for it to finish.')

    def set_cutoffs(self, step_name, sample, lower, upper):
        try:
            lower, upper = float(lower), float(upper)
        except (TypeError, ValueError):
            raise UserError('Cutoffs must be numbers.') from None
        if not (math.isfinite(lower) and math.isfinite(upper)):
            raise UserError('Cutoffs must be finite numbers.')
        if lower > upper:
            raise UserError('The lower cutoff must not exceed the upper cutoff.')

        with self.lock:
            self._check_idle()
            self._sample_cells(step_name, sample)
            samples = natsorted(self._step_cells(step_name)[0])
            report = self._read_report()
            old = self._cutoffs(step_name, samples, report)

            # remember what an existing napari-made checkpoint was made with,
            # so that it is flagged once these cutoffs differ
            record = self._read_record().get(step_name)
            if (self._output_status(step_name, old) == 'done' and
                    not (record and record['output'] == self._mtime(step_name))):
                self._save_record(
                    step_name, self._mtime(STEPS[step_name].input_module), old
                )

            if report.get(step_name) is None:
                report[step_name] = {}
            report[step_name][sample] = [lower, upper]
            report = sort_qc_report(report, module=step_name, order=None)
            self._replace_file(self.report_path, yaml.dump(
                report, sort_keys=False, allow_unicode=False
            ))

    # ---------------------------------------------------------------- apply

    def start_apply(self, step_name):
        """Filter the data and write the step's checkpoint in the background."""
        with self.lock:
            self._check_idle()
            step = next(
                s for s in self.state()['steps'] if s['name'] == step_name
            )
            if step['status'] == 'locked':
                raise UserError(step['reason'])
            missing = [s['name'] for s in step['samples'] if s['cutoffs'] is None]
            if missing:
                raise UserError(
                    'Save cutoffs for every sample first. Missing: '
                    + ', '.join(missing)
                )
            self.job = {'step': step_name, 'status': 'running'}
        threading.Thread(target=self._apply, args=(step_name,)).start()

    def _apply(self, step_name):
        try:
            before, after = self.apply(step_name)
            job = {'status': 'done', 'before': before, 'after': after}
        except BaseException as e:  # shared helpers abort with SystemExit
            logger.exception('Applying %s failed', step_name)
            job = {'status': 'error',
                   'message': str(e) or 'See the terminal for details.'}
        with self.lock:
            self.job = {'step': step_name, **job}

    def apply(self, step_name):
        step = STEPS[step_name]
        source = self._mtime(step.input_module)
        data = pd.read_parquet(self.checkpoint(step.input_module))
        report = self._read_report()
        samples = natsorted(data['Sample'].unique())
        plot_folder = os.path.join(self.config.outDir, step.plot_folder)
        os.makedirs(plot_folder, exist_ok=True)

        before = len(data)
        data = step.apply(
            data, self.config, report, self.markers, samples, plot_folder
        )
        save_checkpoint(data, self.config, step.module)
        with self.lock:
            self._save_record(
                step_name, source,
                self._cutoffs(step_name, [str(s) for s in samples], report)
            )
        return before, len(data)
