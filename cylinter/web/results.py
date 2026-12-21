"""The last steps, which need no choices: clustermap, frequencyStats and
curateThumbnails.

The modules themselves run and save their tables and plots. The browser shows
the same results from what they saved, linked to the tissue image.
"""

import copy
import glob
import json
import logging
import os
import re
import shutil
import struct

import numpy as np
import pandas as pd
import pyarrow.parquet
import zarr
from natsort import natsorted
from scipy.cluster.hierarchy import leaves_list, linkage
from skimage.util.dtype import img_as_float

from ..modules.clustermap import clustermap
from ..modules.curateThumbnails import (
    apply_contrast, curateThumbnails, scale_outlines
)
from ..modules.frequencyStats import find_groups, frequencyStats
from ..pipeline import save_checkpoint
from ..utils import get_filepath
from .cache import once_per_key
from .clusters import ModuleLog
from .regions import UserError

logger = logging.getLogger(__name__)

NAME = curateThumbnails.__name__
MODULES = (clustermap, frequencyStats, curateThumbnails)
SETTINGS = (
    'sampleNames', 'sampleStatuses', 'sampleReplicates', 'sampleConditions',
    'sampleConditionAbbrs', 'dimensionEmbedding', 'channelExclusionsGating',
    'channelExclusionsClustering', 'controlGroups', 'denominatorCluster',
    'FDRCorrection', 'numThumbnails', 'windowSize', 'segOutlines',
)
NO_GROUP = (-1, 'unclassified')


class Log(ModuleLog):

    def __init__(self, note):
        super().__init__(note)
        self.done, self.last = 0, None

    def emit(self, record):
        super().emit(record)
        text = record.getMessage()
        cutting = re.match(r'Cutting \d+ (\S+) (.+) cell\(s\) showing .* from '
                           r'sample (.+)\.\.\.$', text)
        if text.startswith('Calculating log2('):
            self.note('Comparing groups of samples…')
        elif text.endswith((' to generate.', ' to create.')):
            self.done, self.total = 0, int(text.split()[0])
            self.last = None
        elif cutting:
            kind, population, sample = cutting.groups()
            if population != self.last:
                self.done, self.last = self.done + 1, population
            label = 'cluster ' if kind.startswith('cluster_') else ''
            self.note(f'Cutting out example cells of {label}{population} in '
                      f'{sample} ({self.done} of {self.total})')


def number(value):
    """For JSON, which has no NaN."""
    return float(value) if np.isfinite(value) else None


class Results:

    def __init__(self, session):
        self.session = session
        self.config = session.config
        self.folder = os.path.join(
            self.config.outDir, 'clustering',
            f'{self.config.dimensionEmbedding}d')
        self.kinds = {  # column of the data: name of one population
            f'cluster_{self.config.dimensionEmbedding}d': 'Cluster',
            'class': 'Cell type',
        }
        self.channels = [
            channel for channel in session.abx_channels
            if channel not in self.config.channelExclusionsClustering]

    def settings(self):
        """What the results depend on, besides the data."""
        return json.loads(json.dumps(
            {name: getattr(self.config, name) for name in SETTINGS},
            default=str))

    # ----------------------------------------------------------------- apply

    def _forget(self):
        """Delete what the modules saved for other clusters or settings. The
        numbers of the clusters would no longer mean the same, and
        curateThumbnails skips populations that it has a gallery of."""
        for kind in self.kinds:
            thumbnails = os.path.join(self.folder, 'thumbnails', kind)
            shutil.rmtree(os.path.join(thumbnails, 'zarrs'), ignore_errors=True)
            stats = os.path.join(self.folder, 'frequency_stats', kind, '*')
            for pattern in (
                    os.path.join(thumbnails, '*.pdf'),
                    os.path.join(thumbnails, 'completed.txt'),
                    os.path.join(stats, 'stats_total.csv'),
                    os.path.join(stats, 'stats_sig.csv'),
                    os.path.join(stats, 'plot.pdf'),
                    os.path.join(stats, 'catplot.pdf'),
                    os.path.join(self.folder, f'{kind}_channel_z-scores.pdf')):
                for path in glob.glob(pattern):
                    os.remove(path)

    def apply(self, data):
        """Run the modules one after the other, as the pipeline does. The last
        checkpoint is left to the caller."""
        session = self.session
        made_with = {'input': session.input_mtime(NAME),
                     'settings': self.settings()}
        with session.lock:
            record = session._read_record()
            if record.get('results_data') != made_with:
                self._forget()
                record['results_data'] = made_with
                session._write_record(record)
            # else a run that was interrupted continues where it stopped

        log = Log(session._note)
        loggers = [logging.getLogger(m.__module__) for m in MODULES]
        for module_logger in loggers:
            module_logger.addHandler(log)
        try:
            for module, note in zip(MODULES, (
                    'Plotting the markers of each population…',
                    'Comparing groups of samples…',
                    'Cutting out example cells…')):
                session._note(note)
                config = copy.copy(self.config)
                data = module(data, config, config)
                if module is not MODULES[-1]:
                    save_checkpoint(data, self.config, module)
            return data
        except SystemExit:
            raise UserError(log.reason or f'{module.__name__} stopped. See '
                            'the terminal for details.') from None
        finally:
            for module_logger in loggers:
                module_logger.removeHandler(log)

    # ----------------------------------------------------------- for display

    def _version(self):
        made = self.session._mtime(NAME)
        if made is None:
            raise UserError('Make the results first.')
        return made

    @once_per_key(maxsize=1)
    def _table(self, version):
        config, path = self.config, self.session.checkpoint(NAME)
        there = pyarrow.parquet.read_schema(path).names
        return pd.read_parquet(path, columns=list(dict.fromkeys([
            'Sample', 'CellID', config.xCoordinateCol, config.yCoordinateCol,
            *(kind for kind in self.kinds if kind in there)])))

    def _comparisons(self, kind):
        """Tests that frequencyStats made, and why others were not made."""
        config, tests, reasons = self.config, [], []
        first = list(config.sampleStatuses.values())[0]
        for i in range(len(first.split(', '))):
            test, control, reason = find_groups(config, i)
            if reason:
                reasons.append(reason)
                continue
            path = os.path.join(self.folder, 'frequency_stats', kind,
                                f'{test}_v_{control}', 'stats_total.csv')
            try:
                table = pd.read_csv(path, dtype={kind: str})
            except FileNotFoundError:
                reasons.append(f'{path} is missing.')
                continue
            groups = {
                config.sampleNames[key]: status.split(', ')[i]
                for key, status in config.sampleStatuses.items()}
            tests.append({
                'test': test, 'control': control,
                'groups': {s: g for s, g in groups.items()
                           if g in (test, control)},
                'stats': {
                    row[kind]: {name: number(row[name])
                                for name in ('ratio', 'dif', 'pval', 'qval')}
                    for _, row in table.iterrows()},
            })
        return tests, reasons

    @once_per_key(maxsize=1)
    def _info(self, version):
        table, config = self._table(version), self.config
        samples = natsorted(map(str, table['Sample'].unique()))
        kinds = []
        for kind, label in self.kinds.items():
            if kind not in table:
                continue
            grouped = ~table[kind].isin(NO_GROUP).to_numpy()
            groups = table[kind][grouped]
            counts = pd.crosstab(groups, table['Sample'][grouped])
            populations = natsorted(counts.index)
            means = pd.DataFrame({
                channel: pd.read_parquet(
                    self.session.checkpoint(NAME), columns=[channel]
                )[channel][grouped].groupby(groups).mean()
                for channel in self.channels}).reindex(populations)
            z = means
            if len(means) > 1:  # as clustermap does
                z = ((means - means.mean()) / means.std()).fillna(0)
            order = (leaves_list(linkage(z.to_numpy(), 'average'))
                     if len(z) > 2 and len(self.channels) else range(len(z)))
            if config.denominatorCluster is None:
                totals = table['Sample'].value_counts()
            else:
                totals = table['Sample'][
                    table[kind] == config.denominatorCluster].value_counts()
            tests, reasons = self._comparisons(kind)
            kinds.append({
                'key': kind, 'label': label,
                'populations': [{
                    'id': str(p),
                    'counts': {str(s): int(n) for s, n in counts.loc[p].items()
                               if n},
                    'names': z.loc[p].sort_values(
                        ascending=False).index[:3].tolist(),
                } for p in populations],
                'order': [str(populations[i]) for i in order],
                'z': {str(p): r.round(3).tolist() for p, r in z.iterrows()},
                'means': {str(p): r.round(4).tolist()
                          for p, r in means.iterrows()},
                'totals': {s: int(totals.get(s, 0)) for s in samples},
                'comparisons': tests, 'reasons': reasons,
            })
        return {
            'version': str(version), 'kinds': kinds, 'samples': samples,
            'cells': len(table), 'channels': self.channels,
            'cellsIn': {str(s): int(n) for s, n
                        in table['Sample'].value_counts().items()},
            'folder': self.folder, 'window': config.windowSize,
            'examples': config.numThumbnails,
            'denominator': config.denominatorCluster,
            'corrected': config.FDRCorrection,
        }

    def info(self):
        return self._info(self._version())

    def _kind(self, key):
        for kind in self.info()['kinds']:
            if kind['key'] == key:
                return kind
        raise UserError(f'There are no results for {key}.')

    def cells(self, sample):
        """Bytes: n float32 (x, y), then for each kind of population n int32:
        its place in the list of populations; -1 for none."""
        table = self._table(self._version())
        table = table[table['Sample'] == sample]
        x, y = self.config.xCoordinateCol, self.config.yCoordinateCol
        return b''.join((
            table[[x, y]].to_numpy('<f4').tobytes(),
            *(pd.Categorical(
                table[kind['key']].astype(str),
                categories=[p['id'] for p in kind['populations']]
            ).codes.astype('<i4').tobytes() for kind in self.info()['kinds'])))

    def thumbnails(self, key, population, sample):
        """Bytes: the length of a JSON text as uint32, the text, padding to a
        multiple of 4, and one uint8 image per channel and cell."""
        kind = self._kind(key)
        if (population not in [p['id'] for p in kind['populations']]
                or sample not in self.info()['samples']):
            raise UserError(f'There is no {population} in {sample}.')
        name = os.path.join(
            self.folder, 'thumbnails', key, 'zarrs',
            f'{key}_{population}_sample_{sample}_win{self.config.windowSize}')
        about = {'markers': [], 'cells': [], 'outlines': False, 'side': [0, 0]}
        images = np.zeros(0, dtype='u1')
        if not os.path.exists(f'{name}.zarr'):
            about['problem'] = (
                'There is no segmentation mask for this sample, and example '
                'cells cannot be cut out without it.'
                if not get_filepath(self.config, self.session.layout, sample,
                                    'MASK') else 'The example cells are missing.')
        else:
            array = zarr.open(f'{name}.zarr', mode='r')
            markers, ids = (array.attrs.get(k) for k in ('markers', 'CellID'))
            if markers is None:
                about['problem'] = ('These example cells were cut out by an '
                                    'older version of CyLinter.')
            else:
                images, about = self._scale(array, markers, name)
                table = self._table(self._version())
                table = table[table['Sample'] == sample].drop_duplicates(
                    'CellID').set_index('CellID').loc[ids]
                about['cells'] = table[[
                    self.config.xCoordinateCol, self.config.yCoordinateCol
                ]].to_numpy('float64').tolist()
        text = json.dumps(about).encode()
        text += b' ' * (-len(text) % 4)
        return struct.pack('<I', len(text)) + text + images.tobytes()

    def _scale(self, array, markers, name):
        """Channels as the module shows them, but not yet in color."""
        report = self.session._read_report()
        channels = [
            apply_contrast(img_as_float(array[i]), array.dtype, marker, report)
            for i, marker in enumerate(markers)]
        outlines = self.config.segOutlines and os.path.exists(f'{name}_seg.zarr')
        if outlines:
            seg = img_as_float(zarr.open(f'{name}_seg.zarr', mode='r')[0])
            channels.append(np.array([scale_outlines(cell) for cell in seg]))
        images = np.rint(np.nan_to_num(np.array(channels)) * 255).astype('u1')
        return images, {'markers': markers, 'outlines': bool(outlines),
                        'side': list(array.shape[2:])}
