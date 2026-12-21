"""The metaQC step: which cells cluster with cells that were removed?

A first chunk of all cells, kept and removed, is clustered and shown in the
browser. The settings chosen there are then used by the metaQC module itself,
which clusters every chunk and writes the result, so nothing is decided here.
"""

import copy
import glob
import logging
import os

import numpy as np
import pandas as pd
import pyarrow.parquet
import yaml
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from natsort import natsorted

from ..modules.metaQC import (
    REDACTION_MODULES, build_qc_data, cluster_chunk, embed_chunk, metaQC,
    split_chunks
)
from .cache import once_per_key
from .regions import UserError

logger = logging.getLogger(__name__)

NAME = metaQC.__name__
SETTINGS = (
    'counterstainChannel', 'channelExclusionsClusteringQC',
    'samplesToRemoveClusteringQC', 'percentDataPerChunk', 'delintMode',
    'embeddingAlgorithmQC', 'perplexityQC', 'earlyExaggerationQC',
    'learningRateTSNEQC', 'metricQC', 'randomStateQC', 'nNeighborsQC',
    'learningRateUMAPQC', 'minDistQC', 'repulsionStrengthQC',
)


# HDBSCAN keeps this many bytes per cell and cell of the smallest cluster size
# (measured at the peak, with 200,000 and 500,000 cells)
BYTES = 50


def memory():
    """Bytes of memory in this computer; infinite if unknown."""
    try:
        return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
    except (AttributeError, OSError, ValueError):
        return float('inf')


class ModuleLog(logging.Handler):
    """Turns the module's messages into progress notes, and keeps the reason
    that it logs before it aborts."""

    def __init__(self, note):
        super().__init__()
        self.note = note
        self.reason = None

    def emit(self, record):
        text = record.getMessage()
        if text.startswith('Aborting; '):
            self.reason = text[len('Aborting; '):]
        elif text.startswith('Working on data chunk '):
            self.note('Clustering part ' + text[len('Working on data chunk '):])
        elif text.startswith('Applying gates to sample '):
            self.note(f'{text}…')
        elif ' Boolean vectors with >= ' in text:  # typing and plots follow
            self.note('Assigning cell types and saving plots…')


class CellMap:
    """Cells arranged by marker expression and grouped by HDBSCAN.

    Subclasses provide _chunk(), which returns (cells, version), and
    _cluster(version, size)."""

    def __init__(self, session, excluded):
        self.session = session
        self.config = session.config
        self.channels = [channel for channel in session.abx_channels
                         if channel not in excluded]

    def markers(self):
        """n uint8 for each marker: its intensity, scaled to 0-255."""
        chunk, _ = self._chunk()
        return b''.join(
            np.rint(np.nan_to_num(chunk[channel].to_numpy('float64')) * 255)
            .clip(0, 255).astype('u1').tobytes()
            for channel in self.channels)

    @once_per_key(maxsize=16)
    def _labels(self, version, size):
        return np.asarray(self._cluster(version, size), dtype='<i4')

    def labels(self, size):
        """n int32: the cluster of each cell; -1 for none."""
        size = self._check_size(size)
        return self._labels(self._chunk()[1], size).tobytes()

    def _means(self, size):
        """One row per cluster and one column per marker."""
        chunk, version = self._chunk()
        labels = self._labels(version, self._check_size(size))
        clustered = labels != -1
        return chunk.loc[clustered, self.channels].groupby(
            labels[clustered]).mean()

    def _z_scores(self, size):
        """The same, as the z-scores that utils.cluster_expression() uses."""
        means = self._means(size)
        if len(means) > 1:
            means = ((means - means.mean()) / means.std()).fillna(0)
        return means

    def names(self, size):
        """{cluster: its most distinctive markers}"""
        return {
            str(cluster): row.sort_values(ascending=False).index[:3].tolist()
            for cluster, row in self._z_scores(size).iterrows()}

    def _check_size(self, size):
        cells = len(self._chunk()[0])
        try:
            size = int(size)
        except (TypeError, ValueError):
            size = 0
        if not 2 <= size <= cells:
            raise UserError('The smallest cluster size must be a whole number '
                            f'from 2 to {cells:,}.')
        needed = cells * size * BYTES
        if needed > memory():
            raise UserError(
                f'Clusters of at least {size:,} cells need about '
                f'{needed / 1e9:,.0f} GB of memory for {cells:,} cells, more '
                'than this computer has. Choose a smaller size.')
        return size


class Clusters(CellMap):

    def __init__(self, session):
        super().__init__(session, session.config.channelExclusionsClusteringQC)
        self.folder = os.path.join(self.config.outDir, 'metaQC')
        self.data_path = os.path.join(self.folder, 'QCData.parquet')
        self.first_folder = os.path.join(self.folder, 'chunk_1')
        self.embedding_path = os.path.join(self.first_folder, 'embedding.npy')

    # --------------------------------------------------------------- status

    def enabled(self):
        """The config decides, unless the user chose otherwise here."""
        return self.session._read_record().get(
            'clustering_on', self.config.metaQC)

    def rows(self, module):
        return pyarrow.parquet.read_metadata(
            self.session.checkpoint(module)).num_rows

    def missing(self):
        return [m for m in REDACTION_MODULES if not self.session._mtime(m)]

    def total(self):
        """Kept cells and removed ones; cells outside of positive ROIs are
        not counted as removed."""
        first = REDACTION_MODULES[0 if self.config.delintMode else 1]
        return self.rows(first)

    def nothing_removed(self):
        return self.total() == self.rows(REDACTION_MODULES[-1])

    def fingerprint(self):
        """Everything that the first chunk's embedding depends on."""
        settings = {name: getattr(self.config, name) for name in SETTINGS}
        return {
            'inputs': {m: self.session._mtime(m) for m in REDACTION_MODULES},
            'settings': {**settings, 'channels': self.channels},
        }

    @staticmethod
    def _time(path):
        try:
            return os.stat(path).st_mtime_ns
        except FileNotFoundError:
            return 0

    def _is_fresh(self):
        """Whether QCData.parquet matches the checkpoints and the config."""
        made = self._time(self.data_path)
        record = self.session._read_record().get('clustering_data')
        if record and record['output'] == made:
            return record['made_with'] == self.fingerprint()
        # made by napari, which keeps no record
        return made >= max(self.fingerprint()['inputs'].values())

    def version(self):
        """Identifies the embedding of the first chunk; None if there is no
        usable one."""
        made = self._time(self.embedding_path)
        if made and self._is_fresh() and made >= self._time(self.data_path):
            return str(made)
        return None

    def describe(self):
        total = self.total()
        chunks = split_chunks(range(total), self.config.percentDataPerChunk)
        return {
            'on': self.enabled(), 'inConfig': self.config.metaQC,
            'nothing': self.nothing_removed(), 'version': self.version(),
            'total': total, 'first': len(chunks[0]), 'chunks': len(chunks),
        }

    # ------------------------------------------------------------ embedding

    def _forget_data(self):
        """Files that the module would otherwise reuse for different cells."""
        for path in (self.data_path, *glob.glob(
                os.path.join(self.folder, 'chunk_*', 'embedding.npy'))):
            if os.path.exists(path):
                os.remove(path)

    def prepare(self):
        """Combine kept and removed cells, and embed the first chunk."""
        session = self.session
        made_with = self.fingerprint()
        dna = [self.config.counterstainChannel, *self.channels]
        if not self._is_fresh():
            session._note('Collecting kept and removed cells…')
            self._forget_data()
            data = build_qc_data(
                pd.read_parquet(session.checkpoint(REDACTION_MODULES[-1])),
                self.config, REDACTION_MODULES, dna,
                lambda module, columns=None: pd.read_parquet(
                    session.checkpoint(module), columns=columns))
            if data is None:
                raise UserError('No cells have been removed so far.')
            os.makedirs(self.folder, exist_ok=True)
            tmp = self.data_path + '.tmp'
            data.to_parquet(tmp, index=False)
            os.replace(tmp, self.data_path)
            del data
            with session.lock:
                record = session._read_record()
                record['clustering_data'] = {
                    'output': self._time(self.data_path),
                    'made_with': made_with}
                session._write_record(record)
        session._note(
            f'Arranging cells by marker expression '
            f'({self.config.embeddingAlgorithmQC}). This can take minutes…')
        os.makedirs(self.first_folder, exist_ok=True)
        chunk = self._first_rows(['Sample', *dna])
        if chunk['Sample'].isin(self.config.samplesToRemoveClusteringQC).all():
            raise UserError('samplesToRemoveClusteringQC leaves no cells.')
        if self._time(self.embedding_path) < self._time(self.data_path):
            if os.path.exists(self.embedding_path):
                os.remove(self.embedding_path)
        embed_chunk(chunk, self.config, dna, self.first_folder, '1')
        return {}

    def _first_rows(self, columns):
        data = pd.read_parquet(self.data_path, columns=columns)
        labels = split_chunks(data.index, self.config.percentDataPerChunk)[0]
        return data.loc[labels].copy()

    @once_per_key(maxsize=1)
    def _first_chunk(self, version):
        """The first chunk, in the order in which the module clusters it."""
        config = self.config
        columns = ['Sample', config.xCoordinateCol, config.yCoordinateCol,
                   'QC_status', 'Filter', *self.channels]
        return embed_chunk(self._first_rows(columns), config, None,
                           self.first_folder, '1')

    def _chunk(self):
        version = self.version()
        if version is None:
            raise UserError('Cluster the cells first.')
        return self._first_chunk(version), version

    # ----------------------------------------------------------- for display

    def info(self):
        chunk, version = self._chunk()
        return {
            'version': version, 'cells': len(chunk),
            'samples': natsorted(map(str, chunk['Sample'].unique())),
            'filters': REDACTION_MODULES[1:], 'channels': self.channels,
        }

    def cells(self):
        """Bytes: n float32 (emb1, emb2), n float32 (x, y), n uint16 sample
        numbers, n uint8 filter numbers (0: the cell was kept)."""
        chunk, _ = self._chunk()
        x, y = self.config.xCoordinateCol, self.config.yCoordinateCol
        samples = pd.Categorical(
            chunk['Sample'].astype(str),
            categories=natsorted(map(str, chunk['Sample'].unique())))
        filters = pd.Categorical(
            chunk['Filter'], categories=REDACTION_MODULES[1:]).codes + 1
        filters = np.where(chunk['QC_status'] == 'clean', 0, filters)
        return b''.join((
            chunk[['emb1', 'emb2']].to_numpy('<f4').tobytes(),
            chunk[[x, y]].to_numpy('<f4').tobytes(),
            samples.codes.astype('<u2').tobytes(),
            filters.astype('u1').tobytes(),
        ))

    def _cluster(self, version, size):
        return cluster_chunk(self._first_chunk(version), size)

    # --------------------------------------------------------------- choices

    def choices(self, report):
        """[min cluster size, clean cutoff, noisy cutoff]; None if unsaved."""
        if not self.enabled():
            return 'off'
        if self.nothing_removed():
            return 'nothing removed'
        saved = report.get(NAME)
        try:
            if type(saved['MCS']) is not int:
                return None
            clean, noisy = map(float, saved['reclassThresholds'])
            return [saved['MCS'], clean, noisy]
        except (KeyError, TypeError, ValueError):
            return None

    def is_saved(self, choices):
        if not isinstance(choices, list):
            return choices is not None
        if self.version() is None:
            # a finished napari run may have been tidied up since
            return self.session._output_status(NAME, {NAME: choices}) == 'done'
        seen = self.session._read_record().get('clustering_seen')
        return seen is None or seen == self.version()

    def save(self, size, clean, noisy):
        session = self.session
        size = self._check_size(size)
        try:
            clean, noisy = float(clean), float(noisy)
        except (TypeError, ValueError):
            raise UserError('Cutoffs must be numbers.') from None
        if not (0 <= clean <= 1 and 0 <= noisy <= 1):
            raise UserError('Cutoffs must be between 0 and 100%.')
        with session.lock:
            session._check_idle()
            report = session._read_report()
            session._remember_output(NAME, {NAME: self.choices(report)})
            report[NAME] = {'MCS': size, 'reclassThresholds': [clean, noisy]}
            session._write_report(report, NAME)
            record = session._read_record()
            record['clustering_seen'] = self.version()
            session._write_record(record)

    def switch(self, on):
        session = self.session
        with session.lock:
            session._check_idle()
            session._remember_output(
                NAME, {NAME: self.choices(session._read_report())})
            record = session._read_record()
            record['clustering_on'] = bool(on)
            session._write_record(record)

    # ----------------------------------------------------------------- apply

    def apply(self, data, report):
        """Run the module on all chunks, with the saved settings."""
        config = copy.copy(self.config)
        config.metaQC = self.enabled()
        os.makedirs(self.folder, exist_ok=True)
        if config.metaQC:
            if self.nothing_removed():
                self._forget_data()
            elif self.version() is None:
                raise UserError('Cluster the cells first.')
            # start over, as the module does when its settings are missing;
            # with settings in the report it does not open a window
            for path in glob.glob(os.path.join(self.folder, 'reclass_*.parquet')):
                os.remove(path)
            with open(os.path.join(self.folder, 'progress.yml'), 'w') as f:
                yaml.dump({'chunk_index': 0}, f)
        log, module_logger = ModuleLog(self.session._note), logging.getLogger(
            metaQC.__module__)
        module_logger.addHandler(log)
        try:
            return metaQC(data, config, config)
        except SystemExit:
            raise UserError(
                log.reason or 'metaQC stopped. See the terminal for details.'
            ) from None
        finally:
            module_logger.removeHandler(log)

    def outcome(self):
        """Cells that changed sides, for the summary."""
        files = glob.glob(os.path.join(self.folder, 'reclass_*.parquet'))
        if not (self.enabled() and files):
            return {}
        cells = pd.read_parquet(files[0], columns=['Reclass', 'QC_status'])
        kept, clean = cells['Reclass'] == 'clean', cells['QC_status'] == 'clean'
        return {'restored': int((kept & ~clean).sum()),
                'dropped': int((~kept & clean).sum())}

    def plot(self, report):
        """An overview of the first chunk, like the one napari saves."""
        choices = self.choices(report)
        if not isinstance(choices, list):
            return
        size, clean, noisy = choices
        chunk, version = self._chunk()
        labels = self._labels(version, size)
        was_clean = (chunk['QC_status'] == 'clean').to_numpy()
        kept = was_clean.copy()
        for cluster in np.unique(labels):
            cells = labels == cluster
            if cluster == -1:
                kept[cells] = False
            elif was_clean[cells].sum() / cells.sum() >= clean:
                kept[cells] = True
            elif (~was_clean[cells]).sum() / cells.sum() >= noisy:
                kept[cells] = False
        annotation = pd.factorize(
            chunk[self.config.colormapAnnotationQC]
            if self.config.colormapAnnotationQC in chunk else chunk['Sample']
        )[0]
        status = ListedColormap([[0.91, 0.29, 0.235], [0.18, 0.16, 0.15]])
        figure = Figure(figsize=(12, 3.4))
        axes = figure.subplots(1, 4)
        for ax, title, values, cmap in zip(
                axes, ('HDBSCAN', 'QC Status', 'Reclassification', 'Sample'),
                (np.where(labels < 0, np.nan, labels % 20), was_clean, kept,
                 annotation % 20),
                ('tab20', status, status, 'tab20')):
            ax.scatter(chunk['emb1'], chunk['emb2'], s=50000 / len(chunk) / 4,
                       c='k', linewidth=0)
            ax.scatter(chunk['emb1'], chunk['emb2'], c=values, cmap=cmap,
                       s=50000 / len(chunk) / 4, linewidth=0)
            ax.set_title(title, fontsize=9)
            ax.axis('equal')
            ax.set_axis_off()
        figure.savefig(
            os.path.join(self.folder,
                         f'{self.config.embeddingAlgorithm}_{size}.png'),
            bbox_inches='tight', dpi=400)
