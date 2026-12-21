"""The clustering step: which groups do the cells form?

Cells are arranged by marker expression, which can take long, and then grouped
by HDBSCAN. The only choice is the smallest size of a cluster. Previews use
functions shared with the clustering module, and applying runs the module
itself with the saved size.
"""

import copy
import json
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet
from matplotlib.lines import Line2D
from natsort import natsorted
from scipy.cluster.hierarchy import leaves_list, linkage
from sklearn.metrics import silhouette_samples

from ..modules.clustering import (
    cluster_cells, clustering, embed_cells, plot_silhouette, sample_cells
)
from .cache import once_per_key
from .clusters import CellMap, ModuleLog
from .regions import UserError

logger = logging.getLogger(__name__)

NAME = clustering.__name__
SETTINGS = (
    'embeddingAlgorithm', 'normalizeTissueCounts', 'fracForEmbedding',
    'dimensionEmbedding', 'perplexity', 'earlyExaggeration',
    'learningRateTSNE', 'metric', 'randomStateTSNE', 'nNeighbors',
    'learningRateUMAP', 'minDist', 'repulsionStrength', 'randomStateUMAP',
)
SILHOUETTE_CELLS = 5000  # the time it takes grows with the square of this


class Log(ModuleLog):

    def emit(self, record):
        super().emit(record)
        text = record.getMessage()
        if text.startswith('Coloring embedding by channel'):
            self.note('Saving a plot of every marker…')
        elif text.startswith('Applying saved minimum cluster size'):
            self.note('Clustering and writing the checkpoint…')


class Embedding(CellMap):

    def __init__(self, session):
        super().__init__(session, session.config.channelExclusionsClustering)
        self.dimension = self.config.dimensionEmbedding
        self.folder = os.path.join(
            self.config.outDir, 'clustering', f'{self.dimension}d')
        self.path = os.path.join(self.folder, 'embedding.npy')
        self.key = f'MCS_{self.dimension}d'  # in the QC report
        self.columns = [f'emb{i + 1}' for i in range(self.dimension or 0)]

    def blocker(self):
        if self.dimension not in (2, 3):
            return 'dimensionEmbedding must be 2 or 3 in the config file.'
        if self.config.embeddingAlgorithm not in ('UMAP', 'TSNE'):
            return ('embeddingAlgorithm must be "UMAP" or "TSNE" in the '
                    'config file.')
        if not self.channels:
            return 'channelExclusionsClustering leaves no markers.'
        return None

    # --------------------------------------------------------------- status

    @once_per_key(maxsize=2)
    def _read_sizes(self, mtime):
        """{sample: number of cells}, before some are picked at random"""
        samples = pd.read_parquet(
            self.session.checkpoint('gating'), columns=['Sample'])['Sample']
        samples = samples[~samples.isin(self.config.samplesToRemoveClustering)]
        return {str(k): int(v) for k, v in samples.value_counts().items()}

    def sizes(self):
        return self._read_sizes(self.session.input_mtime(NAME))

    def samples(self):
        return natsorted(self.sizes())

    def picked(self):
        """How many cells sample_cells() returns."""
        total, fraction = sum(self.sizes().values()), self.config.fracForEmbedding
        if self.config.normalizeTissueCounts and fraction >= 1:
            return total
        return round(total * fraction)

    def fingerprint(self):
        """What the arrangement depends on. Gating changes neither the markers
        nor the order of the cells, so new cell types leave it valid."""
        settings = {name: getattr(self.config, name) for name in SETTINGS}
        return json.loads(json.dumps({
            'cells': self.session._mtime('metaQC'), 'sizes': self.sizes(),
            'settings': {**settings, 'channels': self.channels},
        }, default=str))

    @staticmethod
    def _time(path):
        try:
            return os.stat(path).st_mtime_ns
        except FileNotFoundError:
            return 0

    @once_per_key(maxsize=2)
    def _shape(self, made):
        try:
            return np.load(self.path, mmap_mode='r').shape
        except (OSError, ValueError, EOFError):  # writing was interrupted
            return None

    def version(self):
        """Identifies the arrangement; None if there is no usable one."""
        made = self._time(self.path)
        if not made or self._shape(made) != (self.picked(), self.dimension):
            return None
        record = self.session._read_record().get('embedding_data')
        if record and record['output'] == made:
            fresh = record['made_with'] == self.fingerprint()
        else:  # made by napari, which keeps no record
            fresh = made >= (self.session._mtime('metaQC') or 0)
        return str(made) if fresh else None

    def describe(self):
        version = self.version()
        return {
            # cell types come from gating, so they can change on their own
            'version': version and
            f'{version}-{self.session.input_mtime(NAME)}',
            'total': sum(self.sizes().values()), 'picked': self.picked(),
            'equalized': bool(self.config.normalizeTissueCounts),
            'algorithm': {'TSNE': 't-SNE'}.get(
                self.config.embeddingAlgorithm, self.config.embeddingAlgorithm),
            'markers': len(self.channels), 'existed': bool(self._time(self.path)),
        }

    # ------------------------------------------------------------ embedding

    @once_per_key(maxsize=1)
    def _rows(self, mtime):
        """Rows of the gating checkpoint, in the order of the embedding."""
        cells = pd.read_parquet(
            self.session.checkpoint('gating'), columns=['Sample'])
        cells['row'] = np.arange(len(cells))
        return sample_cells(cells, self.config)['row'].to_numpy()

    def _read(self, columns):
        rows = self._rows(self.session.input_mtime(NAME))
        data = pd.read_parquet(
            self.session.checkpoint('gating'),
            columns=list(dict.fromkeys(columns)))
        return data.iloc[rows].reset_index(drop=True)

    def prepare(self):
        """Arrange the cells, as the module does if embedding.npy is absent."""
        session, made_with = self.session, self.fingerprint()
        if self.picked() < 2:
            raise UserError(
                'samplesToRemoveClustering and fracForEmbedding leave no cells.')
        session._note(f'Arranging {self.picked():,} cells by marker expression '
                      f'({self.describe()["algorithm"]})…')
        try:
            data = self._read(['Sample', *self.channels])
        except ValueError as e:  # it explains itself
            raise UserError(str(e)) from None
        os.makedirs(self.folder, exist_ok=True)
        # neither would be made again if it were there
        for path in (self.path, os.path.join(self.folder, 'emb_channels.png')):
            if os.path.exists(path):
                os.remove(path)
        embed_cells(data, self.config, self.channels, self.folder)
        with session.lock:
            record = session._read_record()
            record['embedding_data'] = {
                'output': self._time(self.path), 'made_with': made_with}
            session._write_record(record)
        return {}

    @once_per_key(maxsize=1)
    def _cells(self, version, mtime):
        config = self.config
        there = pyarrow.parquet.read_schema(
            self.session.checkpoint('gating')).names
        columns = ['Sample', config.xCoordinateCol, config.yCoordinateCol,
                   *self.channels]
        columns += [c for c in (config.colormapAnnotationClustering, 'class')
                    if c in there]
        return embed_cells(
            self._read(columns), config, self.channels, self.folder)[0]

    def _chunk(self):
        version = self.version()
        if version is None:
            raise UserError('Arrange the cells first.')
        return self._cells(version, self.session.input_mtime(NAME)), version

    # ----------------------------------------------------------- for display

    def _types(self, chunk):
        """Cell types, the most common first; None without gating."""
        if 'class' not in chunk:
            return None
        counts = chunk['class'].value_counts()
        return [str(name) for name in counts.index if name != 'unclassified']

    def _annotation(self, chunk):
        name = self.config.colormapAnnotationClustering
        if name == 'Sample' or name not in chunk:
            return None
        return {'name': name,
                'values': natsorted(map(str, chunk[name].unique()))}

    def info(self):
        chunk, _ = self._chunk()
        return {
            'version': self.describe()['version'], 'cells': len(chunk),
            'dimension': self.dimension,
            'samples': natsorted(map(str, chunk['Sample'].unique())),
            'channels': self.channels, 'types': self._types(chunk),
            'annotation': self._annotation(chunk),
        }

    def cells(self):
        """Bytes: n float32 for each dimension of the map, n float32 (x, y),
        then n uint16 each for sample, cell type and annotation (65535 if
        there is none)."""
        chunk, _ = self._chunk()
        x, y = self.config.xCoordinateCol, self.config.yCoordinateCol

        def numbers(column, names):
            if names is None:
                return np.full(len(chunk), -1).astype('<u2').tobytes()
            codes = pd.Categorical(chunk[column].astype(str), categories=names)
            return codes.codes.astype('<u2').tobytes()

        annotation = self._annotation(chunk) or {'name': None, 'values': None}
        return b''.join((
            chunk[self.columns].to_numpy('<f4').tobytes(),
            chunk[[x, y]].to_numpy('<f4').tobytes(),
            numbers('Sample', natsorted(map(str, chunk['Sample'].unique()))),
            numbers('class', self._types(chunk)),
            numbers(annotation['name'], annotation['values']),
        ))

    def _cluster(self, version, size):
        cells = self._cells(version, self.session.input_mtime(NAME))
        return cluster_cells(cells[self.columns], size)

    @once_per_key(maxsize=256)
    def _scores(self, version, size):
        """{cluster: mean silhouette} and the mean of all clustered cells,
        estimated from some of them; None with fewer than two clusters."""
        labels = self._labels(version, size)
        rows = np.flatnonzero(labels != -1)
        if len(rows) > SILHOUETTE_CELLS:
            rows = np.random.default_rng(0).choice(
                rows, SILHOUETTE_CELLS, replace=False)
        labels = labels[rows]
        if len(np.unique(labels)) < 2 or len(np.unique(labels)) == len(labels):
            return {}, None
        cells = self._cells(version, self.session.input_mtime(NAME))
        values = pd.Series(silhouette_samples(
            cells[self.columns].to_numpy('float64')[rows], labels))
        return ({str(c): float(v) for c, v in
                 values.groupby(labels).mean().items()}, float(values.mean()))

    def sweep(self, size):
        """What a cluster size leads to, in a few numbers."""
        size = self._check_size(size)
        version = self._chunk()[1]
        labels = self._labels(version, size)
        return {'size': size, 'clusters': len(set(labels.tolist()) - {-1}),
                'unclustered': float((labels == -1).mean()),
                'silhouette': self._scores(version, size)[1]}

    def summary(self, size):
        """What tells the clusters apart, with similar ones side by side."""
        version = self._chunk()[1]
        scores = self._scores(version, self._check_size(size))[0]
        z = self._z_scores(size)
        order = (leaves_list(linkage(z.to_numpy(), 'average'))
                 if len(z) > 2 else range(len(z)))
        return {
            'order': [int(z.index[i]) for i in order],
            'z': {str(c): row.round(3).tolist() for c, row in z.iterrows()},
            'means': {str(c): row.round(4).tolist() for c, row
                      in self._means(size).iterrows()},
            'names': self.names(size), 'silhouette': scores,
        }

    # --------------------------------------------------------------- choices

    def choices(self, report):
        """[min cluster size]; None if unsaved."""
        size = (report.get(NAME) or {}).get(self.key)
        return [size] if type(size) is int else None

    def is_saved(self, choices):
        if choices is None:
            return False
        version = self.version()
        if version is None:  # it may have been tidied up since
            return self.session._output_status(NAME, {NAME: choices}) == 'done'
        seen = self.session._read_record().get('embedding_seen')
        return seen is None or seen == version

    def save(self, size):
        session = self.session
        size = self._check_size(size)
        version = self._chunk()[1]
        if not (self._labels(version, size) != -1).any():
            raise UserError('No clusters are this big. Try a smaller size.')
        with session.lock:
            session._check_idle()
            report = session._read_report()
            session._remember_output(NAME, {NAME: self.choices(report)})
            report[NAME] = {**(report.get(NAME) or {}), self.key: size}
            session._write_report(report, NAME)
            record = session._read_record()
            record['embedding_seen'] = version
            session._write_record(record)

    # ----------------------------------------------------------------- apply

    def apply(self, data):
        """Run the module; with a size in the report it opens no window."""
        if self.version() is None:
            raise UserError('Arrange the cells first.')
        log, module_logger = Log(self.session._note), logging.getLogger(
            clustering.__module__)
        module_logger.addHandler(log)
        config = copy.copy(self.config)
        try:
            return clustering(data, config, config)
        except SystemExit:
            raise UserError(
                log.reason or 'Clustering stopped. See the terminal for '
                'details.') from None
        finally:
            module_logger.removeHandler(log)

    def outcome(self, data):
        labels = data[f'cluster_{self.dimension}d']
        return {'clusters': int(labels[labels != -1].nunique()),
                'unclustered': float((labels == -1).mean())}

    def plot(self, report):
        """The plots that napari saves: the map in three colorings, and the
        silhouettes. (Of a 3D map it saves a film instead of a picture.)"""
        size = self.choices(report)[0]
        chunk, version = self._chunk()
        labels = self._labels(version, size)
        name = os.path.join(
            self.folder, f'{self.config.embeddingAlgorithm}_{size}')

        markers = self.names(size)
        shown = [('HDBSCAN', labels, {
            c: 'None' if c == -1 else f'C{c}: {", ".join(markers[str(c)])}'
            for c in sorted(set(labels.tolist()))})]
        if 'class' in chunk:
            names = [*self._types(chunk), 'unclassified']
            shown.append(('Gating', chunk['class'].astype(str).to_numpy(),
                          {n: n for n in names}))
        by = self.config.colormapAnnotationClustering
        by = by if by in chunk else 'Sample'
        shown.append((by, chunk[by].astype(str).to_numpy(), {
            n: n for n in natsorted(map(str, chunk[by].unique()))}))

        plt.close('all')
        figure = plt.figure(figsize=(16, 10))
        dots = 5000 / len(chunk) if len(chunk) >= 20000 else 4
        for number, (title, values, names) in enumerate(shown, 1):
            ax = figure.add_subplot(
                1, len(shown), number,
                projection='3d' if self.dimension == 3 else None)
            if self.dimension == 3:
                ax.view_init(azim=-130, elev=10)
            else:
                ax.set_aspect('equal')
                ax.set_axis_off()
            handles, i = [], 0
            colors = np.zeros((len(chunk), 3))  # black, if not in any group
            for value, text in names.items():
                color = (0, 0, 0)
                if value not in (-1, 'unclassified'):
                    color = plt.get_cmap('tab20').colors[(2 * i + i // 10) % 20]
                    i += 1
                colors[values == value] = color
                handles.append(Line2D([0], [0], marker='o', color='none',
                                      markerfacecolor=color, label=text,
                                      markeredgecolor='none', markersize=6))
            # in one go, so that no group is drawn on top of the others
            ax.scatter(*chunk[self.columns].to_numpy().T, s=dots, c=colors,
                       linewidth=0)
            ax.set_title(title, fontsize=9)
            ax.legend(handles=handles, prop={'size': 6}, loc='upper left',
                      bbox_to_anchor=(0, 0), frameon=False)
        figure.savefig(f'{name}.png', bbox_inches='tight', dpi=400)
        plt.close(figure)

        figure = plot_silhouette(chunk[self.columns], labels, size, self.config)
        if figure is not None:
            figure.savefig(f'{name}_silho.png', bbox_inches='tight', dpi=400)
            figure.savefig(f'{name}_silho.pdf', bbox_inches='tight')
            plt.close(figure)
