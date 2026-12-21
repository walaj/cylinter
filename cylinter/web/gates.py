"""The gating step: positive and negative cells, and cell types made of them.

The rules are the gating module's own: apply_gates() writes the result, and
the preview uses the same functions on the distinct marker patterns.
"""

import copy
import json
import logging
import math
import os

import numpy as np
import pandas as pd
from natsort import natsorted
from sklearn.mixture import GaussianMixture

from ..config import BooleanTerm
from ..modules.gating import (
    apply_gates, class_members, expand_classes, gating, generate_pdf,
    multipage_pdf
)
from ..utils import reorganize_dfcolumns
from .cache import once_per_key
from .clusters import ModuleLog
from .regions import UserError

NAME = gating.__name__
CELL_TYPES = 'Cell types'  # the last item to review, after the markers
MOST_SUBTYPE_MARKERS = 8  # each one doubles the number of cell types


def suggest_gate(values):
    """Where the lower and upper halves of a two-part mixture model meet."""
    values = np.asarray(values, dtype='float64')
    values = values[np.isfinite(values)]
    if len(values) < 2 or values.min() == values.max():
        return float(values.max()) if len(values) else 0.5
    some = np.sort(values)[::math.ceil(len(values) / 20_000)].reshape(-1, 1)
    model = GaussianMixture(2, random_state=0).fit(some)
    order = np.argsort(model.means_.ravel())
    low, high = model.means_.ravel()[order]
    between = np.linspace(low, high, 1000)
    upper = model.predict_proba(between.reshape(-1, 1))[:, order[1]] >= 0.5
    gate = between[np.argmax(upper)] if upper.any() else (low + high) / 2
    return round(float(gate), 4)


class Gates:

    def __init__(self, session):
        self.session = session
        self.config = session.config
        self.markers = session.abx_channels
        self.folder = os.path.join(self.config.outDir, 'gating')

    # ---------------------------------------------------------------- cells

    def enabled(self):
        """The config decides, unless the user chose otherwise here."""
        return self.session._read_record().get('gating_on', self.config.gating)

    @once_per_key(maxsize=1)
    def _read_table(self, mtime):
        config = self.config
        table = pd.read_parquet(
            self.session.checkpoint('setContrast'),
            columns=['Sample', 'Condition', 'Replicate',
                     config.xCoordinateCol, config.yCoordinateCol, 'Area'])
        return table[~table['Sample'].isin(config.samplesToRemoveGating)]

    @once_per_key(maxsize=4)
    def _read_values(self, marker, mtime):
        values = pd.read_parquet(
            self.session.checkpoint('setContrast'), columns=[marker])[marker]
        return values.loc[self._read_table(mtime).index].to_numpy()

    def _mtime(self):
        return self.session.input_mtime(NAME)

    def _table(self):
        return self._read_table(self._mtime())

    @once_per_key(maxsize=1)
    def _suffixes(self, mtime):
        """{sample: the end of its keys in the QC report}"""
        rows = self._read_table(mtime).drop_duplicates('Sample')
        return {str(s): f'{s}, {c}, {r}' for s, c, r in natsorted(zip(
            rows['Sample'], rows['Condition'], rows['Replicate']))}

    def suffixes(self):
        return self._suffixes(self._mtime())

    def _check_marker(self, marker):
        if marker not in self.markers:
            raise UserError(f'Unknown marker {marker}.')

    def cells(self, marker, sample):
        """Bytes: float64 suggested gate, then n float64 values, ascending,
        n float32 (x, y) and n float32 areas."""
        self._check_marker(marker)
        table = self._table()
        mine = (table['Sample'] == sample).to_numpy()
        values = self._read_values(marker, self._mtime())[mine].astype('<f8')
        order = np.argsort(values, kind='stable')
        table = table[mine].iloc[order]
        x, y = self.config.xCoordinateCol, self.config.yCoordinateCol
        return (np.array([suggest_gate(values)], dtype='<f8').tobytes() +
                values[order].tobytes() +
                table[[x, y]].to_numpy('<f4').tobytes() +
                table['Area'].to_numpy('<f4').tobytes())

    def facets(self, marker):
        self._check_marker(marker)
        return self.session.small_plots(
            self._table(), self._read_values(marker, self._mtime()))

    # -------------------------------------------------------------- choices

    def items(self):
        return [*self.markers, CELL_TYPES] if self.enabled() else [NAME]

    def choices(self, report):
        """{marker: {sample: gate or None}}, and the cell types."""
        if not self.enabled():
            return {NAME: 'off'}
        saved = report.get(NAME) or {}

        def gate(marker, suffix):
            try:
                return float(saved[f'{marker}, {suffix}'])
            except (KeyError, TypeError, ValueError):
                return None

        choices = {marker: {sample: gate(marker, suffix) for sample, suffix
                            in self.suffixes().items()}
                   for marker in self.markers}
        choices[CELL_TYPES] = self.classes()[0]
        return choices

    def is_saved(self, choices):
        if not self.enabled():
            return {NAME: True}
        saved = {marker: None not in choices[marker].values()
                 for marker in self.markers}
        classes, problem = self.classes()
        saved[CELL_TYPES] = bool(classes) and not problem
        return saved

    def describe(self):
        on = self.enabled()
        return {'on': on, 'inConfig': self.config.gating,
                'samples': list(self.suffixes()) if on else [],
                'problem': self.classes()[1] if on else None}

    def _before_edit(self):
        """Call with the lock held."""
        session = self.session
        session._check_idle()
        report = session._read_report()
        session._remember_output(NAME, self.choices(report))
        return report

    def switch(self, on):
        with self.session.lock:
            self._before_edit()
            record = self.session._read_record()
            record['gating_on'] = bool(on)
            self.session._write_record(record)

    def save(self, marker, sample, gate, rest=False):
        """Save a gate, with `rest` also for samples that have none yet."""
        self._check_marker(marker)
        try:
            gate = float(gate)
        except (TypeError, ValueError):
            gate = math.nan
        if not math.isfinite(gate):
            raise UserError('The gate must be a number.')
        with self.session.lock:
            report = self._before_edit()
            suffixes = self.suffixes()
            if sample not in suffixes:
                raise UserError(f'Sample {sample} has no cells in this step.')
            if report.get(NAME) is None:
                report[NAME] = {}
            for name, suffix in suffixes.items():
                key = f'{marker}, {suffix}'
                if name == sample or (rest and report[NAME].get(key) is None):
                    report[NAME][key] = gate
            self.session._write_report(report, NAME)

    def report_order(self):
        return [f'{marker}, {suffix}' for marker in self.markers
                for suffix in self.suffixes().values()]

    # ----------------------------------------------------------- cell types
    #
    # [{'name': 'Tumor', 'definition': ['+ECAD', '-CD45'], 'subsets': ['KI67']}]

    def _config_classes(self):
        """The config file's cell types, and what does not fit this table."""
        classes, problems = [], []
        for name, inner in self.config.classes.items():
            signs, subsets = {}, []
            for term in inner['definition']:
                if term.name not in self.markers:
                    problems.append(term.name)
                elif term.negated is not None:
                    signs[term.name] = '-' if term.negated else '+'
            for marker in map(str, inner.get('subsets') or []):
                if marker not in self.markers or marker in signs:
                    problems.append(marker)
                else:
                    subsets.append(marker)
            classes.append({
                'name': name, 'subsets': subsets,
                'definition': [sign + m for m, sign in signs.items()]})
        problem = None
        if problems:
            problem = (
                'The cell types in your config file use markers that are not '
                'in the data, or use one twice: '
                f'{", ".join(dict.fromkeys(problems))}. These were left out. '
                'Check the table and save it.')
        return classes, problem

    def classes(self):
        """(cell types, problem). Those saved here are used until the ones in
        the config file change."""
        classes, problem = self._config_classes()
        saved = self.session._read_record().get('classes')
        if saved and saved['config'] == classes:
            return saved['classes'], None
        return classes, problem

    def _parse_classes(self, classes):
        """Check cell types that come from the browser."""
        if not isinstance(classes, list):
            raise UserError('Cell types must be a list.')
        parsed = []
        for entry in classes:
            try:
                name = str(entry['name']).strip()
                definition = [str(term) for term in entry['definition']]
                subsets = [str(marker) for marker in entry['subsets']]
            except (KeyError, TypeError):
                raise UserError('Cell types are not in the expected form.'
                                ) from None
            if not name:
                raise UserError('Give every cell type a name.')
            used = [term[1:] for term in definition] + subsets
            if (any(term[:1] not in ('+', '-') for term in definition)
                    or not set(used) <= set(self.markers)
                    or len(set(used)) < len(used)):
                raise UserError(f'{name} has markers that cannot be used.')
            if len(subsets) > MOST_SUBTYPE_MARKERS:
                raise UserError(f'{name} has more than {MOST_SUBTYPE_MARKERS} '
                                'markers set to ±.')
            parsed.append({'name': name, 'definition': definition,
                           'subsets': subsets})
        names = [name for entry in parsed for name in self._signatures([entry])]
        if len(set(names)) < len(names) or 'unclassified' in names:
            twice = next((n for n in names if names.count(n) > 1),
                         'unclassified')
            raise UserError(f'The name {twice} is already taken.')
        return parsed

    @staticmethod
    def _as_config(classes):
        """In the form that Config makes of the config file."""
        return {c['name']: {
            'definition': [BooleanTerm.parse_str(t) for t in c['definition']],
            'subsets': list(c['subsets'])} for c in classes}

    def _signatures(self, classes):
        return expand_classes(self._as_config(classes), self.markers)

    @once_per_key(maxsize=1)
    def _patterns(self, mtime, gates):
        """(pattern number of each cell, table of distinct patterns with
        their cell counts), for {marker: {sample: gate}} given as JSON."""
        gates = json.loads(gates)
        samples = self._read_table(mtime)['Sample']
        codes, names = pd.factorize(samples)
        bits = np.zeros((len(samples), len(self.markers)), dtype=bool)
        for i, marker in enumerate(self.markers):
            gate = np.array([gates[marker][str(name)] for name in names])
            bits[:, i] = (self._read_values(marker, mtime) - gate[codes]) > 0
        packed = np.ascontiguousarray(np.packbits(bits, axis=1))
        rows = packed.view(f'V{packed.shape[1]}').ravel()
        _, first, numbers, counts = np.unique(
            rows, return_index=True, return_inverse=True, return_counts=True)
        table = pd.DataFrame(
            bits[first], columns=[f'{m}_bool' for m in self.markers])
        table['cells'] = counts
        return numbers.astype('<u4'), table

    def patterns(self):
        choices = self.choices(self.session._read_report())
        missing = [m for m in self.markers
                   if not self.enabled() or None in choices[m].values()]
        if missing:
            raise UserError('Save the gates of all markers first. '
                            'Not finished: ' + ', '.join(missing))
        del choices[CELL_TYPES]
        return self._patterns(self._mtime(), json.dumps(choices))

    def sample_patterns(self, sample):
        """Bytes: n uint32 pattern numbers, then n float32 (x, y)."""
        numbers, _ = self.patterns()
        table = self._table()
        mine = (table['Sample'] == sample).to_numpy()
        x, y = self.config.xCoordinateCol, self.config.yCoordinateCol
        return (numbers[mine].tobytes() +
                table.loc[mine, [x, y]].to_numpy('<f4').tobytes())

    def preview(self, classes):
        """What the cell types would make of the cells."""
        classes = self._parse_classes(classes)
        table = self.patterns()[1]
        cells = table['cells'].to_numpy()
        types, conflicts = [], {}
        of_pattern = np.full(len(table), -1)
        for number, entry in enumerate(classes):
            for name, terms in self._signatures([entry]).items():
                members = class_members(table, terms).to_numpy()
                for other in set(of_pattern[members]) - {-1}:
                    shared = members[of_pattern[members] == other]
                    pair = (types[other]['base'], number)
                    conflicts[pair] = (conflicts.get(pair, 0)
                                       + int(cells[shared].sum()))
                of_pattern[members] = len(types)
                types.append({'name': name, 'base': number,
                              'cells': int(cells[members].sum())})
        left = np.flatnonzero(of_pattern == -1)
        largest = left[np.argsort(-cells[left], kind='stable')[:12]]
        markers = np.array(self.markers)
        bits = table[[f'{m}_bool' for m in self.markers]].to_numpy()
        return {
            'cells': int(cells.sum()), 'types': types,
            'unclassified': int(cells[left].sum()),
            'conflicts': [{
                'first': classes[a]['name'], 'second': classes[b]['name'],
                'cells': n} for (a, b), n in conflicts.items()],
            'patterns': of_pattern.tolist(),
            'largest': [{'positive': markers[bits[i]].tolist(),
                         'cells': int(cells[i])} for i in largest],
        }

    def _check_conflicts(self, classes):
        conflicts = self.preview(classes)['conflicts']
        if conflicts:
            c = conflicts[0]
            raise UserError(
                f'{c["cells"]:,} cells fit both {c["first"]} and '
                f'{c["second"]}. Make them differ in at least one marker.')

    def save_classes(self, classes):
        classes = self._parse_classes(classes)
        if not classes:
            raise UserError('Add at least one cell type.')
        for entry in classes:
            if not (entry['definition'] or entry['subsets']):
                raise UserError(f'Choose at least one marker for {entry["name"]}.')
        with self.session.lock:
            self._before_edit()
            self._check_conflicts(classes)
            record = self.session._read_record()
            record['classes'] = {
                'classes': classes, 'config': self._config_classes()[0]}
            self.session._write_record(record)

    # ---------------------------------------------------------------- apply

    def apply(self, data, report):
        """What the module does once its window has been closed."""
        config = self.config
        if self.enabled():
            classes = self.classes()[0]
            self._check_conflicts(classes)  # gates may have changed since
            config = copy.copy(config)
            config.classes = self._as_config(classes)
            data = data[~data['Sample'].isin(config.samplesToRemoveGating)]
            os.makedirs(self.folder, exist_ok=True)
            log = ModuleLog(self.session._note)
            module_logger = logging.getLogger(gating.__module__)
            module_logger.addHandler(log)
            try:
                data = apply_gates(
                    data, config, self.markers, report, self.folder)
            except SystemExit:
                raise UserError(log.reason or 'Gating stopped. See the '
                                'terminal for details.') from None
            finally:
                module_logger.removeHandler(log)
        return reorganize_dfcolumns(
            data, self.session.markers, config.dimensionEmbedding, config)

    @staticmethod
    def outcome(data):
        if 'class' not in data:
            return {'skipped': True}
        return {'classified': float((data['class'] != 'unclassified').mean())}

    def plot(self, report):
        """Update the PDF pages whose cells or gates have changed."""
        if not self.enabled():
            return
        session, mtime = self.session, self._mtime()
        folder = os.path.join(self.folder, 'distributions')
        os.makedirs(folder, exist_ok=True)
        choices = self.choices(report)
        drawn = session._read_record().get('gating_pages', {})
        pages = {marker: [mtime, choices[marker]] for marker in self.markers}
        stale = [marker for marker in self.markers
                 if drawn.get(marker) != pages[marker] or not os.path.exists(
                     os.path.join(folder, f'{marker}.pdf'))]
        for number, marker in enumerate(stale, 1):
            session._note(
                f'Saving plots for {marker} ({number} of {len(stale)})')
            data = self._table()[['Sample', 'Condition', 'Replicate', 'Area']]
            data = data.assign(**{marker: self._read_values(marker, mtime)})
            generate_pdf(data, marker, self.markers, report, self.folder, folder)
        if stale:
            multipage_pdf(self.markers, folder)
            with session.lock:
                record = session._read_record()
                record['gating_pages'] = pages
                session._write_record(record)
