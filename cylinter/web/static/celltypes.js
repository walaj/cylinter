// Table of cell types: one row per type, one column per marker. A cell of the
// table says whether that marker must be positive, negative, or splits the
// type into subtypes with and without it.

const NEXT = { '': '+', '+': '-', '-': '±', '±': '' };
const MEANING = { '': 'ignored', '+': 'positive', '-': 'negative', '±': 'counted separately with and without' };
export const TYPE_COLORS = [
  [255, 200, 60], [90, 180, 255], [255, 105, 130], [110, 220, 130], [200, 140, 255],
  [255, 150, 60], [80, 225, 215], [240, 130, 215], [185, 205, 80], [160, 170, 255],
];
export const OTHER = [120, 130, 142];
export const typeColor = i => TYPE_COLORS[i % TYPE_COLORS.length];

const marksOf = type => new Map([
  ...type.definition.map(term => [term.slice(1), term[0]]),
  ...type.subsets.map(marker => [marker, '±']),
]);

export class CellTypes {
  constructor(root, { onChange }) {
    this.root = root;
    this.onChange = onChange;
    this.markers = this.types = [];
    this.preview = null;
  }

  // the order of terms has no meaning; one order makes tables comparable
  tidy(types) {
    return types.map(type => this.build(type.name, marksOf(type)));
  }

  build(name, marks) {
    const used = this.markers.filter(m => marks.get(m));
    return {
      name, definition: used.filter(m => marks.get(m) !== '±').map(m => marks.get(m) + m),
      subsets: used.filter(m => marks.get(m) === '±'),
    };
  }

  change(index, type) {
    this.onChange(type ? this.types.with(index, type) : this.types.toSpliced(index, 1));
  }

  add(positive = null) {
    let n = this.types.length + 1;
    while (this.types.some(t => t.name === `Type ${n}`)) n++;
    // from a group of cells: exactly its pattern, to be loosened by hand
    const marks = new Map(positive ? this.markers.map(m => [m, positive.includes(m) ? '+' : '-']) : []);
    this.onChange([...this.types, this.build(`Type ${n}`, marks)]);
    const input = this.root.querySelector('tbody tr:last-of-type input');
    input?.focus();
    input?.select();
  }

  show(types) {
    const focused = this.root.contains(document.activeElement) && document.activeElement.dataset.at;
    this.types = types;
    const make = (tag, properties = {}, ...children) => {
      const node = Object.assign(document.createElement(tag), properties);
      node.append(...children);
      return node;
    };
    const head = make('tr', {}, make('th', { textContent: 'Cell type', scope: 'col' }),
      ...this.markers.map(m => make('th', { className: 'marker', scope: 'col', title: m }, make('span', { textContent: m }))),
      make('th', { textContent: 'Cells', className: 'count', scope: 'col' }), make('th'));
    const rows = types.map((type, index) => {
      const marks = marksOf(type), dot = make('span', { className: 'swatch' });
      dot.style.background = `rgb(${typeColor(index)})`;
      const name = make('input', { type: 'text', value: type.name, ariaLabel: `Name of cell type ${index + 1}`, spellcheck: false });
      name.dataset.at = `${index} name`;
      name.onchange = () => {
        if (name.value.trim()) this.change(index, { ...type, name: name.value.trim() });
        else name.value = type.name;
      };
      name.onkeydown = e => { if (e.key === 'Enter') name.blur(); };
      const remove = make('button', { type: 'button', textContent: '×', title: `Delete ${type.name}`, ariaLabel: `Delete ${type.name}` });
      remove.onclick = () => this.change(index, null);
      return make('tr', {}, make('th', { scope: 'row' }, dot, name),
        ...this.markers.map(marker => {
          const mark = marks.get(marker) || '';
          const button = make('button', {
            type: 'button', textContent: mark.replace('-', '−'), title: `${type.name}, ${marker}: ${MEANING[mark]}`,
            ariaLabel: `${type.name}, ${marker}: ${MEANING[mark]}`,
          });
          button.dataset.mark = mark;
          button.dataset.at = `${index} ${marker}`;
          button.onclick = () => this.change(index, this.build(type.name, marks.set(marker, NEXT[mark])));
          return make('td', {}, button);
        }),
        make('td', { className: 'count' }), make('td', {}, remove));
    });
    const add = make('button', { type: 'button', textContent: 'Add cell type', id: 'add-type' });
    add.setAttribute('aria-keyshortcuts', 'N');
    add.onclick = () => this.add();
    const copy = make('button', { type: 'button', textContent: 'Copy for config file', title: 'Copies these types as the "classes" setting, for running gating outside the browser' });
    copy.onclick = async () => {
      try {
        await navigator.clipboard.writeText(this.asConfig());
        copy.textContent = 'Copied';
      } catch { copy.textContent = 'Could not copy'; }
    };
    this.root.replaceChildren(
      make('div', { className: 'scroll' }, make('table', {}, make('thead', {}, head), make('tbody', {}, ...rows))),
      make('p', { className: 'key' }, add, 'Click a square: + must be positive, − must be negative, ± counted with and without, blank ignored.', copy),
    );
    if (focused) [...this.root.querySelectorAll('[data-at]')].find(n => n.dataset.at === focused)?.focus();
    this.showCounts();
  }

  setPreview(preview) {
    this.preview = preview;
    this.showCounts();
  }

  // text for the config file, which the pipeline reads outside the browser.
  // JSON strings and lists are valid YAML.
  asConfig() {
    if (!this.types.length) return 'classes: null\n';
    const list = terms => `[${terms.map(t => JSON.stringify(t)).join(', ')}]`;
    return `classes:\n${this.types.map(t => `  ${JSON.stringify(t.name)}:\n    definition: ${list(t.definition)}\n    subsets: ${list(t.subsets)}\n`).join('')}`;
  }

  showCounts() {
    this.root.querySelectorAll('tbody .count').forEach((cell, index) => {
      if (!this.preview) { cell.textContent = ''; return; }
      const cells = this.preview.types.filter(t => t.base === index).reduce((sum, t) => sum + t.cells, 0);
      cell.textContent = `${cells.toLocaleString()} (${(100 * cells / (this.preview.cells || 1)).toFixed(1)}%)`;
    });
  }
}
