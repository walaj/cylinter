// The results: example cells of each cluster or cell type, how common it is in
// each sample, and its markers, all linked to the tissue image.

import { typeColor } from './celltypes.js';
import { NONE, css, paletteColor, percent } from './cellmap.js';
import { HeatMap, prepare } from './heatmap.js';

// of the counterstain and the markers, as in the galleries that CyLinter saves
const COLORS = [
  [0.5, 0.5, 0.5], [0, 1, 0], [1, 0, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 0.5, 0],
  [0.5, 0, 1], [0, 0.5, 1], [0.5, 1, 0], [1, 0, 0.5], [0, 1, 0.5], [0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0],
];
const OUTLINE = 'Outlines';
const BARS = { left: 46, right: 20, top: 40, bottom: 44 };

function node(tag, properties = {}, ...children) {
  const made = Object.assign(document.createElement(tag), properties);
  made.append(...children);
  return made;
}
const pText = p => (p < 0.001 ? '< 0.001' : `= ${+p.toPrecision(2)}`);

export class Results {
  // tissue: a viewer; overlay: the canvas above it; load(kind, population, sample): bytes of a gallery;
  // onPick(id): another population; onSample(name, cell): show a sample, and in it a cell if given
  constructor({ tissue, overlay, gallery, chart, heatmap, load, onPick, onSample, onError }) {
    Object.assign(this, { tissue, overlay, gallery, chart, load, onPick, onSample, onError });
    this.heat = new HeatMap(heatmap, {
      title: 'Average of each marker, compared between groups',
      onPick, describe: id => `${this.nameOf(id)}: ${this.sizeOf(id).toLocaleString()} cells`,
    });
    this.info = this.kind = this.picked = this.located = null;
    this.test = 0;
    this.hidden = new Set();  // markers that are switched off in the gallery
    this.shown = { kept: true, removed: false };
    this.tool = {  // a click in the image picks the population of that cell
      down: () => false, click: at => this.pickAt(at), hover: () => {}, doubleClick: () => {},
    };
    new ResizeObserver(() => { this.heat.draw(); this.drawChart(); }).observe(chart);
    new ResizeObserver(() => this.heat.draw()).observe(heatmap);
    chart.addEventListener('pointermove', e => {
      const over = this.barAt(e);
      chart.style.cursor = over ? 'pointer' : 'default';
      if (over !== this.over) { this.over = over; this.drawChart(); }
    });
    chart.addEventListener('pointerleave', () => { this.over = null; this.drawChart(); });
    chart.addEventListener('click', e => { const name = this.barAt(e); if (name) onSample(name); });
    this.observer = new IntersectionObserver(entries => {
      for (const { isIntersecting, target } of entries) if (isIntersecting) this.fill(target.entry);
    }, { root: gallery, rootMargin: '300px' });
  }

  setInfo(info) {
    this.info = info;
    this.cells = this.located = null;
    this.setKind(info.kinds.find(k => k.key === this.kind?.key)?.key || info.kinds[0]?.key);
  }

  setKind(key) {
    this.kind = this.info.kinds.find(k => k.key === key) || null;
    if (!this.kind) return;
    this.sorted = [...this.kind.populations].sort((a, b) => this.sizeOf(b.id) - this.sizeOf(a.id));
    const { populations } = this.kind;
    this.numbers = new Map(populations.map((p, i) => [p.id, i]));
    if (!this.numbers.has(this.picked)) this.picked = this.sorted[0]?.id ?? null;
    this.test = Math.min(this.test, Math.max(this.kind.comparisons.length - 1, 0));
  }

  get isCluster() { return this.kind?.label === 'Cluster'; }
  nameOf(id) { return this.isCluster ? `Cluster ${id}` : id; }
  population(id = this.picked) { return this.kind?.populations.find(p => p.id === id); }
  sizeOf(id) { return Object.values(this.population(id).counts).reduce((a, b) => a + b, 0); }
  color(id) { return this.isCluster ? paletteColor(+id) : typeColor(this.numbers.get(id)); }
  shareIn(sample, id = this.picked) {  // null if there is nothing to divide by
    const total = this.kind.totals[sample];
    return total ? (this.population(id).counts[sample] || 0) / total : null;
  }
  get comparison() { return this.kind?.comparisons[this.test]; }
  get tested() { return this.info.corrected ? 'q' : 'p'; }
  significance(id) { return this.comparison?.stats[id]?.[`${this.tested}val`] ?? null; }

  legend() {  // [name, css color, share of all cells, id]
    return (this.sorted || []).map(({ id, names }) => {
      const p = this.significance(id);
      return [this.isCluster ? `${id}  ${names.join(', ')}` : id, css(this.color(id)),
        `${percent(this.sizeOf(id) / this.info.cells)}${p !== null && p <= 0.05 ? `, ${this.tested} ${pText(p).replace('= ', '')}` : ''}`, id];
    });
  }

  // redraw everything that depends on the population
  show() {
    if (!this.kind) return;
    const { order, z, means } = this.kind;
    this.heat.show({ order, z, means, channels: this.info.channels, color: id => this.color(id), picked: this.picked });
    this.located = null;
    this.drawChart();
    this.paintTissue();
    this.makeGallery();
    this.drawOverlay();
  }

  // --------------------------------------------------------------- tissue

  setCells(sample, buffer) {
    const { kinds } = this.info, n = buffer.byteLength / (8 + 4 * kinds.length);
    this.sample = sample;
    this.cells = {
      n, xy: new Float32Array(buffer, 0, n * 2),
      groups: Object.fromEntries(kinds.map((k, i) => [k.key, new Int32Array(buffer, n * 8 + i * n * 4, n)])),
    };
    this.tissue.setPoints(this.cells.xy, new Uint8Array(n), n, [0, 1]);
    this.paintTissue();
    this.drawChart();
  }

  paintTissue() {
    if (!this.cells || !this.kind) return;
    const { n, groups } = this.cells, group = groups[this.kind.key], mine = this.numbers.get(this.picked);
    const colors = new Uint8Array(n * 4), show = new Uint8Array(n);
    const palette = this.kind.populations.map(p => this.color(p.id));
    for (let i = 0; i < n; i++) {
      colors.set(group[i] < 0 ? NONE : palette[group[i]], i * 4);
      show[i] = group[i] === mine ? this.shown.kept : this.shown.removed;
    }
    this.tissue.setColors(colors);
    this.tissue.setPicked(show, true);
  }

  pickAt(at) {
    if (!this.cells) return;
    const [y, x] = this.tissue.toImage(at), { n, xy, groups } = this.cells, group = groups[this.kind.key];
    let best = -1, least = Math.max(10 / this.tissue.view.zoom, 6) ** 2;
    for (let i = 0; i < n; i++) {
      const d = (xy[2 * i] - x) ** 2 + (xy[2 * i + 1] - y) ** 2;
      if (d < least) { least = d; best = i; }
    }
    if (best >= 0 && group[best] >= 0) this.onPick(this.kind.populations[group[best]].id);
  }

  // zoom to an example cell, and frame what its picture shows
  locate([x, y]) {
    this.located = [x, y];
    this.tissue.view = { x, y, zoom: Math.max(this.tissue.canvas.clientWidth / (this.info.window * 7), this.tissue.view.zoom) };
    this.tissue.fitted = false;
    this.tissue.draw();
    this.markExample();
  }

  drawOverlay() {
    const { overlay } = this, ratio = devicePixelRatio || 1;
    overlay.width = overlay.clientWidth * ratio; overlay.height = overlay.clientHeight * ratio;
    if (!this.located || !this.tissue.image) return;
    const c = overlay.getContext('2d'), side = this.info.window, half = Math.floor(side / 2);
    c.scale(ratio, ratio);
    const corner = this.located.map(v => Math.trunc(v) - half - 0.5);  // as cellcutter does
    const [x, y] = this.tissue.toScreen([corner[1], corner[0]]), size = side * this.tissue.view.zoom;
    c.strokeStyle = '#000'; c.lineWidth = 4; c.strokeRect(x, y, size, size);
    c.strokeStyle = '#f3d65c'; c.lineWidth = 2; c.strokeRect(x, y, size, size);
  }

  // -------------------------------------------------------------- gallery

  makeGallery() {
    this.observer.disconnect();
    this.markers = null;
    this.parts = this.info.samples.filter(s => this.population()?.counts[s]).map(sample => {
      const count = this.population().counts[sample], grid = node('div', { className: 'examples' });
      const section = node('section', {}, node('h3', { textContent: sample },
        node('small', { textContent: `${count.toLocaleString()} cells${count > this.info.examples ? `, ${this.info.examples} picked at random` : ''}` })), grid);
      // the space is reserved, so that later samples do not all load at once
      grid.style.minHeight = '90px';
      return section.entry = { sample, section, grid, kind: this.kind.key, population: this.picked };
    });
    this.toggles = node('div', { className: 'toggles' });
    this.gallery.replaceChildren(this.toggles, ...this.parts.map(p => p.section));
    this.gallery.scrollTop = 0;
    for (const { section } of this.parts) this.observer.observe(section);
  }

  async fill(part) {
    if (part.asked) return;
    part.asked = true;
    try {
      const buffer = await this.load(part.kind, part.population, part.sample);
      if (!this.parts.includes(part)) return;
      const length = new DataView(buffer).getUint32(0, true);
      const about = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
      if (about.problem) { part.grid.replaceChildren(node('p', { textContent: about.problem })); return; }
      Object.assign(part, { about, images: new Uint8Array(buffer, 4 + length) });
      const [height, width] = about.side;
      part.buttons = about.cells.map(cell => {
        const button = node('button', { title: 'Show this cell in the image', onclick: () => this.onSample(part.sample, cell) },
          node('canvas', { width, height }));
        button.cell = cell;
        return button;
      });
      part.grid.replaceChildren(...part.buttons);
      part.grid.style.minHeight = '';
      if (!this.markers) { this.markers = [...about.markers, ...(about.outlines ? [OUTLINE] : [])]; this.makeToggles(); }
      this.paint(part);
      this.markExample();
    } catch (error) {
      part.asked = false;
      this.onError(error);
    }
  }

  makeToggles() {
    this.toggles.replaceChildren(...this.markers.map((marker, i) => {
      const color = marker === OUTLINE ? [1, 1, 1] : COLORS[i % COLORS.length], dot = node('span', { className: 'swatch' });
      dot.style.background = css(color.map(v => v * 255));
      const button = node('button', { title: `Show or hide ${marker}`, onclick: () => {
        if (!this.hidden.delete(marker)) this.hidden.add(marker);
        button.setAttribute('aria-pressed', !this.hidden.has(marker));
        this.parts.forEach(part => this.paint(part));
      } }, dot, marker);
      button.setAttribute('aria-pressed', !this.hidden.has(marker));
      return button;
    }));
  }

  // the same sum of colors as in the saved galleries
  paint({ about, images, buttons }) {
    if (!buttons) return;
    const [height, width] = about.side, area = height * width, n = buttons.length;
    const channels = [...about.markers.map((m, i) => [m, COLORS[i % COLORS.length]]),
      ...(about.outlines ? [[OUTLINE, [0.25, 0.25, 0.25]]] : [])]
      .map(([marker, color], i) => [i * n * area, color, marker]).filter(([, , marker]) => !this.hidden.has(marker));
    buttons.forEach((button, k) => {
      const image = new ImageData(width, height), { data } = image;
      for (let i = 0; i < area; i++) {
        let r = 0, g = 0, b = 0;
        for (const [from, color] of channels) {
          const v = images[from + k * area + i];
          r += v * color[0]; g += v * color[1]; b += v * color[2];
        }
        data[4 * i] = r; data[4 * i + 1] = g; data[4 * i + 2] = b; data[4 * i + 3] = 255;  // clamped at 255
      }
      button.firstChild.getContext('2d').putImageData(image, 0, 0);
    });
  }

  // bring the examples of the open sample into view, unless some already are
  reveal() {
    const section = this.parts?.find(p => p.sample === this.sample)?.section, frame = this.gallery.getBoundingClientRect();
    if (!section) return;
    const { top, bottom } = section.getBoundingClientRect();
    if (bottom < frame.top + 80 || top > frame.bottom - 80) this.gallery.scrollTop += top - frame.top - 48;
  }

  markExample() {
    const at = this.located;
    for (const { sample, buttons = [] } of this.parts || []) {
      for (const b of buttons) b.setAttribute('aria-pressed', !!at && sample === this.sample && b.cell[0] === at[0] && b.cell[1] === at[1]);
    }
  }

  // ------------------------------------------------- how common it is

  // samples side by side, those of one group together
  columns() {
    const { samples } = this.info, { comparison } = this;
    if (!comparison) return [{ name: '', samples }];
    return [comparison.control, comparison.test].map(name => ({ name, samples: samples.filter(s => comparison.groups[s] === name) }));
  }

  barLayout() {
    const groups = this.columns().filter(g => g.samples.length), width = this.chart.clientWidth - BARS.left - BARS.right;
    const n = groups.reduce((sum, g) => sum + g.samples.length, 0), gap = 26;
    const w = Math.min((width - gap * (groups.length - 1)) / n, 56);
    let x = BARS.left;
    return groups.map(g => {
      const from = x, bars = g.samples.map(sample => { const at = x; x += w; return { sample, x: at, w }; });
      const placed = { ...g, from, to: x, bars };
      x += gap;
      return placed;
    });
  }

  barAt(e) {
    if (!this.kind || !this.chart.clientWidth || e.offsetY < BARS.top) return null;
    return this.barLayout().flatMap(g => g.bars).find(b => e.offsetX >= b.x && e.offsetX < b.x + b.w)?.sample ?? null;
  }

  drawChart() {
    if (!this.kind || !this.chart.clientWidth || this.picked === null) return;
    const { c, width, height } = prepare(this.chart), layout = this.barLayout();
    const known = this.info.samples.map(s => this.shareIn(s)).filter(v => v !== null);
    const high = Math.max(...known, 1e-9), bottom = height - BARS.bottom, y = v => bottom - v / high * (bottom - BARS.top);
    const text = v => (this.info.denominator === null ? percent(v) : v.toPrecision(2));
    c.fillStyle = '#eef1f4';
    c.fillText(this.over ? `${this.over}: ${this.shareIn(this.over) === null ? 'no cells to compare with' : text(this.shareIn(this.over))}`
      : this.info.denominator === null ? 'Share of cells in each sample'
        : `Cells for each cell of ${this.info.denominator}`, 16, 16, width - 32);
    c.strokeStyle = '#59636f'; c.fillStyle = '#b4bec9'; c.lineWidth = 1; c.textAlign = 'right';
    for (const v of [0, high]) {
      c.beginPath(); c.moveTo(BARS.left, y(v) + 0.5); c.lineTo(width - BARS.right, y(v) + 0.5); c.stroke();
      c.fillText(text(v), BARS.left - 6, y(v));
    }
    c.textAlign = 'center';
    for (const { name, bars, from, to } of layout) {
      const values = bars.map(b => this.shareIn(b.sample)).filter(v => v !== null);
      const color = css(this.color(this.picked));
      for (const { sample, x, w } of bars) {
        const v = this.shareIn(sample), pad = w > 6 ? Math.min(w * 0.12, 4) : 0;
        c.fillStyle = color;
        c.globalAlpha = this.over === sample || (!this.over && sample === this.sample) ? 1 : 0.6;
        if (v !== null) c.fillRect(x + pad, y(v), w - 2 * pad, bottom - y(v));
        c.globalAlpha = 1;
        c.fillStyle = '#b4bec9';
        if (c.measureText(sample).width < w) c.fillText(sample, x + w / 2, bottom + 12);
      }
      if (!name) continue;
      c.fillStyle = '#eef1f4';
      c.fillText(name, (from + to) / 2, bottom + 30, to - from + 24);
      if (values.length > 1) {  // the mean of the group, which is what is compared
        const at = y(values.reduce((a, b) => a + b, 0) / values.length);
        c.strokeStyle = '#eef1f4'; c.lineWidth = 2; c.setLineDash([5, 4]);
        c.beginPath(); c.moveTo(from, at); c.lineTo(to, at); c.stroke(); c.setLineDash([]);
      }
    }
  }

  // what the comparison of two groups found, in words
  compared() {
    const { comparison, kind } = this;
    if (!comparison) return kind.reasons[0] ? `Groups were not compared. ${kind.reasons[0]}` : '';
    const s = comparison.stats[this.picked], value = this.significance(this.picked);
    if (!s || s.ratio === null) return '';
    const times = 2 ** Math.abs(s.ratio);
    const much = !(times < 1000) ? (s.ratio > 0 ? `Only found in ${comparison.test}` : `Only found in ${comparison.control}`)
      : times < 1.005 ? `On average as common in ${comparison.test} as in ${comparison.control}`
        : `On average ${times.toPrecision(3)} times ${s.ratio > 0 ? 'more' : 'less'} common in ${comparison.test} than in ${comparison.control}`;
    return `${much}. ${value === null ? 'There are too few samples for a test.' : `${this.tested} ${pText(value)} (Welch’s t-test${this.info.corrected ? ', corrected for multiple tests' : ''}).`}`;
  }
}
