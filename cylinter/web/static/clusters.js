// The cluster check: a map of cells arranged by marker expression, linked to
// the tissue image, and a chart of the clusters with the two cutoffs.

import { CellMap, NONE, css, paletteColor, percent } from './cellmap.js';

const STATUS = [
  ['Kept', [150, 172, 196]], ['Removed', [235, 70, 95]],
  ['Restored', [84, 214, 160]], ['Newly removed', [255, 176, 66]],
];
const [KEPT, REMOVED, RESTORED, DROPPED] = [0, 1, 2, 3];
const CLEAN_LINE = '#6db3ff', NOISY_LINE = '#ff8a7a';
const MARGIN = { left: 62, right: 30, top: 38, bottom: 30 };

export class Clusters extends CellMap {
  modes = { After: 'After', Before: 'Before', Cluster: 'Cluster', Step: 'Removed by', Sample: 'Sample', Marker: 'Marker' };
  colorBy = 'After';

  // onCutoffs([clean, noisy]): a line moved. onStart: it is about to.
  constructor({ chart, onStart, onCutoffs, ...rest }) {
    super(rest);
    Object.assign(this, { chart, onCutoffs });
    new ResizeObserver(() => this.drawChart()).observe(chart);
    this.listen(onStart);
  }

  load(info, buffer, fields) {
    const n = info.cells;
    this.cutoffs = null;
    this.fields = fields;
    this.place(info, {
      n, xy: new Float32Array(buffer, 0, n * 2), tissue: new Float32Array(buffer, n * 8, n * 2),
      sample: new Uint16Array(buffer, n * 16, n), filter: new Uint8Array(buffer, n * 18, n), result: new Uint8Array(n),
    });
  }

  setLabels(buffer, names) {
    const labels = this.cells.labels = new Int32Array(buffer), found = new Map();
    for (let i = 0; i < labels.length; i++) {
      let c = found.get(labels[i]);
      if (!c) found.set(labels[i], c = { id: labels[i], size: 0, clean: 0, names: names[labels[i]] || [] });
      c.size++;
      if (!this.cells.filter[i]) c.clean++;
    }
    this.byId = found;
    this.clusters = [...found.values()].sort((a, b) =>
      (a.id < 0) - (b.id < 0) || b.clean / b.size - a.clean / a.size || a.id - b.id);
    this.clear();
  }

  // The module's rule. Returns the number of cells in each STATUS.
  setCutoffs(clean, noisy) {
    this.cutoffs = [clean, noisy];
    for (const c of this.clusters) {
      c.kept = c.id < 0 ? false : c.clean / c.size >= clean ? true
        : (c.size - c.clean) / c.size >= noisy ? false : null;  // null: as before
    }
    const { labels, filter, result } = this.cells, counts = [0, 0, 0, 0];
    for (let i = 0; i < labels.length; i++) {
      const { kept } = this.byId.get(labels[i]), was = !filter[i];
      result[i] = kept === null || kept === was ? (was ? KEPT : REMOVED) : kept ? RESTORED : DROPPED;
      counts[result[i]]++;
    }
    this.paint();
    this.drawChart();
    return counts;
  }

  // --------------------------------------------------------------- colors

  colorOf() {  // a function from cell number to color
    const { labels, filter, sample, result } = this.cells;
    switch (this.colorBy) {
      case 'Before': return i => STATUS[filter[i] ? REMOVED : KEPT][1];
      case 'Cluster': return i => (labels[i] < 0 ? NONE : paletteColor(labels[i]));
      case 'Step': return i => (filter[i] ? paletteColor(filter[i] - 1) : NONE);
      case 'Sample': return i => paletteColor(sample[i]);
      case 'Marker': return this.markerColor();
      default: return i => STATUS[result[i]][1];
    }
  }

  legend() {  // [name, css color]
    if (!this.clusters) return [];
    const some = (names, color) => names.map((name, i) => [name, css(color(i))]);
    switch (this.colorBy) {
      case 'Before': return STATUS.slice(0, 2).map(([name, color]) => [name, css(color)]);
      case 'Cluster': return [['Unclustered', css(NONE)]];
      case 'Step': return [['Kept', css(NONE)], ...some(this.info.filters.map(f => this.fields[f] || f), paletteColor)];
      case 'Sample': return some(this.info.samples, paletteColor);
      case 'Marker': return [];
      default: return STATUS.map(([name, color]) => [name, css(color)]);
    }
  }

  isShown(i) {
    const kept = this.cells.result[i] === KEPT || this.cells.result[i] === RESTORED;
    return kept ? this.shown.kept : this.shown.removed;
  }

  detailsOf(selected, size) {
    let clean = 0;
    for (let i = 0; i < selected.length; i++) if (selected[i] && !this.cells.filter[i]) clean++;
    return `${(100 * clean / size).toFixed(1)}% kept before`;
  }

  // ----------------------------------------------------------------- chart

  bars() {
    const width = this.chart.clientWidth - MARGIN.left - MARGIN.right, gap = this.clusters.length > 60 ? 0 : 2;
    const least = Math.min(4, width / this.clusters.length / 2);
    const free = Math.max(width - this.clusters.length * (least + gap), 0);
    let x = MARGIN.left;
    return this.clusters.map(c => {
      const bar = { c, x, w: least + free * c.size / this.cells.n };
      x += bar.w + gap;
      return bar;
    });
  }

  toY(v) { return MARGIN.top + (1 - v) * (this.chart.clientHeight - MARGIN.top - MARGIN.bottom); }

  drawChart() {
    const { chart } = this, ratio = devicePixelRatio || 1, [width, height] = [chart.clientWidth, chart.clientHeight];
    if (!width) return;
    chart.width = width * ratio; chart.height = height * ratio;
    if (!this.clusters || !this.cutoffs) return;
    const c = chart.getContext('2d'), font = getComputedStyle(document.documentElement).fontFamily;
    c.scale(ratio, ratio);
    c.font = `12px ${font}`;
    c.textBaseline = 'middle';
    const right = width - MARGIN.right, [zero, one] = [this.toY(0), this.toY(1)];
    c.fillStyle = '#b4bec9'; c.textAlign = 'right';
    for (const v of [0, 0.5, 1]) c.fillText(percent(v), MARGIN.left - 10, this.toY(v));
    c.textAlign = 'center';
    c.fillText('Clusters, as wide as their share of cells. Height: how much of each was kept before', (MARGIN.left + right) / 2, height - 12);

    for (const { c: cluster, x, w } of this.bars()) {
      const y = this.toY(cluster.clean / cluster.size);
      c.globalAlpha = this.cluster === null || this.cluster === cluster.id ? 1 : 0.4;
      c.fillStyle = css(STATUS[cluster.kept === true ? RESTORED : REMOVED][1]);
      c.fillRect(x, one, w, y - one);
      c.fillStyle = css(STATUS[cluster.kept === false ? DROPPED : KEPT][1]);
      c.fillRect(x, y, w, zero - y);
      if (this.cluster === cluster.id) { c.strokeStyle = '#fff'; c.lineWidth = 2; c.strokeRect(x, one, w, zero - one); }
      c.globalAlpha = 1;
      const name = cluster.id < 0 ? 'None' : `${cluster.id}`;
      if (w > c.measureText(name).width + 4) { c.fillStyle = '#1b1e22'; c.fillText(name, x + w / 2, zero - 10); }
    }

    this.lines().forEach(([v, color]) => {
      const y = this.toY(v);
      for (const [style, w] of [['#22262b', 4], [color, 2]]) {
        c.strokeStyle = style; c.lineWidth = w;
        c.beginPath(); c.moveTo(MARGIN.left, y); c.lineTo(right + 14, y); c.stroke();
      }
      c.fillStyle = color;
      c.beginPath(); c.arc(right + 16, y, 7, 0, 7); c.fill();
    });

    c.textAlign = 'left'; c.fillStyle = '#eef1f4';
    const over = this.over;
    c.fillText(!over ? 'Click a cluster to find its cells. Drag the lines to change which clusters are kept or removed as a whole.'
      : `${over.id < 0 ? 'Cells in no cluster (always removed)' : `Cluster ${over.id}`}: ${over.size.toLocaleString()} cells, ` +
        `${percent(over.clean / over.size)} kept before${over.names.length ? `. High in ${over.names.join(', ')}` : ''}`,
    MARGIN.left, 16);
  }

  lines() { return [[this.cutoffs[0], CLEAN_LINE], [1 - this.cutoffs[1], NOISY_LINE]]; }

  listen(onStart) {
    const { chart } = this;
    let active = null;
    const nearest = e => {
      if (!this.clusters || !this.cutoffs) return null;
      const d = this.lines().map(([v]) => Math.abs(this.toY(v) - e.offsetY));
      if (Math.min(...d) > 7) return null;
      if (d[0] === d[1]) return e.offsetY <= this.toY(this.cutoffs[0]) ? 0 : 1;
      return d[0] < d[1] ? 0 : 1;
    };
    const barAt = e => (this.clusters ? this.bars().find(b => e.offsetX >= b.x && e.offsetX < b.x + b.w)?.c : null);
    chart.addEventListener('pointerdown', e => {
      active = nearest(e);
      if (active !== null) { chart.setPointerCapture(e.pointerId); onStart(); return; }
      const cluster = barAt(e);
      if (cluster) this.selectCluster(cluster.id);
    });
    chart.addEventListener('pointermove', e => {
      const over = active === null ? barAt(e) || null : null;
      chart.style.cursor = active !== null || nearest(e) !== null ? 'ns-resize' : over ? 'pointer' : 'default';
      if (active === null) {
        if (over !== this.over) { this.over = over; this.drawChart(); }
        return;
      }
      const span = this.toY(0) - this.toY(1);
      const v = Math.round(Math.min(Math.max((this.toY(0) - e.offsetY) / span, 0), 1) * 100) / 100;
      const [clean, noisy] = this.cutoffs, tidy = x => +x.toFixed(4);
      this.onCutoffs(active ? [clean, tidy(1 - Math.min(v, clean))] : [Math.max(v, tidy(1 - noisy)), noisy]);
    });
    for (const type of ['pointerup', 'pointercancel']) chart.addEventListener(type, () => { active = null; });
    chart.addEventListener('pointerleave', () => { if (this.over) { this.over = null; this.drawChart(); } });
  }
}
