// The clustering step: a map of the kept cells, a chart of what other cluster
// sizes would give, and a heat map of the markers that make up each cluster.

import { typeColor } from './celltypes.js';
import { CellMap, NONE, css, paletteColor, percent } from './cellmap.js';

const NOTHING = 65535;
const SWEEP = { left: 16, right: 26, top: 38, bottom: 30 };
const HEAT = { right: 16, top: 56, bottom: 10 };
const ROWS = [
  { name: 'Clusters', key: 'clusters', color: '#eef1f4', show: v => v.toLocaleString() },
  { name: 'Cells in no cluster', key: 'unclustered', color: '#ff8a7a', show: percent },
  { name: 'Silhouette', key: 'silhouette', color: '#6db3ff', show: v => (v === null ? 'none' : v.toFixed(2)) },
];
const LOW = [74, 134, 214], MIDDLE = [44, 50, 58], HIGH = [255, 196, 70];
const heat = (z, limit) => {  // limit: standard deviations with full color
  const t = Math.min(Math.abs(z) / limit, 1), end = z < 0 ? LOW : HIGH;
  return css(MIDDLE.map((v, k) => Math.round(v + (end[k] - v) * t)));
};
const share = (n, of) => percent(n / (of || 1));

function prepare(canvas) {
  const ratio = devicePixelRatio || 1, { clientWidth: width, clientHeight: height } = canvas;
  canvas.width = width * ratio; canvas.height = height * ratio;
  const c = canvas.getContext('2d');
  c.scale(ratio, ratio);
  c.font = `12px ${getComputedStyle(document.documentElement).fontFamily}`;
  c.textBaseline = 'middle';
  return { c, width, height };
}

export class Embedding extends CellMap {
  colorBy = 'Cluster';

  // onSize(size): a size was picked in the chart
  constructor({ sweep, heatmap, onSize, ...rest }) {
    super(rest);
    Object.assign(this, { sweep, heatmap, onSize });
    this.tried = new Map();  // { size: { clusters, unclustered, silhouette } }
    const observer = new ResizeObserver(() => this.drawChart());
    observer.observe(sweep);
    observer.observe(heatmap);
    this.listen();
  }

  load(info, buffer) {
    const n = info.cells, d = info.dimension;
    this.tried.clear();
    this.size = this.summary = null;
    this.places = new Float32Array(buffer, 0, n * d);
    this.angles = [-130, 10];  // as in the plots that CyLinter saves
    const at = 4 * n * d, numbers = k => new Uint16Array(buffer, at + n * 8 + k * n * 2, n);
    this.place(info, {
      n, xy: d === 3 ? this.project() : this.places, tissue: new Float32Array(buffer, at, n * 2),
      sample: numbers(0), type: numbers(1), group: numbers(2),
    }, d === 3 ? [-this.radius, this.radius] : null);
    this.modes = {
      Cluster: 'Cluster', ...(info.types && { Type: 'Cell type' }), Sample: 'Sample',
      ...(info.annotation && { Group: info.annotation.name }), Marker: 'Marker',
    };
    if (!this.modes[this.colorBy]) this.colorBy = 'Cluster';
  }

  // ----------------------------------------------------- three dimensions

  project() {
    const { places } = this, n = places.length / 3, xy = new Float32Array(n * 2);
    if (!this.middle || this.middleOf !== places) {
      const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
      places.forEach((v, i) => { const k = i % 3; low[k] = Math.min(low[k], v); high[k] = Math.max(high[k], v); });
      this.middle = low.map((v, k) => (v + high[k]) / 2);
      this.middleOf = places;
      let most = 0;
      for (let i = 0; i < places.length; i += 3) {
        most = Math.max(most, Math.hypot(...this.middle.map((m, k) => places[i + k] - m)));
      }
      this.radius = most || 1;  // so that the size stays the same while turning
    }
    const [turn, tilt] = this.angles.map(a => a * Math.PI / 180), [a, b, c] = this.middle;
    const right = [-Math.sin(turn), Math.cos(turn)];
    const up = [-Math.sin(tilt) * Math.cos(turn), -Math.sin(tilt) * Math.sin(turn), Math.cos(tilt)];
    for (let i = 0; i < n; i++) {
      const x = places[3 * i] - a, y = places[3 * i + 1] - b, z = places[3 * i + 2] - c;
      xy[2 * i] = x * right[0] + y * right[1];
      xy[2 * i + 1] = x * up[0] + y * up[1] + z * up[2];
    }
    return xy;
  }

  turn(angles) {
    this.angles = angles;
    this.cells.xy = this.scaled(this.project());
    this.path = null;  // it no longer surrounds the same cells
    this.map.movePoints(this.cells.xy);
  }

  // ------------------------------------------------------------- clusters

  setLabels(buffer, summary, size) {
    const labels = this.cells.labels = new Int32Array(buffer), found = new Map(), { places } = this, d = this.info.dimension;
    for (let i = 0; i < labels.length; i++) {
      let c = found.get(labels[i]);
      if (!c) found.set(labels[i], c = { id: labels[i], size: 0, names: summary.names[labels[i]] || [], sum: new Array(d).fill(0), least: Infinity });
      c.size++;
      for (let k = 0; k < d; k++) c.sum[k] += places[i * d + k];
    }
    // the number is written on the cell nearest to the middle of the cluster
    for (let i = 0; i < labels.length; i++) {
      const c = found.get(labels[i]);
      let far = 0;
      for (let k = 0; k < d; k++) far += (places[i * d + k] - c.sum[k] / c.size) ** 2;
      if (far < c.least) { c.least = far; c.middle = i; }
    }
    this.byId = found;
    this.clusters = [...found.values()].filter(c => c.id >= 0).sort((a, b) => b.size - a.size);
    this.summary = summary;
    this.size = size;
    this.clear();
    this.paint();
    this.drawChart();
    this.drawOverlay();
  }

  drawNames(c) {
    if (!this.clusters || this.clusters.length > 80) return;
    c.font = `600 13px ${getComputedStyle(document.documentElement).fontFamily}`;
    c.textAlign = 'center'; c.textBaseline = 'middle'; c.lineWidth = 4; c.lineJoin = 'round';
    c.strokeStyle = 'rgba(0, 0, 0, 0.8)'; c.fillStyle = '#fff';
    const { xy } = this.cells;
    for (const { id, middle } of this.clusters) {
      if (this.cluster !== null && this.cluster !== id) continue;
      const at = this.map.toScreen([xy[2 * middle + 1], xy[2 * middle]]);
      c.strokeText(id, ...at); c.fillText(id, ...at);
    }
  }

  colorOf() {
    const { labels, sample, type, group } = this.cells;
    switch (this.colorBy) {
      case 'Type': return i => (type[i] === NOTHING ? NONE : typeColor(type[i]));
      case 'Sample': return i => paletteColor(sample[i]);
      case 'Group': return i => paletteColor(group[i]);
      case 'Marker': return this.markerColor();
      default: return i => (labels[i] < 0 ? NONE : paletteColor(labels[i]));
    }
  }

  legend() {  // [name, css color, share of cells, cluster to select]
    if (!this.clusters) return [];
    const { n } = this.cells;
    const count = (numbers, names, color, other) => {
      const counts = new Array(names.length).fill(0);
      let none = 0;
      for (const v of numbers) if (v === NOTHING) none++; else counts[v]++;
      const rows = names.map((name, i) => [name, css(color(i)), share(counts[i], n)]);
      return none ? [...rows, [other, css(NONE), share(none, n)]] : rows;
    };
    switch (this.colorBy) {
      case 'Type': return count(this.cells.type, this.info.types, typeColor, 'Unclassified');
      case 'Sample': return count(this.cells.sample, this.info.samples, paletteColor);
      case 'Group': return count(this.cells.group, this.info.annotation.values, paletteColor);
      case 'Marker': return [];
      default: {
        const none = this.byId.get(-1);
        return [...this.clusters.map(c => [`${c.id}  ${c.names.join(', ')}`, css(paletteColor(c.id)), share(c.size, n), c.id]),
          ...(none ? [['In no cluster', css(NONE), share(none.size, n), -1]] : [])];
      }
    }
  }

  isShown(i) { return this.cells.labels[i] >= 0 ? this.shown.kept : this.shown.removed; }

  detailsOf(selected, size) {  // the most common cell types
    const { types } = this.info;
    if (!types) return `${share(size, this.cells.n)} of all`;
    const counts = new Array(types.length + 1).fill(0);
    selected.forEach((flag, i) => { if (flag) counts[Math.min(this.cells.type[i], types.length)]++; });
    return counts.map((n, i) => [n, types[i] || 'unclassified']).filter(([n]) => n).sort((a, b) => b[0] - a[0])
      .slice(0, 3).map(([n, name]) => `${share(n, size)} ${name}`).join(', ');
  }

  // --------------------------------------------------------------- charts

  addTried(result) { this.tried.set(result.size, result); this.drawSweep(); }

  drawChart() { this.drawSweep(); this.drawHeat(); }

  sizes() { return [...this.tried.keys()].sort((a, b) => a - b); }

  toX(size) {
    const sizes = this.sizes(), [from, to] = [Math.log(sizes[0]), Math.log(sizes.at(-1))];
    const width = this.sweep.clientWidth - SWEEP.left - SWEEP.right;
    return SWEEP.left + (to > from ? (Math.log(size) - from) / (to - from) : 0.5) * width;
  }

  drawSweep() {
    if (!this.sweep.clientWidth) return;
    const { c, width, height } = prepare(this.sweep), sizes = this.sizes();
    if (!sizes.length) return;
    const shown = this.overSize ?? this.size, right = width - SWEEP.right;
    const tall = (height - SWEEP.top - SWEEP.bottom) / ROWS.length;
    c.fillStyle = '#eef1f4';
    c.fillText(sizes.length < 2 ? 'Other sizes' : 'Click to use another size', SWEEP.left, 16);
    c.fillStyle = '#b4bec9'; c.textAlign = 'center';
    c.fillText(`Smallest cluster: ${shown.toLocaleString()} cells`, (SWEEP.left + right) / 2, height - 12);
    for (const [size, color] of [[this.size, '#f3d65c'], ...(this.overSize ? [[this.overSize, '#8d99a6']] : [])]) {
      if (!this.tried.has(size)) continue;
      c.fillStyle = color;
      c.fillRect(this.toX(size) - 1, SWEEP.top - 8, 2, height - SWEEP.top - SWEEP.bottom + 12);
    }
    ROWS.forEach(({ name, key, color, show }, row) => {
      const values = sizes.map(s => this.tried.get(s)[key]), known = values.filter(v => v !== null);
      const low = key === 'silhouette' ? Math.min(0, ...known) : 0, high = key === 'clusters' ? Math.max(1, ...known) : 1;
      const top = SWEEP.top + row * tall + 22, bottom = SWEEP.top + (row + 1) * tall - 8;
      const y = v => bottom - (v - low) / (high - low) * (bottom - top);
      c.strokeStyle = '#59636f'; c.lineWidth = 1;
      c.beginPath(); c.moveTo(SWEEP.left, bottom + 2.5); c.lineTo(right, bottom + 2.5); c.stroke();
      c.strokeStyle = c.fillStyle = color; c.lineWidth = 1.5;
      c.beginPath();
      sizes.forEach((s, i) => { if (values[i] !== null) c.lineTo(this.toX(s), y(values[i])); });
      c.stroke();
      sizes.forEach((s, i) => {
        if (values[i] === null) return;
        c.beginPath(); c.arc(this.toX(s), y(values[i]), s === shown ? 4.5 : 2.5, 0, 7); c.fill();
      });
      const value = this.tried.get(shown)?.[key];
      const text = value === undefined ? name : `${name}: ${show(value)}`;
      c.textAlign = 'left';
      c.lineWidth = 4; c.strokeStyle = '#343a42';
      c.strokeText(text, SWEEP.left, top - 11); c.fillText(text, SWEEP.left, top - 11);
    });
  }

  heatLayout(c) {
    const { summary, info: { channels } } = this;
    const left = Math.min(Math.max(...channels.map(m => c.measureText(m).width)) + 22, 130);
    return {
      left, w: Math.min((this.heatmap.clientWidth - left - HEAT.right) / summary.order.length, 60),
      h: Math.min((this.heatmap.clientHeight - HEAT.top - HEAT.bottom) / channels.length, 26),
    };
  }

  drawHeat() {
    if (!this.heatmap.clientWidth) return;
    const { c, width } = prepare(this.heatmap);
    if (!this.summary?.order.length) return;
    const { order, z, means, silhouette } = this.summary, { channels } = this.info, { left, w, h } = this.heat = this.heatLayout(c);
    const gap = w > 8 ? 1 : 0;
    // with few clusters, none can be far from their mean
    const limit = Math.min(2.5, (order.length - 1) / Math.sqrt(order.length) || 1);
    order.forEach((id, column) => {
      const x = left + column * w;
      c.globalAlpha = this.cluster === null || this.cluster === id ? 1 : 0.35;
      c.fillStyle = css(paletteColor(id));
      c.fillRect(x, HEAT.top - 5, w - gap, 3);
      if (w > c.measureText(id).width + 2) { c.fillStyle = '#eef1f4'; c.textAlign = 'center'; c.fillText(id, x + w / 2, HEAT.top - 14); }
      z[id].forEach((v, row) => { c.fillStyle = heat(v, limit); c.fillRect(x, HEAT.top + row * h, w - gap, h - (h > 8 ? 1 : 0)); });
      c.globalAlpha = 1;
    });
    c.fillStyle = '#b4bec9'; c.textAlign = 'right';
    const every = Math.ceil(13 / h);
    channels.forEach((name, row) => { if (row % every === 0) c.fillText(name, left - 8, HEAT.top + (row + 0.5) * h, left - 10); });

    c.textAlign = 'left'; c.fillStyle = '#eef1f4';
    const over = this.overCell && this.byId.get(this.overCell.id);
    let text = 'Markers of each cluster, compared with the other clusters';
    if (over) {
      const v = z[over.id][this.overCell.row], score = silhouette[over.id];
      text = `Cluster ${over.id}: ${over.size.toLocaleString()} cells (${share(over.size, this.cells.n)})`;
      if (v !== undefined && order.length > 1) text += `. ${channels[this.overCell.row]} ${means[over.id][this.overCell.row].toFixed(2)} on average, ${Math.abs(v).toFixed(1)} SD ${v < 0 ? 'below' : 'above'} other clusters`;
      if (score !== undefined) text += `. Silhouette ${score.toFixed(2)}`;
    } else if (width > 560 && order.length > 1) {
      const x = width - HEAT.right - 150;
      c.fillText('Low', x - 30, 16); c.fillText('High', x + 118, 16);
      for (let i = 0; i < 110; i++) { c.fillStyle = heat(i / 109 * 2 - 1, 1); c.fillRect(x + i, 10, 1.5, 11); }
      c.fillStyle = '#eef1f4';
    }
    c.fillText(text, 16, 16);
  }

  listen() {
    const { sweep, heatmap } = this;
    const sizeAt = e => {
      const sizes = this.sizes();
      return sizes.length < 2 ? null : sizes.reduce((a, b) => (Math.abs(this.toX(b) - e.offsetX) < Math.abs(this.toX(a) - e.offsetX) ? b : a));
    };
    sweep.addEventListener('pointermove', e => {
      const over = sizeAt(e);
      sweep.style.cursor = over ? 'pointer' : 'default';
      if (over !== this.overSize) { this.overSize = over; this.drawSweep(); }
    });
    sweep.addEventListener('pointerleave', () => { this.overSize = null; this.drawSweep(); });
    sweep.addEventListener('click', e => { const size = sizeAt(e); if (size && size !== this.size) this.onSize(size); });

    const cellAt = e => {
      if (!this.summary?.order.length || !this.heat) return null;
      const { left, w, h } = this.heat, id = this.summary.order[Math.floor((e.offsetX - left) / w)];
      const row = Math.floor((e.offsetY - HEAT.top) / h);
      return id === undefined || row < -2 || row >= this.info.channels.length ? null : { id, row };
    };
    heatmap.addEventListener('pointermove', e => {
      const over = cellAt(e);
      heatmap.style.cursor = over ? 'pointer' : 'default';
      if (over?.id !== this.overCell?.id || over?.row !== this.overCell?.row) { this.overCell = over; this.drawHeat(); }
    });
    heatmap.addEventListener('pointerleave', () => { this.overCell = null; this.drawHeat(); });
    heatmap.addEventListener('click', e => { const at = cellAt(e); if (at) this.selectCluster(at.id); });
  }
}
