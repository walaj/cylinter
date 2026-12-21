// The cluster check: a map of cells arranged by marker expression, linked to
// the tissue image, and a chart of the clusters with the two cutoffs.

import { Viewer, VIRIDIS } from './viewer.js';

const STATUS = [
  ['Kept', [150, 172, 196]], ['Removed', [235, 70, 95]],
  ['Restored', [84, 214, 160]], ['Newly removed', [255, 176, 66]],
];
const [KEPT, REMOVED, RESTORED, DROPPED] = [0, 1, 2, 3];
const NONE = [105, 112, 120];  // unclustered, or not removed by any step
const PALETTE = [
  [86, 180, 233], [230, 159, 0], [0, 178, 128], [240, 228, 66], [204, 121, 167], [213, 94, 0],
  [120, 140, 255], [170, 220, 110], [255, 150, 170], [80, 200, 200], [190, 140, 90], [200, 170, 255],
];
const CLEAN_LINE = '#6db3ff', NOISY_LINE = '#ff8a7a';
const MARGIN = { left: 62, right: 30, top: 38, bottom: 30 };
const SIDE = 1000;  // the map's own coordinates

const css = color => `rgb(${color.join()})`;
const percent = v => `${+(100 * v).toFixed(1)}%`;
const paletteColor = i => PALETTE[i % PALETTE.length];

export class Clusters {
  // onCutoffs([clean, noisy]): a line moved. onStart: it is about to.
  constructor({ map, overlay, chart, tissue, onStart, onCutoffs, onSelect }) {
    Object.assign(this, { overlay, chart, tissue, onCutoffs, onSelect });
    this.map = new Viewer(map, { onView: () => this.drawLasso(), onTileError: () => {} });
    this.map.tool = this.lassoTool();
    this.cells = null;     // of the first chunk
    this.clusters = null;  // [{ id, size, clean, kept, names }], most kept first
    this.colorBy = 'After';
    this.marker = '';
    this.shown = { kept: true, removed: true };
    this.clear();
    new ResizeObserver(() => this.drawChart()).observe(chart);
    this.listen(onStart);
  }

  clear() {
    this.selected = null;   // 1 for each selected cell
    this.cluster = null;    // id, if the selection is one cluster
    this.path = null;
  }

  load(info, buffer, fields) {
    const n = info.cells, map = new Float32Array(buffer, 0, n * 2);
    const range = k => {
      let low = Infinity, high = -Infinity;
      for (let i = k; i < n * 2; i += 2) { low = Math.min(low, map[i]); high = Math.max(high, map[i]); }
      return [low, high];
    };
    const [x0, x1] = range(0), [y0, y1] = range(1), scale = SIDE / (Math.max(x1 - x0, y1 - y0) || 1);
    const xy = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) {
      xy[2 * i] = (map[2 * i] - x0) * scale;
      xy[2 * i + 1] = (y1 - map[2 * i + 1]) * scale;  // up is up, as in plots
    }
    this.info = info;
    this.colors = this.cutoffs = this.here = null;
    this.cells = {
      n, xy, tissue: new Float32Array(buffer, n * 8, n * 2),
      sample: new Uint16Array(buffer, n * 16, n), filter: new Uint8Array(buffer, n * 18, n),
      result: new Uint8Array(n), labels: null, markers: null,
    };
    this.clusters = null;
    this.clear();
    Object.assign(this.map.style, {
      kept: true, removed: true, pointOpacity: 0.85, pointSize: Math.min(Math.max(260 / Math.sqrt(n), 1.6), 5),
    });
    this.map.setImage('', { size: [(y1 - y0) * scale + 1, (x1 - x0) * scale + 1] });
    this.map.setPoints(xy, new Uint8Array(n), n, [0, 1]);
    this.fields = fields;
  }

  setMarkers(buffer) {
    this.cells.markers = new Uint8Array(buffer);
    if (this.colorBy === 'Marker') this.paint();
    if (this.selected) this.onSelect();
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
    const { labels, filter, sample, result, markers } = this.cells;
    switch (this.colorBy) {
      case 'Before': return i => STATUS[filter[i] ? REMOVED : KEPT][1];
      case 'Cluster': return i => (labels[i] < 0 ? NONE : paletteColor(labels[i]));
      case 'Step': return i => (filter[i] ? paletteColor(filter[i] - 1) : NONE);
      case 'Sample': return i => paletteColor(sample[i]);
      case 'Marker': {
        const at = this.info.channels.indexOf(this.marker);
        if (at < 0 || !markers) return () => NONE;
        const ramp = Array.from({ length: 256 }, (_, v) => {
          const t = v / 255 * 9, i = Math.min(Math.floor(t), 8);
          return VIRIDIS[i].map((a, k) => a + (VIRIDIS[i + 1][k] - a) * (t - i));
        });
        return i => ramp[markers[at * this.cells.n + i]];
      }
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

  paint() {
    if (!this.cells?.labels) return;
    const { n } = this.cells, color = this.colorOf(), colors = this.colors = new Uint8Array(n * 4);
    for (let i = 0; i < n; i++) colors.set(color(i), i * 4);
    this.map.setColors(colors);
    this.map.setPicked(this.selected);
    this.paintTissue();
  }

  showSample(name) {
    this.at = this.info.samples.indexOf(name);
    const { sample, tissue, n } = this.cells;
    this.here = [];
    for (let i = 0; i < n; i++) if (sample[i] === this.at) this.here.push(i);
    const xy = new Float32Array(this.here.length * 2);
    this.here.forEach((i, k) => { xy[2 * k] = tissue[2 * i]; xy[2 * k + 1] = tissue[2 * i + 1]; });
    this.tissue.setPoints(xy, new Uint8Array(this.here.length), this.here.length, [0, 1]);
    this.paintTissue();
  }

  // in the image, only selected cells are shown (all, if none are selected)
  paintTissue() {
    if (!this.here || !this.colors) return;
    const { result } = this.cells, colors = new Uint8Array(this.here.length * 4), show = new Uint8Array(this.here.length);
    this.here.forEach((i, k) => {
      colors.set(this.colors.subarray(i * 4, i * 4 + 3), k * 4);
      const kept = result[i] === KEPT || result[i] === RESTORED;
      show[k] = (!this.selected || this.selected[i]) && (kept ? this.shown.kept : this.shown.removed);
    });
    this.tissue.setColors(colors);
    this.tissue.setPicked(show, true);
  }

  // ------------------------------------------------------------- selection

  select(flags, cluster = null) {
    this.selected = flags;
    this.cluster = cluster;
    this.map.setPicked(flags);
    this.paintTissue();
    this.drawChart();
    this.onSelect();
  }

  selectCluster(id) {
    if (id === null || id === this.cluster) { this.path = null; this.select(null); this.drawLasso(); return; }
    this.path = null;
    this.drawLasso();
    this.select(Uint8Array.from(this.cells.labels, l => (l === id ? 1 : 0)), id);
  }

  // number of cells, how many were kept, and the markers that stand out
  describeSelection() {
    const { selected, cells: { filter, markers, n } } = this;
    if (!selected) return null;
    let size = 0, clean = 0;
    for (let i = 0; i < n; i++) if (selected[i]) { size++; if (!filter[i]) clean++; }
    let names = this.cluster !== null ? this.byId.get(this.cluster).names : [];
    if (this.cluster === null && markers && size) {
      names = this.info.channels.map((name, m) => {
        let all = 0, squares = 0, inside = 0;
        for (let i = 0, k = m * n; i < n; i++, k++) {
          all += markers[k]; squares += markers[k] ** 2;
          if (selected[i]) inside += markers[k];
        }
        const mean = all / n, sd = Math.sqrt(Math.max(squares / n - mean ** 2, 0));
        return [name, sd ? (inside / size - mean) / sd : 0];
      }).filter(([, z]) => z > 0).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([name]) => name);
    }
    const inSample = this.here ? this.here.reduce((sum, i) => sum + selected[i], 0) : 0;
    return { cluster: this.cluster, size, clean, names, inSample };
  }

  lassoTool() {
    const toMap = at => this.map.toImage(at);
    return {
      down: at => {
        if (!this.cells?.labels) return false;
        this.path = [toMap(at)];
        return true;
      },
      drag: at => { this.path?.push(toMap(at)); this.drawLasso(); },
      up: at => {
        const path = this.path || [], screen = path.map(p => this.map.toScreen(p));
        const span = k => Math.max(...screen.map(p => p[k])) - Math.min(...screen.map(p => p[k]));
        if (path.length < 3 || (span(0) < 5 && span(1) < 5)) this.pick(at);
        else this.selectInside(path);
      },
      cancel: () => { this.path = null; this.drawLasso(); },
      hover: () => {}, click: () => {}, doubleClick: () => {},
    };
  }

  pick(at) {  // the cluster of the cell that was clicked
    const [y, x] = this.map.toImage(at), { xy, n, labels } = this.cells;
    let best = -1, least = (10 / this.map.view.zoom) ** 2;
    for (let i = 0; i < n; i++) {
      const d = (xy[2 * i] - x) ** 2 + (xy[2 * i + 1] - y) ** 2;
      if (d < least) { least = d; best = i; }
    }
    this.selectCluster(best < 0 ? null : labels[best]);
  }

  selectInside(path) {
    const { xy, n } = this.cells, flags = new Uint8Array(n);
    const rows = path.map(p => p[0]), cols = path.map(p => p[1]);
    const [top, bottom, left, right] = [Math.min(...rows), Math.max(...rows), Math.min(...cols), Math.max(...cols)];
    let any = false;
    for (let i = 0; i < n; i++) {
      const x = xy[2 * i], y = xy[2 * i + 1];
      if (x < left || x > right || y < top || y > bottom) continue;
      for (let a = 0, b = path.length - 1; a < path.length; b = a++) {
        const [ya, xa] = path[a], [yb, xb] = path[b];
        if ((ya > y) !== (yb > y) && x < (xb - xa) * (y - ya) / (yb - ya) + xa) flags[i] ^= 1;
      }
      any ||= !!flags[i];
    }
    if (!any) this.path = null;
    this.select(any ? flags : null);
    this.drawLasso();
  }

  drawLasso() {
    const { overlay, path } = this, ratio = devicePixelRatio || 1;
    const [width, height] = [overlay.clientWidth, overlay.clientHeight];
    overlay.width = width * ratio; overlay.height = height * ratio;
    if (!path || path.length < 2) return;
    const c = overlay.getContext('2d');
    c.scale(ratio, ratio);
    c.beginPath();
    for (const p of path) c.lineTo(...this.map.toScreen(p));
    c.closePath();
    c.fillStyle = 'rgba(255, 255, 255, 0.07)'; c.fill();
    c.strokeStyle = '#fff'; c.setLineDash([5, 4]); c.stroke();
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
