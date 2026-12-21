// A map of cells arranged by marker expression, linked to the tissue image:
// colors, lasso, and clusters that can be picked. The cluster check and the
// clustering step build on it.

import { VIRIDIS } from './viewer.js';

export const NONE = [105, 112, 120];  // no cluster, type or step
const PALETTE = [
  [86, 180, 233], [230, 159, 0], [0, 178, 128], [240, 228, 66], [204, 121, 167], [213, 94, 0],
  [120, 140, 255], [170, 220, 110], [255, 150, 170], [80, 200, 200], [190, 140, 90], [200, 170, 255],
];
export const paletteColor = i => PALETTE[i % PALETTE.length];
export const css = color => `rgb(${color.join()})`;
export const percent = v => `${+(100 * v).toFixed(1)}%`;
const SIDE = 1000;  // the map's own coordinates
const RAMP = Array.from({ length: 256 }, (_, v) => {
  const t = v / 255 * 9, i = Math.min(Math.floor(t), 8);
  return VIRIDIS[i].map((a, k) => a + (VIRIDIS[i + 1][k] - a) * (t - i));
});

export class CellMap {
  // map, tissue: viewers. Subclasses have colorOf(), legend(), isShown(i),
  // drawChart() and the fields `modes` and `colorBy`.
  constructor({ map, overlay, tissue, onSelect }) {
    Object.assign(this, { map, overlay, tissue, onSelect });
    this.tool = this.lassoTool();
    this.cells = null;     // { n, xy, tissue, sample, labels, markers, ... }
    this.clusters = null;  // [{ id, size, names, ... }]
    this.marker = '';
    this.shown = { kept: true, removed: true };
    this.clear();
  }

  clear() {
    this.selected = null;   // 1 for each selected cell
    this.cluster = null;    // id, if the selection is one cluster
    this.path = null;
  }

  // Put new cells on the map. `cells.xy` has their places in any units.
  // `extent`: [low, high] of both axes, if not that of the cells.
  place(info, cells, extent) {
    const { n, xy } = cells;
    const range = k => {
      if (extent) return extent;
      let low = Infinity, high = -Infinity;
      for (let i = k; i < n * 2; i += 2) { low = Math.min(low, xy[i]); high = Math.max(high, xy[i]); }
      return [low, high];
    };
    const [x0, x1] = range(0), [y0, y1] = range(1), scale = SIDE / (Math.max(x1 - x0, y1 - y0) || 1);
    this.scaled = xy => {
      const out = new Float32Array(n * 2);
      for (let i = 0; i < n; i++) {
        out[2 * i] = (xy[2 * i] - x0) * scale;
        out[2 * i + 1] = (y1 - xy[2 * i + 1]) * scale;  // up is up, as in plots
      }
      return out;
    };
    this.info = info;
    this.colors = this.here = this.clusters = null;
    this.cells = { ...cells, xy: this.scaled(xy), labels: null, markers: null };
    this.clear();
    this.map.tool = this.tool;
    this.map.onView = () => this.drawOverlay();
    Object.assign(this.map.style, {
      kept: true, removed: true, pointOpacity: 0.85, pointSize: Math.min(Math.max(260 / Math.sqrt(n), 1.6), 5),
    });
    this.map.setImage('', { size: [(y1 - y0) * scale + 1, (x1 - x0) * scale + 1] });
    this.map.setPoints(this.cells.xy, new Uint8Array(n), n, [0, 1]);
  }

  setMarkers(buffer) {
    this.cells.markers = new Uint8Array(buffer);
    if (this.colorBy === 'Marker') this.paint();
    if (this.selected) this.onSelect();
  }

  markerColor() {
    const at = this.info.channels.indexOf(this.marker), { markers, n } = this.cells;
    return at < 0 || !markers ? () => NONE : i => RAMP[markers[at * n + i]];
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
    const colors = new Uint8Array(this.here.length * 4), show = new Uint8Array(this.here.length);
    this.here.forEach((i, k) => {
      colors.set(this.colors.subarray(i * 4, i * 4 + 3), k * 4);
      show[k] = (!this.selected || this.selected[i]) && this.isShown(i);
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
    if (id === null || id === this.cluster) { this.path = null; this.select(null); this.drawOverlay(); return; }
    this.path = null;
    this.drawOverlay();
    this.select(Uint8Array.from(this.cells.labels, l => (l === id ? 1 : 0)), id);
  }

  // number of cells, and the markers that stand out in them
  describeSelection() {
    const { selected, cells: { markers, n } } = this;
    if (!selected) return null;
    let size = 0;
    for (let i = 0; i < n; i++) size += selected[i];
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
    return { cluster: this.cluster, size, names, inSample, details: this.detailsOf(selected, size) };
  }

  lassoTool() {
    const toMap = at => this.map.toImage(at);
    return {
      down: at => {
        if (!this.cells?.labels) return false;
        this.path = [toMap(at)];
        return true;
      },
      drag: at => { this.path?.push(toMap(at)); this.drawOverlay(); },
      up: at => {
        const path = this.path || [], screen = path.map(p => this.map.toScreen(p));
        const span = k => Math.max(...screen.map(p => p[k])) - Math.min(...screen.map(p => p[k]));
        if (path.length < 3 || (span(0) < 5 && span(1) < 5)) this.pick(at);
        else this.selectInside(path);
      },
      cancel: () => { this.path = null; this.drawOverlay(); },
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
    this.drawOverlay();
  }

  drawOverlay() {
    const { overlay, path } = this, ratio = devicePixelRatio || 1;
    const [width, height] = [overlay.clientWidth, overlay.clientHeight];
    overlay.width = width * ratio; overlay.height = height * ratio;
    const c = overlay.getContext('2d');
    c.scale(ratio, ratio);
    this.drawNames?.(c);
    if (!path || path.length < 2) return;
    c.beginPath();
    for (const p of path) c.lineTo(...this.map.toScreen(p));
    c.closePath();
    c.fillStyle = 'rgba(255, 255, 255, 0.07)'; c.fill();
    c.strokeStyle = '#fff'; c.setLineDash([5, 4]); c.stroke();
  }
}
