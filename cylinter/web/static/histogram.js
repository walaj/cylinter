// Histogram with two draggable cutoffs. Bars use the same colors as the cells.

import { REMOVED, VIRIDIS } from './viewer.js';

const MARGIN = { left: 62, right: 20, top: 26, bottom: 40 };
export const LOW = [85, 165, 255];  // cells below a percentile cutoff
const COLORS = { lower: '#6db3ff', upper: '#ff8a7a', text: '#b4bec9', line: '#59636f' };

function viridis(t) {
  t = Math.min(Math.max(t, 0), 1) * 9;
  const i = Math.min(Math.floor(t), 8), f = t - i;
  return `rgb(${VIRIDIS[i].map((v, k) => Math.round(v + (VIRIDIS[i + 1][k] - v) * f)).join()})`;
}

function ticks(from, to, about) {
  const raw = (to - from) / about, power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].find(m => m * power >= raw) * power;
  const out = [];
  for (let i = Math.ceil(from / step); i * step <= to; i++) out.push(+(i * step).toPrecision(10));
  return out;
}

export class Histogram {
  constructor(canvas, { onStart, onChange }) {
    this.canvas = canvas;
    this.data = this.gmm = this.cutoffs = null;
    this.values = null;  // ascending, so bars can be recounted at any zoom
    this.areas = null;  // of the same cells; draws a scatter plot, not bars
    this.dots = null;  // the scatter plot, kept while only cutoffs change
    this.view = null;  // visible range, or null for everything
    this.label = '';
    this.single = false;  // only the lower cutoff can be moved
    this.levels = null;  // for pixels: the image's color; cutoffs are black and white level
    new ResizeObserver(() => this.draw()).observe(canvas);

    let active = null, pan = null;
    const nearest = e => {
      if (!this.cutoffs) return null;
      const d = this.cutoffs.map(v => Math.abs(this.toPixel(v) - e.offsetX));
      if (this.single) return d[0] > 14 ? null : 0;
      if (Math.min(...d) > 14) return null;
      // when both overlap, take the one that can move toward the pointer
      if (d[0] === d[1]) return e.offsetX > this.toPixel(this.cutoffs[0]) ? 1 : 0;
      return d[0] < d[1] ? 0 : 1;
    };
    canvas.addEventListener('pointerdown', e => {
      active = nearest(e);
      if (!this.data) return;
      canvas.setPointerCapture(e.pointerId);
      if (active !== null) onStart();
      else if (this.view) pan = { at: e.offsetX, view: this.view };
    });
    canvas.addEventListener('pointermove', e => {
      canvas.style.cursor = active !== null || nearest(e) !== null ? 'ew-resize' : 'default';
      if (pan) {
        const [from, to] = pan.view, shift = (pan.at - e.offsetX) / this.plotWidth * (to - from);
        this.setView([from + shift, to + shift]);
      }
      if (active === null) return;
      const next = [...this.cutoffs], [from, to] = this.domain;
      const value = Math.min(Math.max(this.toValue(e.offsetX), from), to);
      next[active] = active ? Math.max(value, next[0]) : Math.min(value, next[1]);
      onChange(next);
    });
    for (const type of ['pointerup', 'pointercancel']) canvas.addEventListener(type, () => { active = pan = null; });
    canvas.addEventListener('wheel', e => {
      if (!this.data) return;
      e.preventDefault();
      const [from, to] = this.domain, at = this.toValue(e.offsetX);
      const factor = Math.exp((e.deltaY + e.deltaX) * (e.deltaMode ? 16 : 1) * 0.002);
      this.setView([at - (at - from) * factor, at + (to - at) * factor]);
    }, { passive: false });
  }

  setView([from, to]) {
    const [low, high] = this.full, width = to - from;
    if (width >= high - low) this.view = null;
    else if (width > (high - low) * 1e-5) {
      from = Math.min(Math.max(from, low), high - width);
      this.view = [from, from + width];
    }
    this.draw();
  }

  // A few extreme cells can squeeze all others into one bar: start with a
  // view of the bulk of the cells, unless that is nearly everything anyway.
  focus(always = false) {
    const { values, valid } = this, [low, high] = this.full;
    const at = q => values[Math.min(Math.floor(q * valid), valid - 1)];
    const spread = at(0.75) - at(0.25);
    const margin = spread * (always ? 2 : 6);
    let from = at(0.25) - margin, to = at(0.75) + margin;
    if (this.cutoffs && this.cutoffs[0] !== this.cutoffs[1]) {
      from = Math.min(from, this.cutoffs[0] - spread);
      to = Math.max(to, this.cutoffs[1] + spread);
    }
    [from, to] = [Math.max(from, low), Math.min(to, high)];
    this.view = spread > 0 && (always || to - from < 0.6 * (high - low)) ? [from, to] : null;
    this.draw();
  }

  get domain() { return this.view || this.full; }

  below(limit) {
    let from = 0, to = this.valid;
    while (from < to) {
      const middle = (from + to) >> 1;
      if (this.values[middle] < limit) from = middle + 1; else to = middle;
    }
    return from;
  }

  bars() {
    if (!this.view && this.data.counts.length) return this.data;
    const [from, to] = this.domain, n = this.data.counts.length || 160;
    const edges = Array.from({ length: n + 1 }, (_, i) => from + (to - from) * i / n);
    const ranks = edges.map(v => this.below(v));
    return { edges, counts: ranks.slice(1).map((v, i) => v - ranks[i]) };
  }

  // a little wider than the data, so a cutoff can be dragged clear of all cells
  get full() {
    const { edges } = this.data, from = edges[0], to = edges[edges.length - 1];
    const pad = (to - from) * 0.02 || 0.5;
    return [from - pad, to + pad];
  }

  get plotWidth() { return Math.max(this.canvas.clientWidth - MARGIN.left - MARGIN.right, 1); }

  toPixel(value) {
    const [from, to] = this.domain;
    return MARGIN.left + (value - from) / (to - from) * this.plotWidth;
  }

  toValue(pixel) {
    const [from, to] = this.domain;
    return from + (pixel - MARGIN.left) / this.plotWidth * (to - from);
  }

  // Every cell marks a 2 x 2 px dot, so single outliers stay visible, and
  // shading shows the density. Returns images of all cells in three colors.
  scatter(width, height) {
    const [from, to] = this.domain, { values, valid, areas } = this;
    const key = [width, height, from, to].join();
    if (this.dots?.key === key && this.dots.areas === areas) return this.dots;
    if (this.tallest?.areas !== areas) {
      const sorted = Float32Array.from(areas).sort();
      this.tallest = { areas, value: (sorted[Math.floor(sorted.length * 0.995)] || 1) * 1.2 };
    }
    const top = this.tallest.value, grid = new Uint32Array(width * height);
    let most = 1;
    for (let i = this.below(from); i < valid && values[i] <= to; i++) {
      const x = Math.min((values[i] - from) / (to - from) * width | 0, width - 2);
      const y = Math.max(height - 2 - (areas[i] / top * (height - 2) | 0), 0);
      for (const at of [y * width + x, y * width + x + 1, (y + 1) * width + x, (y + 1) * width + x + 1]) {
        if (++grid[at] > most) most = grid[at];
      }
    }
    const [low, high] = this.range;
    const ramp = Array.from({ length: width }, (_, x) =>
      viridis((from + (x + 0.5) / width * (to - from) - low) / (high - low)).match(/\d+/g).map(Number));
    const paint = colorAt => {
      const image = new ImageData(width, height);
      grid.forEach((n, i) => {
        if (n) image.data.set([...colorAt(i % width), 90 + 165 * Math.log(n) / Math.log(most + 1)], i * 4);
      });
      const canvas = Object.assign(document.createElement('canvas'), { width, height });
      canvas.getContext('2d').putImageData(image, 0, 0);
      return canvas;
    };
    this.dots = { key, areas, top, kept: paint(x => ramp[x]), low: paint(() => LOW), high: paint(() => REMOVED) };
    return this.dots;
  }

  draw() {
    const { canvas } = this, ratio = devicePixelRatio || 1;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    if (!this.data || !width) return;
    const c = canvas.getContext('2d');
    c.scale(ratio, ratio);
    c.font = '12px "Avenir Next", Avenir, "Segoe UI", sans-serif';
    const { counts, edges } = this.areas ? { counts: [], edges: [] } : this.bars(), base = height - MARGIN.bottom, tall = base - MARGIN.top;
    const right = MARGIN.left + this.plotWidth;
    const dots = this.areas && this.scatter(Math.floor(this.plotWidth), Math.floor(tall));
    const top = dots ? dots.top : counts.reduce((a, b) => Math.max(a, b), 1);
    // most pixels are background, so their counts need a logarithmic axis
    const share = n => (this.levels ? Math.log1p(n) / Math.log1p(top) : n / top);

    c.fillStyle = COLORS.text;
    c.strokeStyle = COLORS.line;
    c.textAlign = 'right';
    c.textBaseline = 'middle';
    for (const t of this.levels ? [10, 1, 0.1, 0.01].map(p => p / 100 * this.valid).filter(n => n <= top && n >= 1) : ticks(0, top, 4)) {
      const y = base - share(t) * tall;
      c.fillText(this.levels ? `${+(100 * t / this.valid).toPrecision(1)}%` : t.toLocaleString(), MARGIN.left - 8, y);
      c.beginPath(); c.moveTo(MARGIN.left, y); c.lineTo(right, y); c.stroke();
    }
    c.textAlign = 'center';
    for (const t of ticks(...this.domain, width / 90)) c.fillText(t, this.toPixel(t), base + 12);
    c.fillText(this.label, MARGIN.left + this.plotWidth / 2, base + 29);

    const bars = color => counts.forEach((n, i) => {
      if (!n) return;
      const x = this.toPixel(edges[i]), h = share(n) * tall;
      c.fillStyle = color((edges[i] + edges[i + 1]) / 2);
      c.fillRect(x, base - h, this.toPixel(edges[i + 1]) - x + 0.4, h);
    });
    const [low, high] = this.range;
    const all = !this.cutoffs || this.levels || (!dots && this.cutoffs[0] === this.cutoffs[1]);
    if (dots) {
      const [a, b] = this.cutoffs ? this.cutoffs.map(v => this.toPixel(v)) : [0, width];
      const part = (image, from, to) => {
        [from, to] = [Math.max(from, MARGIN.left - 1), Math.min(to, right + 1)];
        if (to <= from) return;
        c.save();
        c.beginPath(); c.rect(from, 0, to - from, height); c.clip();
        c.drawImage(image, MARGIN.left, MARGIN.top);
        c.restore();
      };
      part(dots.low, 0, a);
      part(dots.kept, a, b);
      part(dots.high, b, width);
    }
    if (!all && !dots) {
      c.globalAlpha = 0.55;
      bars(() => `rgb(${REMOVED})`);
      c.globalAlpha = 1;
    }
    c.save();
    if (!all && !dots) {
      const [a, b] = this.cutoffs.map(v => this.toPixel(v));
      c.beginPath(); c.rect(a, 0, b - a, height); c.clip();
      c.clearRect(a, 0, b - a, base);
    }
    if (this.levels && this.cutoffs) {
      const [black, white] = this.cutoffs;
      bars(v => {
        const t = Math.min(Math.max((v - black) / (white - black), 0), 1);
        return `rgb(${this.levels.map(k => 14 + (k * 255 - 14) * t)})`;
      });
    } else bars(v => viridis((v - low) / (high - low)));
    c.restore();

    if (this.gmm) {
      const peak = Math.max(...this.gmm.curves.map(curve => curve.peak));
      c.strokeStyle = '#fff';
      c.lineWidth = 1.5;
      c.setLineDash([5, 4]);
      for (const { mean, sd, peak: own } of this.gmm.curves) {
        c.beginPath();
        for (let x = MARGIN.left; x <= right; x += 2) {
          c.lineTo(x, base - own / peak * Math.exp(-(((this.toValue(x) - mean) / sd) ** 2) / 2) * tall);
        }
        c.stroke();
      }
      c.setLineDash([]);
    }
    if (this.view) {
      const left = this.below(this.view[0]), more = this.valid - this.below(this.view[1]);
      const cellsText = n => (this.levels ? `${(100 * n / this.valid).toPrecision(2)}% of pixels`
        : `${n.toLocaleString()} cell${n > 1 ? 's' : ''}`);
      c.fillStyle = COLORS.text;
      c.textAlign = 'left';
      if (left) c.fillText(`◂ ${cellsText(left)} further left`, MARGIN.left + 4, base + 29);
      c.textAlign = 'right';
      if (more) c.fillText(`${cellsText(more)} further right ▸`, right, base + 29);
    }
    this.onView?.();
    if (this.cutoffs) {
      this.cutoffs.forEach((v, i) => {
        if (i && this.single) return;
        // typed cutoffs may lie outside the plot
        const x = Math.min(Math.max(this.toPixel(v), MARGIN.left), right);
        c.fillStyle = c.strokeStyle = this.levels ? (i ? '#fff' : '#000') : i ? COLORS.upper : COLORS.lower;
        c.lineWidth = 2;
        c.beginPath(); c.moveTo(x, 12); c.lineTo(x, base); c.stroke();
        if (this.levels) c.strokeStyle = '#fff';
        c.beginPath(); c.arc(x, 12, 7, 0, 7); c.fill();
        if (this.levels) c.stroke();
      });
    }
  }
}
