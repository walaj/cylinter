// Histogram with two draggable cutoffs. Bars use the same colors as the cells.

import { REMOVED, VIRIDIS } from './viewer.js';

const MARGIN = { left: 62, right: 20, top: 26, bottom: 40 };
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
    this.label = '';
    new ResizeObserver(() => this.draw()).observe(canvas);

    let active = null;
    const nearest = e => {
      if (!this.cutoffs) return null;
      const d = this.cutoffs.map(v => Math.abs(this.toPixel(v) - e.offsetX));
      if (Math.min(...d) > 14) return null;
      // when both overlap, take the one that can move toward the pointer
      if (d[0] === d[1]) return e.offsetX > this.toPixel(this.cutoffs[0]) ? 1 : 0;
      return d[0] < d[1] ? 0 : 1;
    };
    canvas.addEventListener('pointerdown', e => {
      active = nearest(e);
      if (active === null) return;
      canvas.setPointerCapture(e.pointerId);
      onStart();
    });
    canvas.addEventListener('pointermove', e => {
      canvas.style.cursor = active !== null || nearest(e) !== null ? 'ew-resize' : 'default';
      if (active === null) return;
      const next = [...this.cutoffs], [from, to] = this.domain;
      const value = Math.min(Math.max(this.toValue(e.offsetX), from), to);
      next[active] = active ? Math.max(value, next[0]) : Math.min(value, next[1]);
      onChange(next);
    });
    for (const type of ['pointerup', 'pointercancel']) canvas.addEventListener(type, () => { active = null; });
  }

  // a little wider than the data, so a cutoff can be dragged clear of all cells
  get domain() {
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

  draw() {
    const { canvas } = this, ratio = devicePixelRatio || 1;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    if (!this.data || !width) return;
    const c = canvas.getContext('2d');
    c.scale(ratio, ratio);
    c.font = '12px "Avenir Next", Avenir, "Segoe UI", sans-serif';
    const { counts, edges } = this.data, base = height - MARGIN.bottom, tall = base - MARGIN.top;
    const top = counts.reduce((a, b) => Math.max(a, b), 1);
    const right = MARGIN.left + this.plotWidth;

    c.fillStyle = COLORS.text;
    c.strokeStyle = COLORS.line;
    c.textAlign = 'right';
    c.textBaseline = 'middle';
    for (const t of ticks(0, top, 4)) {
      const y = base - t / top * tall;
      c.fillText(t.toLocaleString(), MARGIN.left - 8, y);
      c.beginPath(); c.moveTo(MARGIN.left, y); c.lineTo(right, y); c.stroke();
    }
    c.textAlign = 'center';
    for (const t of ticks(...this.domain, width / 90)) c.fillText(t, this.toPixel(t), base + 12);
    c.fillText(this.label, MARGIN.left + this.plotWidth / 2, base + 29);

    const bars = color => counts.forEach((n, i) => {
      if (!n) return;
      const x = this.toPixel(edges[i]), h = n / top * tall;
      c.fillStyle = color((edges[i] + edges[i + 1]) / 2);
      c.fillRect(x, base - h, this.toPixel(edges[i + 1]) - x + 0.4, h);
    });
    const [low, high] = this.range;
    const all = !this.cutoffs || this.cutoffs[0] === this.cutoffs[1];
    if (!all) {
      c.globalAlpha = 0.55;
      bars(() => `rgb(${REMOVED})`);
      c.globalAlpha = 1;
    }
    c.save();
    if (!all) {
      const [a, b] = this.cutoffs.map(v => this.toPixel(v));
      c.beginPath(); c.rect(a, 0, b - a, height); c.clip();
      c.clearRect(a, 0, b - a, base);
    }
    bars(v => viridis((v - low) / (high - low)));
    c.restore();

    if (this.gmm) {
      const peak = Math.max(...this.gmm.curves.flatMap(curve => curve.y));
      c.strokeStyle = '#fff';
      c.lineWidth = 1.5;
      c.setLineDash([5, 4]);
      for (const { x, y } of this.gmm.curves) {
        c.beginPath();
        x.forEach((v, i) => c.lineTo(this.toPixel(v), base - y[i] / peak * tall));
        c.stroke();
      }
      c.setLineDash([]);
    }
    if (this.cutoffs) {
      this.cutoffs.forEach((v, i) => {
        // typed cutoffs may lie outside the plot
        const x = Math.min(Math.max(this.toPixel(v), MARGIN.left), right);
        c.fillStyle = c.strokeStyle = i ? COLORS.upper : COLORS.lower;
        c.lineWidth = 2;
        c.beginPath(); c.moveTo(x, 12); c.lineTo(x, base); c.stroke();
        c.beginPath(); c.arc(x, 12, 7, 0, 7); c.fill();
      });
    }
  }
}
