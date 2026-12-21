// Heat map of markers (rows) and groups of cells (columns): how far the mean of
// each group is from the mean of all groups.

import { css } from './cellmap.js';

const HEAT = { right: 16, top: 56, bottom: 10 };
const LOW = [74, 134, 214], MIDDLE = [44, 50, 58], HIGH = [255, 196, 70];
const heat = (z, limit) => {  // limit: standard deviations with full color
  const t = Math.min(Math.abs(z) / limit, 1), end = z < 0 ? LOW : HIGH;
  return css(MIDDLE.map((v, k) => Math.round(v + (end[k] - v) * t)));
};

// a canvas with the size of its element, ready to draw on
export function prepare(canvas) {
  const ratio = devicePixelRatio || 1, { clientWidth: width, clientHeight: height } = canvas;
  canvas.width = width * ratio; canvas.height = height * ratio;
  const c = canvas.getContext('2d');
  c.scale(ratio, ratio);
  c.font = `12px ${getComputedStyle(document.documentElement).fontFamily}`;
  c.textBaseline = 'middle';
  return { c, width, height };
}

export class HeatMap {
  // title; onPick(id): a column was clicked; describe(id): text about a group
  constructor(canvas, { title, onPick, describe }) {
    Object.assign(this, { canvas, title, onPick, describe, data: null, over: null });
    canvas.addEventListener('pointermove', e => {
      if (!this.data) return;
      const over = this.at(e);
      canvas.style.cursor = over ? 'pointer' : 'default';
      if (over?.id !== this.over?.id || over?.row !== this.over?.row) { this.over = over; this.draw(); }
    });
    canvas.addEventListener('pointerleave', () => { if (this.data) { this.over = null; this.draw(); } });
    canvas.addEventListener('click', e => { const at = this.data && this.at(e); if (at) this.onPick(at.id); });
  }

  // data: { order, z, means, channels, color(id), picked: id or null }
  show(data) { this.data = data; this.over = null; this.draw(); }

  at(e) {
    if (!this.data.order.length || !this.layout) return null;
    const { left, top, w, h } = this.layout, id = this.data.order[Math.floor((e.offsetX - left) / w)];
    const row = Math.floor((e.offsetY - top) / h);
    return id === undefined || row < -2 || row >= this.data.channels.length ? null : { id, row };
  }

  draw() {
    const { canvas, data } = this;
    if (!data || !canvas.clientWidth) return;
    const { c, width, height } = prepare(canvas), { order, z, means, channels, picked } = data;
    if (!order.length) return;
    const left = Math.min(Math.max(...channels.map(m => c.measureText(m).width), 0) + 22, 130);
    const w = Math.min((width - left - HEAT.right) / order.length, 60);
    // names that do not fit above their column are written at an angle
    const longest = Math.max(...order.map(id => c.measureText(id).width));
    const slanted = longest > w - 2 && order.some(id => Number.isNaN(+id));
    const top = HEAT.top + (slanted ? Math.min(longest, 90) * 0.5 : 0);
    const h = Math.min((height - top - HEAT.bottom) / channels.length, 26);
    this.layout = { left, top, w, h };
    const gap = w > 8 ? 1 : 0;
    // with few groups, none can be far from their mean
    const limit = Math.min(2.5, (order.length - 1) / Math.sqrt(order.length) || 1);
    order.forEach((id, column) => {
      const x = left + column * w;
      c.globalAlpha = picked === null || picked === id ? 1 : 0.35;
      c.fillStyle = css(data.color(id));
      c.fillRect(x, top - 5, w - gap, 3);
      z[id].forEach((v, row) => { c.fillStyle = heat(v, limit); c.fillRect(x, top + row * h, w - gap, h - (h > 8 ? 1 : 0)); });
      c.fillStyle = '#eef1f4';
      if (slanted && w > 11) {
        c.save(); c.translate(x + w / 2, top - 11); c.rotate(-Math.PI / 6);
        c.textAlign = 'left'; c.fillText(id.length > 15 ? `${id.slice(0, 14)}…` : id, 0, 0);
        c.restore();
      } else if (w > c.measureText(id).width + 2) { c.textAlign = 'center'; c.fillText(id, x + w / 2, top - 14); }
      c.globalAlpha = 1;
    });
    c.fillStyle = '#b4bec9'; c.textAlign = 'right';
    const every = Math.ceil(13 / h);
    channels.forEach((name, row) => { if (row % every === 0) c.fillText(name, left - 8, top + (row + 0.5) * h, left - 10); });

    c.textAlign = 'left'; c.fillStyle = '#eef1f4';
    let text = this.title;
    if (this.over) {
      const { id, row } = this.over, v = z[id][row];
      text = this.describe(id);
      if (v !== undefined && order.length > 1) text += `. ${channels[row]} ${means[id][row].toFixed(2)} on average, ${Math.abs(v).toFixed(1)} SD ${v < 0 ? 'below' : 'above'} the mean of all`;
    } else if (width > 560 && order.length > 1) {
      const x = width - HEAT.right - 150;
      c.fillText('Low', x - 30, 16); c.fillText('High', x + 118, 16);
      for (let i = 0; i < 110; i++) { c.fillStyle = heat(i / 109 * 2 - 1, 1); c.fillRect(x + i, 10, 1.5, 11); }
      c.fillStyle = '#eef1f4';
    }
    c.fillText(text, 16, 16);
  }
}
