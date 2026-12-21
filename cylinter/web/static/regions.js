// Drawing and editing regions on top of the image. Vertices are [row, column]
// in image pixels, stored the way napari stores them: rectangles and ellipses
// by the four corners of their (possibly rotated) box.

import { REMOVED } from './viewer.js';

const KEEP = [80, 175, 255];
const SEED = '#ffd84a';
const HINTS = {
  move: 'Click a region to select it, then drag it or its corners. Drag elsewhere to pan.',
  polygon: 'Click to add corners. Double-click, press Enter or click the first corner to finish.',
  lasso: 'Drag around an area. Hold Space to pan.',
  rectangle: 'Drag from corner to corner. Hold Space to pan.',
  ellipse: 'Drag from corner to corner. Hold Space to pan.',
  seed: 'Click a bright artifact that was missed, then raise its spread.',
};

const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const round = verts => verts.map(v => v.map(Math.round));

function outline([kind, verts]) {
  if (kind !== 'ellipse') return verts;
  const [a, b, c, d] = verts;
  const center = [0, 1].map(k => (a[k] + b[k] + c[k] + d[k]) / 4);
  return Array.from({ length: 72 }, (_, i) => {
    const t = i / 72 * 2 * Math.PI, u = Math.cos(t) / 2, v = Math.sin(t) / 2;
    return [0, 1].map(k => center[k] + u * (b[k] - a[k]) + v * (d[k] - a[k]));
  });
}

function contains(verts, [y, x]) {
  let inside = false;
  for (let i = 0, j = verts.length - 1; i < verts.length; j = i++) {
    const [yi, xi] = verts[i], [yj, xj] = verts[j];
    if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

function box(a, b) {
  return [[a[0], a[1]], [a[0], b[1]], [b[0], b[1]], [b[0], a[1]]];
}

// move one corner of a box, keeping the opposite corner and the angle
function moveCorner(verts, i, to) {
  const next = (i + 1) % 4, opposite = (i + 2) % 4, last = (i + 3) % 4, fixed = verts[opposite];
  const side = verts[next].map((v, k) => v - fixed[k]);
  const length = Math.hypot(...side) || 1, u = side.map(v => v / length);
  const cross = verts[last].map((v, k) => v - fixed[k]), clen = Math.hypot(...cross) || 1;
  const w = cross.map(v => v / clen), d = to.map((v, k) => v - fixed[k]);
  const along = d[0] * u[0] + d[1] * u[1], across = d[0] * w[0] + d[1] * w[1];
  const out = [...verts];
  out[i] = fixed.map((v, k) => v + along * u[k] + across * w[k]);
  out[next] = fixed.map((v, k) => v + along * u[k]);
  out[last] = fixed.map((v, k) => v + across * w[k]);
  return out;
}

export class Regions {
  // onShapes(shapes): the user changed them. onSeed(point): add a seed there.
  constructor(viewer, canvas, { onShapes, onSeed, onSelect }) {
    Object.assign(this, { viewer, canvas, onShapes, onSeed, onSelect });
    this.active = false;
    this.name = 'move';
    this.removeInside = true;
    this.reset();
  }

  reset() {
    this.shapes = [];
    this.seeds = [];
    this.selected = this.seed = this.draft = this.edit = this.pointer = null;
  }

  get hint() { return HINTS[this.name]; }

  setTool(name) {
    this.name = name;
    this.draft = null;
    if (name !== 'move') this.selected = null;
    this.viewer.canvas.classList.toggle('drawing', this.active && name !== 'move');
    this.changed();
  }

  setShapes(shapes) {
    if (this.selected !== null && this.selected >= shapes.length) this.selected = null;
    this.shapes = shapes;
    this.draw();
  }

  setSeeds(seeds) {
    this.seeds = seeds;
    if (!seeds.some(s => s.id === this.seed)) this.seed = null;
    this.draw();
  }

  changed() { this.onSelect(); this.draw(); }

  commit(shapes) {
    this.shapes = shapes;
    this.onShapes(shapes);
    this.changed();
  }

  deleteSelected() {
    const { selected } = this;
    this.selected = null;
    if (selected !== null) this.commit(this.shapes.filter((_, i) => i !== selected));
  }

  // --------------------------------------------------------- pointer events

  near(point, at, reach = 9) { return distance(this.viewer.toScreen(point), at) <= reach; }

  shapeAt(at) {
    const p = this.viewer.toImage(at);
    for (let i = this.shapes.length - 1; i >= 0; i--) if (contains(outline(this.shapes[i]), p)) return i;
    return null;
  }

  // returns true to take over the drag; otherwise the view pans
  down(at) {
    const p = this.viewer.toImage(at);
    if (this.name === 'lasso') { this.draft = ['polygon', [p]]; return true; }
    if (this.name === 'rectangle' || this.name === 'ellipse') {
      this.draft = [this.name, box(p, p)];
      return true;
    }
    if (this.name !== 'move' || this.selected === null) return false;
    const [, verts] = this.shapes[this.selected];
    const corner = this.hasHandles(verts) ? verts.findIndex(v => this.near(v, at)) : -1;
    if (corner < 0 && this.shapeAt(at) !== this.selected) return false;
    this.edit = { corner, from: p, verts, before: this.shapes, moved: false };
    return true;
  }

  drag(at) {
    const p = this.viewer.toImage(at);
    if (this.edit) {
      const { corner, from, verts, before } = this.edit, kind = before[this.selected][0];
      let next;
      if (corner < 0) next = verts.map(v => [v[0] + p[0] - from[0], v[1] + p[1] - from[1]]);
      else if (kind === 'rectangle' || kind === 'ellipse') next = moveCorner(verts, corner, p);
      else next = verts.map((v, i) => (i === corner ? p : v));
      this.edit.moved = true;
      this.shapes = before.map((s, i) => (i === this.selected ? [kind, round(next)] : s));
    } else if (this.draft) {
      if (this.name === 'lasso') {
        const { 1: verts } = this.draft;
        if (!this.near(verts[verts.length - 1], at, 3)) verts.push(p);
      } else this.draft[1] = box(this.draft[1][0], p);
    }
    this.draw();
  }

  up() {
    if (this.edit) {
      const { moved } = this.edit;
      this.edit = null;
      if (moved) this.commit(this.shapes);
    } else if (this.draft) this.finish();
  }

  click(at) {
    const p = this.viewer.toImage(at);
    if (this.name === 'polygon') {
      const verts = this.draft?.[1];
      if (verts?.length >= 3 && this.near(verts[0], at)) return this.finish();
      // the second click of a double click lands on the previous corner
      if (verts && this.near(verts[verts.length - 1], at, 3)) return undefined;
      if (verts) verts.push(p); else this.draft = ['polygon', [p]];
    } else if (this.name === 'seed') {
      this.onSeed(p);
    } else if (this.name === 'move') {
      const seed = this.seeds.find(s => this.near(s.at, at, 11));
      this.seed = seed ? seed.id : null;
      this.selected = seed ? null : this.shapeAt(at);
      return this.changed();
    }
    return this.draw();
  }

  doubleClick() { if (this.name === 'polygon') this.finish(); }

  hover(at) {
    this.pointer = at;
    if (this.name === 'polygon' && this.draft) this.draw();
  }

  cancel() {
    if (this.edit) this.shapes = this.edit.before;
    this.draft = this.edit = null;
    this.draw();
  }

  finish() {
    if (!this.draft) return;
    const [kind, verts] = this.draft;
    this.draft = null;
    const screen = verts.map(v => this.viewer.toScreen(v));
    const span = k => Math.max(...screen.map(v => v[k])) - Math.min(...screen.map(v => v[k]));
    // ignore accidental clicks and slips
    if (verts.length >= 3 && span(0) > 3 && span(1) > 3) this.commit([...this.shapes, [kind, round(verts)]]);
    else this.draw();
  }

  // returns true if the key was used
  key(e) {
    if (e.key === 'Escape') {
      if (!this.draft && !this.edit) this.selected = this.seed = null;
      this.cancel();
      this.onSelect();
      return true;
    }
    if (e.key === 'Enter' && this.draft) { this.finish(); return true; }
    if (e.key !== 'Backspace' && e.key !== 'Delete') return false;
    if (this.draft && this.name === 'polygon') {
      this.draft[1].pop();
      if (!this.draft[1].length) this.draft = null;
      this.draw();
      return true;
    }
    return false;
  }

  // ---------------------------------------------------------------- drawing

  hasHandles(verts) { return verts.length <= 60; }

  draw() {
    const { canvas, viewer } = this, ratio = devicePixelRatio || 1;
    const width = Math.round(canvas.clientWidth * ratio), height = Math.round(canvas.clientHeight * ratio);
    if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
    const c = canvas.getContext('2d');
    c.setTransform(ratio, 0, 0, ratio, 0, 0);
    c.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
    if (!this.active || !viewer.image) return;
    const color = this.removeInside ? REMOVED : KEEP;
    const trace = verts => {
      c.beginPath();
      for (const v of verts) c.lineTo(...viewer.toScreen(v));
    };
    const dot = (v, size, fill) => {
      c.beginPath();
      c.arc(...viewer.toScreen(v), size, 0, 7);
      c.fillStyle = fill;
      c.fill();
      c.stroke();
    };

    this.shapes.forEach((shape, i) => {
      trace(outline(shape));
      c.closePath();
      c.fillStyle = `rgba(${color}, ${i === this.selected ? 0.3 : 0.18})`;
      c.fill();
      c.lineWidth = i === this.selected ? 3 : 2;
      c.strokeStyle = `rgb(${color})`;
      c.stroke();
    });
    if (this.selected !== null) {
      const [, verts] = this.shapes[this.selected];
      c.lineWidth = 2;
      if (this.hasHandles(verts)) for (const v of verts) dot(v, 5, '#fff');
    }
    if (this.draft) {
      const [kind, verts] = this.draft;
      trace(outline(this.draft));
      if (this.name === 'polygon' && this.pointer) c.lineTo(...this.pointer);
      if (kind !== 'polygon') c.closePath();
      c.lineWidth = 2;
      c.strokeStyle = '#fff';
      c.stroke();
      c.strokeStyle = `rgb(${color})`;
      if (this.name === 'polygon') for (const v of verts) dot(v, 4, '#fff');
    }
    c.lineWidth = 2;
    for (const seed of this.seeds) {
      c.strokeStyle = seed.id === this.seed ? '#fff' : '#22262b';
      dot(seed.at, seed.id === this.seed ? 8 : 6, SEED);
    }
  }
}
