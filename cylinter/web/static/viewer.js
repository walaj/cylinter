// WebGL2 view of a tiled image pyramid with millions of cells on top.

export const VIRIDIS = [
  [68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142],
  [31, 158, 137], [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37],
];
export const REMOVED = [235, 70, 95];

const MAX_REQUESTS = 8;
const MAX_TILES = 384;  // about 200 MB of 512 x 512 16-bit textures

const TILE_VERTEX = `#version 300 es
uniform vec4 rect;  // x, y, width, height in clip space
out vec2 uv;
void main() {
  uv = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  gl_Position = vec4(rect.xy + uv * rect.zw, 0, 1);
}`;
const TILE_FRAGMENT = `#version 300 es
precision highp float; precision highp usampler2D;
uniform usampler2D tile;
uniform vec2 contrast;
uniform vec4 paint;  // alpha 0: add the color to what is below
in vec2 uv; out vec4 color;
void main() {
  ivec2 size = textureSize(tile, 0);
  float value = float(texelFetch(tile, min(ivec2(uv * vec2(size)), size - 1), 0).r);
  float v = clamp((value - contrast.x) / (contrast.y - contrast.x), 0.0, 1.0);
  color = paint.a > 0.0 ? vec4(paint.rgb * v * paint.a, v * paint.a) : vec4(paint.rgb * v, 0);
}`;
const POINT_VERTEX = `#version 300 es
layout(location = 0) in vec2 position;
layout(location = 1) in float value;
layout(location = 2) in vec4 paint;  // the cell's own color, used when painted is set
uniform bool painted;
uniform vec4 transform;  // clip = position * xy + zw
uniform float size;
uniform vec2 range;
uniform vec3 ramp[10];
uniform vec4 flat_color;  // used when alpha is above 0
out vec3 tint;
void main() {
  gl_Position = vec4(position * transform.xy + transform.zw, 0, 1);
  gl_PointSize = size;
  float t = clamp((value - range.x) / (range.y - range.x), 0.0, 1.0) * 9.0;
  int i = min(int(t), 8);
  tint = painted ? paint.rgb : flat_color.a > 0.0 ? flat_color.rgb : mix(ramp[i], ramp[i + 1], t - float(i));
}`;
const POINT_FRAGMENT = `#version 300 es
precision highp float;
uniform float opacity;
in vec3 tint; out vec4 color;
void main() {
  if (length(gl_PointCoord - 0.5) > 0.5) discard;
  color = vec4(tint * opacity, opacity);
}`;

function program(gl, vertex, fragment) {
  const p = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(p, shader);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const uniforms = {};
  for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
    const name = gl.getActiveUniform(p, i).name.replace('[0]', '');
    uniforms[name] = gl.getUniformLocation(p, name);
  }
  return { p, u: uniforms };
}

export class Viewer {
  constructor(canvas, { onView, onTileError }) {
    this.canvas = canvas;
    this.onView = onView;
    this.onTileError = onTileError;
    const gl = this.gl = canvas.getContext('webgl2', { alpha: false, stencil: true, antialias: false });
    if (!gl) throw new Error('This browser does not support WebGL2, which CyLinter needs.');
    this.tileProgram = program(gl, TILE_VERTEX, TILE_FRAGMENT);
    this.pointProgram = program(gl, POINT_VERTEX, POINT_FRAGMENT);
    this.emptyArray = gl.createVertexArray();
    this.pointArray = gl.createVertexArray();
    this.buffers = [gl.createBuffer(), gl.createBuffer()];
    this.groupBuffer = gl.createBuffer();
    this.colorBuffer = gl.createBuffer();
    gl.bindVertexArray(this.pointArray);
    this.buffers.forEach((buffer, i) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, i ? 1 : 2, gl.FLOAT, false, 0, 0);
    });
    gl.bindBuffer(gl.ARRAY_BUFFER, this.colorBuffer);
    gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.groupBuffer);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

    this.view = { x: 0, y: 0, zoom: 1 };  // image pixel at the centre; CSS px per image px
    this.fitted = true;
    this.tiles = new Map();
    this.requests = new Map();
    this.image = null;
    // { name, info: { levels, contrast }, version, color, alpha, visible };
    // drawn in order, those with `above` over the cells
    this.layers = [];
    this.points = { count: 0, first: 0, last: 0, valid: 0, range: [0, 1], groups: null };
    this.style = {};
    this.tool = null;  // gets pointer events before panning does
    this.space = false;
    this.dirty = false;
    new ResizeObserver(() => { this.fitted ? this.fit() : this.draw(); }).observe(canvas);
    this.listen();
  }

  // ---------------------------------------------------------------- content

  setImage(sample, image) {
    for (const controller of this.requests.values()) controller.abort();
    this.requests.clear();
    for (const tile of this.tiles.values()) if (tile.texture) this.gl.deleteTexture(tile.texture);
    this.tiles.clear();
    this.sample = sample;
    this.image = image;
    if (image) this.fit();
    this.draw();
  }

  // `low` is the color of cells removed by the lower cutoff
  setPoints(xy, values, valid, range, low = REMOVED) {
    const gl = this.gl;
    gl.bindVertexArray(this.pointArray);
    gl.disableVertexAttribArray(2);
    // log(0) is -Infinity, which shaders do not handle reliably
    const shaderValues = Float32Array.from(values, v => Math.max(v, -1e30));
    [xy, shaderValues].forEach((data, i) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers[i]);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    });
    this.points = { count: values.length, first: 0, last: valid, valid, range, groups: null, low };
    this.draw();
  }

  // new places for the same cells
  movePoints(xy) {
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.buffers[0]);
    this.gl.bufferData(this.gl.ARRAY_BUFFER, xy, this.gl.DYNAMIC_DRAW);
    this.draw();
  }

  // cells are sorted by value: [first, last) is kept, as is anything past `valid`
  setKept(first, last) {
    Object.assign(this.points, { first, last });
    this.draw();
  }

  // for cells in arbitrary order: flags[i] is 1 if cell i is removed
  setRemoved(flags) {
    const gl = this.gl, order = new Uint32Array(flags.length);
    let kept = 0, end = flags.length;
    for (let i = 0; i < flags.length; i++) order[flags[i] ? --end : kept++] = i;
    gl.bindVertexArray(this.pointArray);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, order, gl.DYNAMIC_DRAW);
    this.points.groups = { kept, count: flags.length };
    this.draw();
    return flags.length - kept;
  }

  // four bytes per cell (the last is unused); draws every cell in its color
  setColors(colors) {
    const gl = this.gl;
    gl.bindVertexArray(this.pointArray);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.colorBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, colors, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(2);
    this.points.painted = true;
    this.draw();
  }

  // with setColors(): fades (or hides) the cells whose flag is 0
  setPicked(flags, hide = false) {
    if (flags) this.setRemoved(Uint8Array.from(flags, f => (f ? 1 : 0)));
    else this.points.groups = null;
    this.points.hideRest = hide;
    this.draw();
  }

  // ------------------------------------------------------------------- view

  get size() {
    const [height, width] = this.image.size;
    return { width, height };
  }

  // Image coordinates put the center of the first pixel at (0, 0), like the
  // cell centroids and napari's shapes do.
  toImage([px, py]) {
    const { x, y, zoom } = this.view;
    return [y + (py - this.canvas.clientHeight / 2) / zoom, x + (px - this.canvas.clientWidth / 2) / zoom];
  }

  toScreen([row, col]) {
    const { x, y, zoom } = this.view;
    return [(col - x) * zoom + this.canvas.clientWidth / 2, (row - y) * zoom + this.canvas.clientHeight / 2];
  }

  fit() {
    if (!this.image) return;
    const { width, height } = this.size;
    const { clientWidth: w, clientHeight: h } = this.canvas;
    this.view = { x: width / 2 - 0.5, y: height / 2 - 0.5, zoom: Math.min(w / width, h / height) * 0.96 || 1 };
    this.fitted = true;
    this.draw();
  }

  zoomBy(factor, px = this.canvas.clientWidth / 2, py = this.canvas.clientHeight / 2) {
    if (!this.image) return;
    const v = this.view;
    const { width, height } = this.size;
    const dx = px - this.canvas.clientWidth / 2, dy = py - this.canvas.clientHeight / 2;
    const least = Math.min(100 / Math.max(width, height), 1);
    const zoom = Math.min(Math.max(v.zoom * factor, least), 40);
    v.x += dx / v.zoom - dx / zoom;
    v.y += dy / v.zoom - dy / zoom;
    v.zoom = zoom;
    this.fitted = false;
    this.draw();
  }

  listen() {
    const canvas = this.canvas, pointers = new Map();
    canvas.addEventListener('wheel', e => {
      e.preventDefault();
      const lines = e.deltaMode ? 16 : 1;
      this.zoomBy(Math.exp(-e.deltaY * lines * (e.ctrlKey ? 0.01 : 0.002)), e.offsetX, e.offsetY);
    }, { passive: false });
    let drawing = null, press = null;  // pointer given to the tool; start of a possible click
    canvas.addEventListener('pointerdown', e => {
      const at = [e.offsetX, e.offsetY];
      canvas.setPointerCapture(e.pointerId);
      const free = e.button === 0 && !this.space && !pointers.size && drawing === null && this.image;
      if (free && this.tool?.down(at, e)) { drawing = e.pointerId; return; }
      press = free ? at : null;
      pointers.set(e.pointerId, at);
      canvas.classList.add('dragging');
    });
    canvas.addEventListener('pointermove', e => {
      const now = [e.offsetX, e.offsetY];
      if (e.pointerId === drawing) { this.tool.drag(now, e); return; }
      const before = pointers.get(e.pointerId);
      if (!before) { if (this.image) this.tool?.hover(now); return; }
      if (press) {
        if (Math.hypot(now[0] - press[0], now[1] - press[1]) < 4) return;
        press = null;
      }
      const other = [...pointers].find(([id]) => id !== e.pointerId)?.[1];
      if (other) {
        const spread = p => Math.hypot(p[0] - other[0], p[1] - other[1]) || 1;
        this.zoomBy(spread(now) / spread(before), other[0], other[1]);
      } else {
        this.view.x -= (now[0] - before[0]) / this.view.zoom;
        this.view.y -= (now[1] - before[1]) / this.view.zoom;
        this.fitted = false;
        this.draw();
      }
      pointers.set(e.pointerId, now);
    });
    canvas.addEventListener('pointerup', e => {
      if (e.pointerId === drawing) { drawing = null; this.tool.up([e.offsetX, e.offsetY]); return; }
      if (press && pointers.size === 1) this.tool?.click(press);
      press = null;
    });
    canvas.addEventListener('pointercancel', () => {
      if (drawing !== null) this.tool.cancel();
      drawing = press = null;
    });
    for (const type of ['pointerup', 'pointercancel']) {
      canvas.addEventListener(type, e => {
        pointers.delete(e.pointerId);
        if (!pointers.size) canvas.classList.remove('dragging');
      });
    }
    canvas.addEventListener('dblclick', () => this.tool?.doubleClick());
    addEventListener('keydown', e => {
      if (e.code !== 'Space' || e.target.closest('button, input, select')) return;
      e.preventDefault();
      this.space = true;
    });
    addEventListener('keyup', e => { if (e.code === 'Space') this.space = false; });
    addEventListener('blur', () => { this.space = false; });
  }

  // ---------------------------------------------------------------- drawing

  draw() {
    if (this.dirty) return;
    this.dirty = true;
    requestAnimationFrame(() => { this.dirty = false; this.render(); });
  }

  render() {
    const gl = this.gl, canvas = this.canvas, ratio = devicePixelRatio || 1;
    const width = Math.round(canvas.clientWidth * ratio), height = Math.round(canvas.clientHeight * ratio);
    if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
    gl.viewport(0, 0, width, height);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (!this.image || !width || !height) return;

    const { x, y, zoom } = this.view;
    const sx = 2 * zoom / canvas.clientWidth, sy = -2 * zoom / canvas.clientHeight;
    const transform = [sx, sy, -x * sx, -y * sy];
    const wanted = [];
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);  // colors are premultiplied
    const shown = this.layers.filter(layer => layer.visible && layer.info);
    for (const layer of shown) if (!layer.above) this.drawLayer(layer, transform, ratio, wanted);
    if (this.points.count) this.drawPoints(transform, ratio);
    for (const layer of shown) if (layer.above) this.drawLayer(layer, transform, ratio, wanted);
    this.fetchTiles(wanted);
    this.onView(this.view);
  }

  visibleTiles(layer, level) {
    const { levels } = layer.info, size = this.image.tileSize;
    const [height, width] = levels[level];
    const full = this.size;
    const fx = full.width / width, fy = full.height / height;  // image px per level px
    const { x, y, zoom } = this.view;
    const hw = this.canvas.clientWidth / 2 / zoom, hh = this.canvas.clientHeight / 2 / zoom;
    const from = (v, f) => Math.max(0, Math.floor((v + 0.5) / f / size));
    const to = (v, f, n) => Math.min(Math.ceil(n / size) - 1, Math.floor((v + 0.5) / f / size));
    const tiles = [];
    for (let row = from(y - hh, fy); row <= to(y + hh, fy, height); row++) {
      for (let col = from(x - hw, fx); col <= to(x + hw, fx, width); col++) {
        const w = Math.min(size, width - col * size), h = Math.min(size, height - row * size);
        tiles.push({
          key: `${encodeURIComponent(layer.name)}/${level}/${row}/${col}?${layer.version || ''}`, w, h,
          rect: [col * size * fx - 0.5, row * size * fy - 0.5, w * fx, h * fy],
        });
      }
    }
    return tiles;
  }

  drawLayer(layer, transform, ratio, wanted) {
    const { info } = layer;
    const gl = this.gl, { p, u } = this.tileProgram;
    const fullWidth = this.size.width, coarsest = info.levels.length - 1;
    // the coarsest level that still has a pixel for every screen pixel
    let best = 0;
    while (best < coarsest &&
           fullWidth / info.levels[best + 1][1] <= 1.01 / (this.view.zoom * ratio)) best++;

    gl.useProgram(p);
    gl.bindVertexArray(this.emptyArray);
    gl.uniform2fv(u.contrast, layer.contrast || info.contrast);
    gl.uniform4f(u.paint, ...layer.color, layer.alpha || 0);
    // fine to coarse; the stencil lets coarser tiles fill only the gaps
    gl.enable(gl.STENCIL_TEST);
    gl.clear(gl.STENCIL_BUFFER_BIT);
    gl.stencilFunc(gl.EQUAL, 0, 0xff);
    gl.stencilOp(gl.KEEP, gl.KEEP, gl.INCR);
    for (let level = best; level <= coarsest; level++) {
      let complete = true;
      for (const tile of this.visibleTiles(layer, level)) {
        const cached = this.tiles.get(tile.key);
        if (cached?.texture) {
          this.tiles.delete(tile.key);  // move to the recently used end
          this.tiles.set(tile.key, cached);
          const [x, y, w, h] = tile.rect;
          gl.uniform4f(u.rect, x * transform[0] + transform[2], y * transform[1] + transform[3],
                       w * transform[0], h * transform[1]);
          gl.bindTexture(gl.TEXTURE_2D, cached.texture);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        } else {
          complete = false;
          if (!cached && level === coarsest) wanted.unshift(tile);
          else if (!cached && level === best) wanted.push(tile);
        }
      }
      if (complete) break;
    }
    gl.disable(gl.STENCIL_TEST);
  }

  drawPoints(transform, ratio) {
    const gl = this.gl, { p, u } = this.pointProgram, s = this.style;
    const { count, first, last, valid, range, groups, low } = this.points;
    gl.useProgram(p);
    gl.bindVertexArray(this.pointArray);
    gl.uniform4fv(u.transform, transform);
    // the size is in screen pixels, so the slider always has a visible
    // effect; past 1:1 the points grow with the image
    gl.uniform1f(u.size, s.pointSize * ratio * Math.max(1, this.view.zoom));
    gl.uniform1f(u.opacity, s.pointOpacity);
    gl.uniform2fv(u.range, range);
    gl.uniform3fv(u.ramp, VIRIDIS.flat().map(v => v / 255));
    const run = (from, to) => { if (to > from) gl.drawArrays(gl.POINTS, from, to - from); };
    const pick = (from, to) => {
      if (to > from) gl.drawElements(gl.POINTS, to - from, gl.UNSIGNED_INT, from * 4);
    };
    gl.uniform1i(u.painted, this.points.painted ? 1 : 0);
    if (this.points.painted) {
      if (!groups) { run(0, count); return; }
      if (!this.points.hideRest) {
        gl.uniform1f(u.opacity, s.pointOpacity * 0.12);
        pick(0, groups.kept);
        gl.uniform1f(u.opacity, s.pointOpacity);
      }
      pick(groups.kept, groups.count);
      return;
    }
    if (s.removed) {
      const paint = color => gl.uniform4f(u.flat_color, ...color.map(v => v / 255), 1);
      if (!groups) { paint(low); run(0, first); }
      paint(REMOVED);
      if (groups) pick(groups.kept, groups.count); else run(last, valid);
    }
    if (s.kept) {
      gl.uniform4f(u.flat_color, 0, 0, 0, 0);
      if (groups) pick(0, groups.kept);
      else { run(first, last); run(valid, count); }
    }
  }

  // ------------------------------------------------------------------ tiles

  fetchTiles(wanted) {
    const keys = new Set(wanted.map(t => t.key));
    for (const [key, controller] of this.requests) {
      if (!keys.has(key)) { controller.abort(); this.requests.delete(key); }
    }
    for (const tile of wanted) {
      if (this.requests.size >= MAX_REQUESTS) break;
      if (!this.requests.has(tile.key)) this.fetchTile(tile);
    }
  }

  async fetchTile({ key, w, h }) {
    const controller = new AbortController(), gl = this.gl;
    this.requests.set(key, controller);
    try {
      const response = await fetch(`/api/tile/${encodeURIComponent(this.sample)}/${key}`,
                                   { signal: controller.signal });
      if (!response.ok) throw new Error((await response.json()).error);
      const pixels = new Uint16Array(await response.arrayBuffer());
      if (controller.signal.aborted) return;
      const texture = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16UI, w, h, 0, gl.RED_INTEGER, gl.UNSIGNED_SHORT, pixels);
      for (const name of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) {
        gl.texParameteri(gl.TEXTURE_2D, name, gl.NEAREST);
      }
      this.tiles.set(key, { texture });
      for (const [old, tile] of this.tiles) {
        if (this.tiles.size <= MAX_TILES) break;
        if (tile.texture) gl.deleteTexture(tile.texture);
        this.tiles.delete(old);
      }
    } catch (error) {
      if (controller.signal.aborted) return;
      this.tiles.set(key, { failed: true });  // do not retry in a loop
      this.onTileError(error);
    }
    this.requests.delete(key);
    this.draw();
  }
}
