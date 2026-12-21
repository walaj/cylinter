import { Histogram } from './histogram.js';
import { Regions } from './regions.js';
import { Viewer } from './viewer.js';

const $ = id => document.getElementById(id);
const number = n => n.toLocaleString();
const url = (...parts) => '/api/' + parts.map(encodeURIComponent).join('/');

let state = null;          // server state: steps, samples, saved choices
let step = null, sample = null;
let cells = null;          // { values, valid } of the open sample
let suggested = null;
let loading = 0;           // identifies the newest open() call
const drafts = new Map();  // unsaved cutoffs, by step and sample
let undo = [];             // earlier cutoffs of the open sample
let selection = null;      // regions and artifacts of the open sample, from the server

const viewer = new Viewer($('view'), {
  onView: view => { showScale(view); regions.draw(); }, onTileError: fail,
});
const histogram = new Histogram($('histogram'), {
  onStart: () => remember(),
  onChange: cutoffs => setCutoffs(cutoffs),
});
const regions = new Regions(viewer, $('overlay'), {
  onShapes: shapes => editRegions({ action: 'shapes', shapes }),
  onSeed: ([y, x]) => editRegions({ action: 'add-seed', channel: $('artifact-channel').value, y, x }, true),
  onSelect: () => renderRegions(),
});

// offer the view that is not on display
histogram.onView = () => {
  $('plot-range').hidden = false;
  $('plot-range').textContent = histogram.view ? 'Show all cells' : 'Zoom to main peak';
};
$('plot-range').onclick = () => {
  if (histogram.view) histogram.setView(histogram.full); else histogram.focus(true);
};

async function request(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error('Cannot reach CyLinter. Check that it is still running in the terminal.');
  }
  if (!response.ok) throw new Error((await response.json()).error);
  return response;
}
const getJSON = async (...parts) => (await request(url(...parts))).json();
const post = async (parts, body = {}) => (await request(url(...parts), {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
})).json();

function say(text = '', ...extra) {
  $('message').className = '';
  $('message').replaceChildren(text, ...extra);
}
function fail(error) {
  say(error.message);
  $('message').className = 'error';
}
function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

// ---------------------------------------------------------------- navigation

const stepInfo = (name = step) => state.steps.find(s => s.name === name);
const sampleInfo = () => stepInfo()?.samples.find(s => s.name === sample);
const onRegions = () => stepInfo()?.kind === 'regions';
const draftKey = (name, inStep = step) => JSON.stringify([inStep, name]);
const running = () => state.job?.status === 'running';

function isEdited(s, inStep = step) {
  const draft = drafts.get(draftKey(s.name, inStep));
  return s.edited ||
    (!!draft && !(s.cutoffs && draft[0] === s.cutoffs[0] && draft[1] === s.cutoffs[1]));
}
const isFinished = s => s.saved && !isEdited(s);

function renderNavigation() {
  const notes = { locked: 'Not ready', open: 'In progress', done: 'Applied', changed: 'Needs applying again' };
  $('steps').replaceChildren(...state.steps.map(s => {
    const button = element('button', {
      disabled: s.status === 'locked', title: s.reason || '', onclick: () => openStep(s.name),
    }, s.label, element('small', { textContent: notes[s.status] }));
    if (s.name === step) button.setAttribute('aria-current', 'step');
    return button;
  }));

  $('samples').replaceChildren(...(stepInfo()?.samples || []).map(s => {
    const note = isEdited(s) ? 'Not saved' : s.saved ? 'Saved' : 'To review';
    const button = element('button', { onclick: () => open(step, s.name) },
      element('span', { textContent: s.name, title: s.name }),
      element('small', { textContent: note, className: isFinished(s) ? '' : 'todo' }));
    if (s.name === sample) button.setAttribute('aria-current', 'true');
    return element('li', {}, button);
  }));
  renderActions();
}

function renderActions() {
  const info = stepInfo(), busy = running();
  const left = (info?.samples || []).filter(s => !isFinished(s)).length;
  const applying = busy && state.job.kind === 'apply';
  $('apply').disabled = !info || info.status === 'locked' || busy || left > 0;
  $('apply').textContent = applying ? 'Applying…' : info ? `Apply ${info.label.toLowerCase()}` : 'Apply';
  $('apply').classList.toggle('primary', info?.status !== 'done');
  $('apply').title = left ? `${left} sample${left > 1 ? 's' : ''} still to save` : '';
  $('save').textContent = onRegions() ? 'Save regions' : 'Save cutoffs';
  $('save').disabled = busy || !cells || !(onRegions() ? selection : histogram.cutoffs);
  $('undo').disabled = busy || !(onRegions() ? selection?.canUndo : undo.length);
  $('suggest').disabled = !cells || !suggested;
  $('lower').disabled = $('upper').disabled = !cells;
  if (onRegions()) renderRegions();
}

function openStep(name) {
  const { samples } = stepInfo(name);
  const same = name !== step && samples.every(s => s.saved) && samples.some(s => s.name === sample);
  const next = same ? sample : (samples.find(s => !s.saved) || samples[0])?.name;
  open(name, next || null);
}

async function open(newStep, newSample) {
  const token = ++loading, current = () => token === loading;
  const newImage = sample !== newSample || !viewer.image, newLayers = newImage || step !== newStep;
  [step, sample] = [newStep, newSample];
  cells = suggested = selection = histogram.data = histogram.gmm = histogram.cutoffs = null;
  undo = [];
  const drawing = onRegions();
  document.body.classList.toggle('regions', drawing);
  $('regions').hidden = !drawing;
  $('plot').hidden = drawing;
  $('plot-range').hidden = true;
  regions.reset();
  regions.active = drawing;
  regions.removeInside = state.removeInside;
  viewer.tool = drawing ? regions : null;
  regions.setTool('move');
  applySettings();
  viewer.setPoints(new Float32Array(), new Float64Array(), 0, [0, 1]);
  histogram.draw();
  $('lower').value = $('upper').value = '';
  $('counts').textContent = sample ? 'Loading cells…' : 'No samples are listed in samplesForROISelection, so this step keeps every cell.';
  renderNavigation();
  if (newImage) { viewer.setImage(sample, null); $('scale-bar').hidden = true; }
  if (!sample) { viewer.layers = []; $('images').replaceChildren(); return; }

  const image = !newLayers ? null : (async () => {
    if (newImage) {
      const loaded = await getJSON('image', sample);
      if (!current()) return;
      viewer.setImage(sample, loaded);
    }
    showImageControls(newImage);
  })();

  const data = Promise.all([
    request(url('cells', step, sample)).then(r => r.arrayBuffer()),
    drawing ? null : getJSON('histogram', step, sample),
  ]).then(([buffer, bars]) => {
    if (!current()) return;
    const n = buffer.byteLength / 16;
    const values = new Float64Array(buffer, 0, n), xy = new Float32Array(buffer, n * 8);
    if (drawing) {
      cells = { values, valid: n };
      viewer.setPoints(xy, values, n, [-1, 1]);  // one color: values are all 0
      return;
    }
    let valid = n;
    while (valid && Number.isNaN(values[valid - 1])) valid--;
    const at = q => values[Math.min(Math.floor(q * valid), valid - 1)];
    // extreme cells would otherwise leave all others the same color
    const spread = 2.5 * (at(0.75) - at(0.25));
    let range = [Math.max(at(0.01), bars.edges[0], at(0.25) - spread), Math.min(at(0.99), at(0.75) + spread)];
    if (!(range[1] > range[0])) range = [bars.edges[0], bars.edges[bars.edges.length - 1]];
    cells = { values, valid };
    viewer.setPoints(xy, values, valid, range);
    Object.assign(histogram, { data: bars, values, valid, range, view: null, label: stepInfo().axis });
    setCutoffs(drafts.get(draftKey(sample)) || sampleInfo().cutoffs, false);
    histogram.focus();
  });

  // the mixture model can take a while on big samples; nothing waits for it
  const model = drawing ? data.then(() => current() && showSelection()) :
    Promise.all([getJSON('gmm', step, sample), data]).then(([fit]) => {
      if (!current()) return;
      suggested = fit.cutoffs;
      histogram.gmm = fit;
      if (!histogram.cutoffs) { setCutoffs(suggested, false); histogram.focus(); }
      else { histogram.draw(); renderActions(); }
      const { samples } = stepInfo(), next = samples[samples.findIndex(s => s.name === sample) + 1];
      if (next) getJSON('gmm', step, next.name).catch(() => {});  // so it is ready when opened
    });

  for (const result of await Promise.allSettled([image, data, model])) {
    if (result.status === 'rejected' && current()) { fail(result.reason); break; }
  }
}

function showCounts(total, removed, note) {
  $('counts').replaceChildren(
    `${number(total - removed)} of ${number(total)} cells kept`,
    element('small', { textContent: note || `${number(removed)} removed (${(100 * removed / (total || 1)).toFixed(1)}%)` }),
  );
}

// ------------------------------------------------------------------- cutoffs

function countBelow(limit, inclusive) {
  let from = 0, to = cells.valid;
  while (from < to) {
    const middle = (from + to) >> 1, v = cells.values[middle];
    if (inclusive ? v <= limit : v < limit) from = middle + 1; else to = middle;
  }
  return from;
}

function setCutoffs(cutoffs, isEdit = true) {
  histogram.cutoffs = cutoffs;
  if (isEdit) {
    if (cutoffs) drafts.set(draftKey(sample), cutoffs); else drafts.delete(draftKey(sample));
  }
  let first = 0, last = cells.valid;
  // same rule as the pipeline: equal cutoffs mean "keep everything"
  if (cutoffs && cutoffs[0] !== cutoffs[1]) {
    first = countBelow(cutoffs[0], false);
    last = Math.max(first, countBelow(cutoffs[1], true));
  }
  viewer.setKept(first, last);
  histogram.draw();
  if (document.activeElement !== $('lower')) $('lower').value = cutoffs ? +cutoffs[0].toFixed(4) : '';
  if (document.activeElement !== $('upper')) $('upper').value = cutoffs ? +cutoffs[1].toFixed(4) : '';
  showCounts(cells.values.length, first + cells.valid - last,
    !cutoffs ? 'Working out suggested cutoffs…'
      : cutoffs[0] === cutoffs[1] ? 'Equal cutoffs keep every cell' : '');
  if (isEdit) renderNavigation(); else renderActions();
}

function remember() {
  undo.push(histogram.cutoffs);
  if (undo.length > 100) undo.shift();
}
function undoLast() {
  if ($('undo').disabled) return;
  if (onRegions()) editRegions({ action: 'undo' });
  else setCutoffs(undo.pop());
}

for (const [index, id] of ['lower', 'upper'].entries()) {
  $(id).addEventListener('change', () => {
    const value = $(id).valueAsNumber, now = histogram.cutoffs || suggested;
    if (!cells || !now) return;
    const next = [...now];
    if (Number.isFinite(value)) next[index] = value;
    if (next[0] > next[1]) {
      fail(new Error('The lower cutoff must not exceed the upper cutoff.'));
      $(id).value = +now[index].toFixed(4);
      return;
    }
    say();
    remember();
    setCutoffs(next);
  });
}
$('suggest').onclick = () => { remember(); setCutoffs(suggested); };
$('undo').onclick = undoLast;
addEventListener('keydown', e => {
  const typing = e.target.closest('input, select');
  if ((e.metaKey || e.ctrlKey) && !e.shiftKey && e.key.toLowerCase() === 'z' && e.target.type !== 'number') {
    e.preventDefault();
    undoLast();
  } else if (onRegions() && !typing && !(e.key === 'Enter' && e.target.closest('button') && !regions.draft)) {
    if (regions.key(e)) e.preventDefault();
    else if ((e.key === 'Backspace' || e.key === 'Delete') && !$('delete').disabled) {
      e.preventDefault();
      $('delete').click();
    }
  }
});

$('cutoffs').addEventListener('submit', async e => {
  e.preventDefault();
  document.activeElement.blur();  // commit a number still being typed
  if ($('save').disabled) return;
  const [savedStep, savedSample, cutoffs] = [step, sample, histogram.cutoffs];
  $('save').disabled = true;
  try {
    if (onRegions()) {
      await editRegions({ action: 'save' });
      if (sampleInfo()?.edited || !sampleInfo()?.saved) return;  // the error is on screen
    } else {
      state = await post(['cutoffs', savedStep, savedSample], { lower: cutoffs[0], upper: cutoffs[1] });
      const key = draftKey(savedSample, savedStep), draft = drafts.get(key);
      if (draft && draft[0] === cutoffs[0] && draft[1] === cutoffs[1]) drafts.delete(key);
    }
    say(`Saved ${savedSample}.`);
    renderNavigation();
    if (step !== savedStep || sample !== savedSample) return;
    const { samples } = stepInfo(), here = samples.findIndex(s => s.name === sample);
    const next = [...samples.slice(here + 1), ...samples.slice(0, here)].find(s => !isFinished(s));
    if (next) open(step, next.name);
    else if (stepInfo().status !== 'done') say(`Every sample is saved. ${$('apply').textContent} to continue.`);
  } catch (error) {
    fail(error);
    renderActions();
  }
});

// ------------------------------------------------------------------- regions

// Edits are sent one at a time, in order. The server keeps the draft, so it
// survives a reload, and decides which cells are removed.
let queue = Promise.resolve(), waiting = 0;
function editRegions(edit, selectNewest = false) {
  const [forStep, forSample] = [step, sample];
  waiting++;
  queue = queue.then(async () => {
    try {
      state = await post(['regions', forSample], edit);
    } catch (error) {
      fail(error);
    }
    waiting--;
    if (step !== forStep || sample !== forSample) return;
    try {
      if (running()) { renderNavigation(); await followJob(); }
      if (!waiting) await showSelection(selectNewest);
      renderNavigation();
    } catch (error) {
      fail(error);
    }
  });
  return queue;
}

async function showSelection(selectNewest = false) {
  const shown = sample, token = loading;
  const [loaded, flags] = await Promise.all([
    getJSON('regions', shown),
    request(url('removed', shown)).then(r => r.arrayBuffer()),
  ]);
  if (token !== loading || waiting) return;  // a newer edit will show itself
  selection = loaded;
  regions.setShapes(loaded.shapes);
  const removed = viewer.setRemoved(new Uint8Array(flags));
  showCounts(cells.values.length, removed);

  await Promise.all(Object.entries(loaded.artifacts).map(async ([channel, artifact]) => {
    const name = `artifact:${channel}`, old = viewer.layers.find(l => l.name === name);
    artifact.layer = old?.version === artifact.version ? old : {
      name, version: artifact.version, info: await getJSON('layer', shown, name),
      color: [1, 0.35, 0.2], alpha: 0.4, visible: true,
    };
  }));
  if (token !== loading) return;
  viewer.layers = [
    ...viewer.layers.filter(l => !l.name.startsWith('artifact:')),
    ...Object.values(loaded.artifacts).map(a => a.layer),
  ];
  viewer.draw();
  if (selectNewest) {
    regions.setTool('move');
    regions.seed = loaded.artifacts[$('artifact-channel').value]?.seeds.at(-1)?.id ?? null;
  }
  renderActions();
}

function renderRegions() {
  if (!onRegions()) return;
  const busy = running(), channel = $('artifact-channel').value;
  const artifact = selection?.artifacts[channel];
  $('regions-title').textContent = state.removeInside ? 'Regions to remove' : 'Regions to keep';
  $('hint').textContent = regions.hint;
  for (const button of document.querySelectorAll('[data-tool]')) {
    button.setAttribute('aria-pressed', button.dataset.tool === regions.name);
    button.disabled = busy || !selection || (button.dataset.tool === 'seed' && !artifact);
  }
  $('delete').disabled = busy || (regions.selected === null && regions.seed === null);

  $('artifacts').hidden = !state.detectArtifacts || !state.markers.length;
  for (const option of $('artifact-channel').options) {
    const seeds = selection?.artifacts[option.value]?.seeds.length;
    option.textContent = seeds === undefined ? option.value : `${option.value} (${seeds} found)`;
  }
  $('detect').disabled = busy || !selection;
  $('detect').textContent = busy && state.job.kind === 'detect' ? 'Finding…' : 'Find artifacts';
  $('clear').disabled = busy || !artifact;
  $('sensitivity').disabled = busy;
  $('sensitivity-value').textContent = $('auto').checked && !artifact ? '' : $('sensitivity').value;

  regions.seeds = artifact?.seeds || [];
  if (!regions.seeds.some(s => s.id === regions.seed)) regions.seed = null;
  const seed = regions.seeds.find(s => s.id === regions.seed);
  $('tolerance').disabled = busy || !seed;
  $('tolerance').max = artifact?.maxTolerance || 1;
  $('tolerance').value = seed?.tolerance || 0;
  $('tolerance-value').textContent = seed ? seed.tolerance : artifact?.seeds.length ? 'Select a seed' : '';
  regions.draw();
}

for (const button of document.querySelectorAll('[data-tool]')) {
  button.onclick = () => { regions.setTool(button.dataset.tool); button.blur(); };
}
$('delete').onclick = () => {
  if (regions.seed !== null) {
    editRegions({ action: 'remove-seed', channel: $('artifact-channel').value, seed: regions.seed });
  } else regions.deleteSelected();
};
$('artifact-channel').onchange = () => {
  showMarker($('artifact-channel').value);
  const known = selection?.artifacts[$('artifact-channel').value]?.sensitivity;
  if (known != null) $('sensitivity').value = known;
  $('auto').checked = true;
  regions.seed = null;
  renderRegions();
};
$('auto').onchange = renderRegions;
$('sensitivity').oninput = () => { $('auto').checked = false; renderRegions(); };
$('detect').onclick = async () => {
  const channel = $('artifact-channel').value;
  showMarker(channel);
  say(`Looking for artifacts in ${channel}…`);
  await editRegions({
    action: 'detect', channel, sensitivity: $('auto').checked ? null : $('sensitivity').valueAsNumber,
  });
  const used = selection?.artifacts[channel]?.sensitivity;
  if (used != null) $('sensitivity').value = used;
  renderRegions();
};
$('clear').onclick = () => editRegions({ action: 'clear', channel: $('artifact-channel').value });
$('tolerance').oninput = () => { $('tolerance-value').textContent = $('tolerance').value; };
$('tolerance').onchange = () => editRegions({
  action: 'tolerance', channel: $('artifact-channel').value, seed: regions.seed,
  tolerance: $('tolerance').valueAsNumber,
});

// ---------------------------------------------------------------------- jobs

$('apply').onclick = async () => {
  $('apply').disabled = true;
  try {
    state = await post(['apply', step]);
    renderNavigation();
    await followJob();
  } catch (error) {
    fail(error);
    renderNavigation();
  }
};

async function followJob() {
  if (state.job.kind === 'apply') say('Filtering cells and writing the checkpoint…');
  while (running()) {
    await new Promise(resolve => setTimeout(resolve, 300));
    state = await getJSON('state');
  }
  renderNavigation();
  const { job } = state;
  if (job.kind === 'detect') {
    if (job.status === 'error') throw new Error(`Artifacts were not searched for. ${job.message}`);
    say(job.found ? `Found ${job.found} artifact${job.found > 1 ? 's' : ''} in ${job.channel}.`
      : `No artifacts found in ${job.channel}. Raise the sensitivity to look harder.`);
    return;
  }
  if (job.status === 'error') throw new Error(`The filter was not applied. ${job.message}`);
  const summary = `${stepInfo(job.step).label} applied: ${number(job.after)} of ${number(job.before)} cells kept.`;
  const next = state.steps[state.steps.findIndex(s => s.name === job.step) + 1];
  if (next) {
    say(summary, element('button', {
      textContent: `Open ${next.label.toLowerCase()}`, onclick: () => { say(); openStep(next.name); },
    }));
  } else {
    say(`${summary} Continue in the terminal: `, element('code', {
      textContent: `cylinter --module ${state.nextModule} '${state.config.replaceAll("'", "'\\''")}'`,
    }));
  }
}

// ------------------------------------------------------------------- display

const settings = {
  'show-kept': true, 'show-removed': true, 'point-size': 4, 'point-opacity': 0.7, 'show-outlines': false,
  'show-kept-regions': false,  // cells would hide the tissue that is being judged
};
try { Object.assign(settings, JSON.parse(localStorage.cylinter || '{}')); } catch { /* use defaults */ }
const settingName = id => (id === 'show-kept' && state && onRegions() ? 'show-kept-regions' : id);

function applySettings() {
  $('show-kept').checked = settings[settingName('show-kept')];
  Object.assign(viewer.style, {
    kept: $('show-kept').checked, removed: settings['show-removed'],
    pointSize: settings['point-size'], pointOpacity: settings['point-opacity'],
  });
  const outlines = viewer.layers.find(l => l.name === 'outlines');
  if (outlines) { outlines.visible = settings['show-outlines']; loadLayer(outlines); }
  viewer.draw();
}
for (const id of ['show-kept', 'show-removed', 'point-size', 'point-opacity', 'show-outlines']) {
  const input = $(id), isCheck = input.type === 'checkbox';
  if (isCheck) input.checked = settings[id]; else input.value = settings[id];
  input.addEventListener('input', () => {
    settings[settingName(id)] = isCheck ? input.checked : input.valueAsNumber;
    try { localStorage.cylinter = JSON.stringify(settings); } catch { /* not remembered */ }
    applySettings();
  });
}

// images are only read once they are shown
async function loadLayer(layer) {
  if (!layer.visible || layer.info || layer.pending) return;
  layer.pending = true;
  const token = loading;
  try {
    const info = await getJSON('layer', sample, layer.name);
    if (token !== loading && !viewer.layers.includes(layer)) return;
    layer.info = info;
    layer.showLevels?.();
    viewer.draw();
  } catch (error) {
    fail(error);
  }
  layer.pending = false;
}

let marker = '';  // extra marker on display, kept from sample to sample
function showMarker(name) {
  marker = name;
  const select = $('marker');
  if (select) { select.value = name; select.onchange(); }
}

function showImageControls(newImage) {
  const known = new Map(newImage ? [] : viewer.layers.map(l => [l.name, l]));
  const keep = layer => {  // do not reload or reset an image already on display
    const old = known.get(layer.name);
    return Object.assign(layer, { info: old?.info, contrast: old?.contrast });
  };
  const base = stepInfo().layers.map(l => keep({
    name: `channel:${l.marker}`, color: l.color, visible: true, label: l.marker,
  }));
  const extra = keep({ name: `channel:${marker}`, color: [0.2, 1, 0.3], visible: !!marker });
  const outlines = keep({ name: 'outlines', color: [0.25, 0.9, 1], alpha: 0.8, above: true, visible: false });
  viewer.layers = [...base, extra, outlines];

  const levels = layer => {
    const black = element('input', { type: 'range', step: 'any', min: 0 });
    const white = element('input', { type: 'range', step: 'any', min: 0 });
    layer.showLevels = () => {
      const has = layer.visible && !!layer.info;
      black.disabled = white.disabled = !has;
      if (!has) return;
      const [low, high] = layer.contrast || layer.info.contrast;
      black.max = white.max = Math.min(65535, Math.max(layer.info.contrast[1] * 2, high));
      black.value = low;
      white.value = high;
    };
    const change = moved => {
      let low = black.valueAsNumber, high = white.valueAsNumber;
      if (low >= high) { if (moved === black) high = low + 1; else low = Math.max(high - 1, 0); }
      layer.contrast = [low, Math.max(high, low + 1)];
      [black.value, white.value] = layer.contrast;
      viewer.draw();
    };
    black.oninput = () => change(black);
    white.oninput = () => change(white);
    layer.showLevels();
    return [element('label', { className: 'slide' }, 'Black level ', black),
      element('label', { className: 'slide' }, 'White level ', white)];
  };
  const swatch = layer => {
    const dot = element('span', { className: 'swatch' });
    dot.style.background = `rgb(${layer.color.map(v => v * 255)})`;
    return dot;
  };

  const rows = base.flatMap(layer => {
    const box = element('input', { type: 'checkbox', checked: true });
    box.oninput = () => { layer.visible = box.checked; layer.showLevels(); loadLayer(layer); viewer.draw(); };
    return [element('label', { className: 'check' }, box, layer.label, swatch(layer)), ...levels(layer)];
  });
  const select = element('select', { id: 'marker' },
    element('option', { value: '', textContent: 'None' }),
    ...state.markers.map(m => element('option', { value: m, textContent: m })));
  select.value = marker;
  const extraLevels = levels(extra);
  select.onchange = () => {
    marker = select.value;
    if (extra.name !== `channel:${marker}`) {
      Object.assign(extra, { name: `channel:${marker}`, info: null, contrast: null, pending: false });
    }
    extra.visible = !!marker;
    for (const row of extraLevels) row.hidden = !marker;
    extra.showLevels();
    loadLayer(extra);
    viewer.draw();
  };
  if (state.markers.length) {
    rows.push(element('label', { className: 'check' }, 'Marker ', select, swatch(extra)), ...extraLevels);
  }
  $('images').replaceChildren(...rows);
  select.onchange();
  $('outlines-row').hidden = !viewer.image.hasOutlines;
  if (viewer.image.hasOutlines) applySettings();
  base.forEach(loadLayer);
  if (selection) showSelection().catch(fail);  // it loaded first; add its masks back
}
$('fit').onclick = () => viewer.fit();
$('zoom-in').onclick = () => viewer.zoomBy(1.5);
$('zoom-out').onclick = () => viewer.zoomBy(1 / 1.5);

function showScale({ zoom }) {
  const { pixelSize, unit } = viewer.image;
  const perPixel = (pixelSize || 1) / zoom;  // units per screen pixel
  const raw = perPixel * 140, power = 10 ** Math.floor(Math.log10(raw));
  const length = [5, 2, 1].find(m => m * power <= raw) * power;
  $('scale-bar').hidden = false;
  $('scale-bar').style.width = `${length / perPixel}px`;
  $('scale-bar').firstElementChild.textContent = `${+length.toPrecision(3)} ${pixelSize ? unit || 'µm' : 'px'}`;
}

// --------------------------------------------------------------------- start

try {
  state = await getJSON('state');
  $('artifact-channel').replaceChildren(...state.markers.map(m => element('option', { value: m, textContent: m })));
  applySettings();
  const ready = state.steps.filter(s => s.status !== 'locked');
  const first = ready.find(s => s.status !== 'done') || ready[ready.length - 1];
  if (first) openStep(first.name);
  else { renderNavigation(); $('counts').textContent = ''; say(state.steps[0].reason); }
  if (running()) await followJob();
} catch (error) {
  fail(error);
}
