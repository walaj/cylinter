import { CellTypes, OTHER, typeColor } from './celltypes.js';
import { Clusters } from './clusters.js';
import { Embedding } from './embedding.js';
import { Histogram, LOW } from './histogram.js';
import { Regions } from './regions.js';
import { Results } from './results.js';
import { Viewer } from './viewer.js';

const $ = id => document.getElementById(id);
const number = n => n.toLocaleString();
const url = (...parts) => '/api/' + parts.map(encodeURIComponent).join('/');

let state = null;          // server state: steps, samples, saved choices
let step = null, sample = null;
let item = null;           // what is being reviewed: the sample, or a marker or channel
let cells = null;          // { values, valid } of the open sample
let chosen = null;         // [lower, upper] as saved: values, or percentiles for outliers;
                           // [gate] for gates, and the list of cell types
let suggested = null;
let loading = 0;           // identifies the newest open() call
const drafts = new Map();  // unsaved cutoffs, by step and item
let undo = [];             // earlier cutoffs of the open sample
let selection = null;      // regions and artifacts of the open sample, from the server

const viewer = new Viewer($('view'), {
  onView: view => { showScale(view); if (onResults()) results.drawOverlay(); else regions.draw(); }, onTileError: fail,
});
const histogram = new Histogram($('histogram'), {
  onStart: () => remember(),
  onChange: cutoffs => {
    if (onGate()) { setCutoffs([+cutoffs[0].toFixed(4)]); return; }
    if (!byPercentile()) { setCutoffs(cutoffs); return; }
    // only the handle that moved is converted, so the other keeps its value
    setCutoffs(chosen.map((p, i) => (cutoffs[i] === histogram.cutoffs[i] ? p : toPercentile(cutoffs[i], i))));
  },
});
const regions = new Regions(viewer, $('overlay'), {
  onShapes: shapes => { clearUnfinished(); editRegions({ action: 'shapes', shapes }); },
  onSeed: ([y, x]) => editRegions({ action: 'add-seed', channel: $('artifact-channel').value, y, x }, true),
  onSelect: () => renderRegions(),
});

// offer the view that is not on display
histogram.onView = () => {
  $('plot-range').hidden = false;
  $('plot-range').textContent = histogram.levels ? (histogram.view ? 'Show full range' : 'Zoom to levels')
    : histogram.view ? 'Show all cells' : 'Zoom to main peak';
};
$('plot-range').onclick = () => {
  if (histogram.levels && !histogram.view) zoomToLevels();
  else if (histogram.view) histogram.setView(histogram.full); else histogram.focus(true);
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
const itemInfo = () => stepInfo()?.items.find(s => s.name === item);
const onRegions = () => stepInfo()?.kind === 'regions';
const onClusters = () => stepInfo()?.kind === 'clusters';
const onEmbedding = () => stepInfo()?.kind === 'embedding';
// steps with a map of cells: one set of choices, but any sample can be looked at
const onMap = () => onClusters() || onEmbedding();
const onResults = () => stepInfo()?.kind === 'results';
// steps that list samples, although they have a single item
const listsSamples = () => onMap() || onResults();
const cellMap = () => (onEmbedding() ? embedding : clusters);
const byPercentile = () => stepInfo()?.kind === 'percentiles';
const onContrast = () => stepInfo()?.kind === 'contrast';
const CELL_TYPES = 'Cell types';  // the item after the markers in the gating step
const gatingOn = () => stepInfo()?.kind === 'gates' && stepInfo().gating?.on;
const onTypes = () => gatingOn() && item === CELL_TYPES;
const onGate = () => gatingOn() && item !== CELL_TYPES;
// steps that review markers or channels, on any sample
const perMarker = () => byPercentile() || onContrast() || gatingOn();
const draftKey = (name, inStep = step) => JSON.stringify([inStep, name]);
const running = () => state.job?.status === 'running';

const same = (a, b) => Array.isArray(a) && Array.isArray(b) && JSON.stringify(a) === JSON.stringify(b);
// each sample has its own gate, so its drafts are kept apart
const draftName = (name = item, inSample = sample) => (gatingOn() && name !== CELL_TYPES ? JSON.stringify([name, inSample]) : name);
const savedChoice = () => {
  const saved = itemInfo().cutoffs;
  if (onTypes()) return cellTypes.tidy(saved);
  return onGate() ? (saved[sample] === null ? null : [saved[sample]]) : saved;
};

function isEdited(s, inStep = step) {
  if (gatingOn() && s.name !== CELL_TYPES) {
    return Object.entries(s.cutoffs).some(([name, gate]) => {
      const draft = drafts.get(draftKey(draftName(s.name, name)));
      return !!draft && draft[0] !== gate;
    });
  }
  const draft = drafts.get(draftKey(s.name, inStep));
  return s.edited ||
    (!!draft && !same(draft, onTypes() || s.name === CELL_TYPES ? cellTypes.tidy(s.cutoffs) : s.cutoffs));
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

  const off = stepInfo()?.kind === 'gates' && !gatingOn();
  $('items').closest('section').hidden = off;
  $('items-title').textContent = byPercentile() ? 'Markers, in order' : onContrast() ? 'Channels' : gatingOn() ? 'Markers' : 'Samples';
  const items = listsSamples() ? stepInfo().samples.map(name => ({ name })) : stepInfo()?.items || [];
  $('items').replaceChildren(...items.map(s => {
    if (listsSamples()) {
      const button = element('button', { onclick: () => open(step, item, s.name) }, element('span', { textContent: s.name }));
      if (s.name === sample) button.setAttribute('aria-current', 'true');
      return element('li', {}, button);
    }
    const gates = gatingOn() && s.name !== CELL_TYPES ? Object.values(s.cutoffs) : [];
    const gated = gates.filter(g => g !== null).length;
    const note = isEdited(s) ? 'Not saved' : gated && gated < gates.length ? `${gated} of ${gates.length}`
      : !s.saved ? 'To review' : s.recheck ? 'Check again' : 'Saved';
    const button = element('button', {
      onclick: () => open(step, s.name, sampleFor(s)),
      title: s.recheck ? 'Cutoffs of an earlier marker changed since this one was saved, so it now sees different cells.' : s.name,
    }, element('span', { textContent: s.name }),
    element('small', { textContent: note, className: note === 'Saved' ? '' : 'todo' }));
    if (s.name === item) button.setAttribute('aria-current', 'true');
    return element('li', {}, button);
  }));
  renderActions();
}

function renderActions() {
  const info = stepInfo(), busy = running();
  const left = (info?.items || []).filter(s => !isFinished(s)).length;
  const applying = busy && state.job.kind === 'apply';
  $('apply').disabled = !info || info.status === 'locked' || busy || left > 0;
  $('apply').textContent = applying ? 'Applying…' : info ? `Apply ${info.label.toLowerCase()}` : 'Apply';
  $('apply').classList.toggle('primary', info?.status !== 'done');
  $('apply').title = left ? `${left} still to save` : '';
  if (info?.kind === 'results') $('apply').textContent = applying ? 'Working…' : info.status === 'done' ? 'Make again' : 'Make results';
  if (info?.clustering && !info.clustering.on && !applying) $('apply').textContent = 'Skip cluster check';
  if (info?.gating && !info.gating.on && !applying) $('apply').textContent = 'Skip gating';
  $('save').textContent = onRegions() ? 'Save regions' : onClusters() ? 'Save settings' : onEmbedding() ? 'Save clusters'
    : onContrast() ? 'Save levels' : onTypes() ? 'Save cell types' : onGate() ? 'Save gate' : 'Save cutoffs';
  $('save').disabled = busy || !cells || !(onRegions() ? selection : chosen);
  const ungated = onGate() ? Object.entries(itemInfo().cutoffs).filter(([name, gate]) => gate === null && name !== sample).length : 0;
  $('save-rest').hidden = !ungated;
  $('save-rest').disabled = $('save').disabled;
  $('save-rest').textContent = `Save for ${ungated} more sample${ungated > 1 ? 's' : ''} too`;
  $('undo').disabled = busy || !(onRegions() ? selection?.canUndo : undo.length);
  $('suggest').disabled = !cells || !suggested;
  $('suggest').textContent = byPercentile() ? 'Keep all' : onMap() ? 'Reset' : onContrast() ? 'Automatic' : 'Use suggested';
  $('suggest').title = onMap() ? 'Go back to the starting settings' : byPercentile() ? '' : onContrast() ? 'Fit the levels to this sample' : 'Use what the mixture model suggests';
  for (const [id, name] of [['lower', 'Lower'], ['upper', 'Upper']]) {
    $(id).previousElementSibling.textContent = onClusters()
      ? (id === 'lower' ? 'Keep above, %' : 'Remove below, %') : onContrast() ? (id === 'lower' ? 'Black level' : 'White level') : onGate() ? 'Gate' : `${name} ${byPercentile() ? 'percentile' : 'cutoff'}`;
  }
  $('lower').disabled = $('upper').disabled = !cells;
  $('cluster-size').disabled = !chosen || busy;
  if (onRegions()) renderRegions();
}

// the sample on which to look at a marker or channel first
function sampleFor(s, inStep = step) {
  const { kind, samples } = stepInfo(inStep);
  if (!['percentiles', 'clusters', 'contrast', 'gates', 'embedding', 'results'].includes(kind)) return s.name;
  if (kind === 'contrast') return s.sample;
  const ungated = kind === 'gates' && s.name !== CELL_TYPES && stepInfo(inStep).gating.on &&
    samples.find(name => s.cutoffs[name] === null);
  return ungated || (samples.includes(sample) ? sample : samples[0]);
}

function openStep(name) {
  const { items, samples, kind } = stepInfo(name);
  const firstOpen = (items.find(s => !s.saved) || items[0])?.name || null;
  if (['percentiles', 'clusters', 'contrast', 'gates', 'embedding', 'results'].includes(kind)) {
    const next = items.find(s => s.name === (name === step ? item : firstOpen)) || items[0];
    open(name, next?.name || null, next ? sampleFor(next, name) : samples[0]);
    return;
  }
  const stay = name !== step && items.every(s => s.saved) && items.some(s => s.name === sample);
  const next = stay ? sample : firstOpen;
  open(name, next, next);
}

async function open(newStep, newItem, newSample) {
  const token = ++loading, current = () => token === loading;
  const newImage = sample !== newSample || !viewer.image, newLayers = newImage || step !== newStep;
  const newItemOpened = step !== newStep || item !== newItem;
  const carried = newItemOpened ? null : chosen;  // levels stay when only the sample changes
  [step, item, sample] = [newStep, newItem, newSample];
  cells = chosen = suggested = selection = histogram.data = histogram.gmm = histogram.cutoffs = histogram.areas = histogram.levels = null;
  if (newItemOpened || onGate()) undo = [];
  const pruning = byPercentile(), gate = onGate(), contrast = onContrast(), types = onTypes();
  const off = stepInfo().kind === 'gates' && !gatingOn();
  histogram.single = gate;
  $('facets-section').hidden = !perMarker();
  if (item && (pruning || gate || contrast)) marker = state.markers.includes(item) ? item : '';
  if (types) marker = '';
  const drawing = onRegions();
  const grouping = onMap();
  $('cluster-chart').hidden = !onClusters();
  $('sweep-chart').hidden = $('heatmap').hidden = !onEmbedding();
  $('cluster-size-row').hidden = !grouping;
  $('skip-clusters').hidden = !onClusters();
  $('share-chart').hidden = $('result-heatmap').hidden = !onResults();
  $('colors-title').textContent = 'Colors';
  $('colors-keys').hidden = !onResults();
  for (const id of ['map', 'colors-section', 'cluster-setup', 'sweep', 'turn', 'gallery-pane', 'comparison', 'about-population', 'copy-folder']) $(id).hidden = true;  // until loaded
  $('histogram').hidden = grouping || onResults();
  document.body.classList.remove('clusters', 'embedding', 'results', 'one-sample', 'setup');
  document.body.classList.toggle('regions', drawing);
  document.body.classList.toggle('contrast', contrast);
  document.body.classList.toggle('gates', gate);
  document.body.classList.toggle('types', types);
  $('cell-types').hidden = $('groups-section').hidden = !types;
  $('skip-gating').hidden = !gatingOn();
  $('regions').hidden = !drawing;
  $('plot').hidden = drawing || types;
  $('plot-range').hidden = true;
  regions.reset();
  regions.active = drawing;
  regions.removeInside = state.removeInside;
  viewer.tool = drawing ? regions : null;
  regions.setTool('move');
  applySettings();
  viewer.setPoints(new Float32Array(), new Float64Array(), 0, [0, 1]);
  clusters.here = embedding.here = results.cells = null;
  histogram.draw();
  $('lower').value = $('upper').value = '';
  $('counts').textContent = item && sample ? (contrast ? 'Loading image…' : 'Loading cells…') : pruning ? 'There are no markers to prune, so this step keeps every cell.' : 'No samples are listed in samplesForROISelection, so this step keeps every cell.';
  renderNavigation();
  if (newImage) { viewer.setImage(sample, null); $('scale-bar').hidden = true; }
  if (!item || !sample) { viewer.layers = []; $('images').replaceChildren(); return; }

  const image = !newLayers ? null : (async () => {
    if (newImage) {
      const loaded = await getJSON('image', sample);
      if (!current()) return;
      viewer.setImage(sample, loaded);
    }
    showImageControls(newImage);
    showCounterstain();
  })();
  if (!newLayers && (pruning || gate || contrast || types)) { showMarker(marker); showCounterstain(); }
  if (off || contrast || types) {
    const work = off ? showGatingSetup() : contrast ? openContrast(image, carried, token) : openTypes(token);
    for (const result of await Promise.allSettled([image, work])) {
      if (result.status === 'rejected' && current()) { fail(result.reason); break; }
    }
    return;
  }
  if (grouping || onResults()) {
    const work = onClusters() ? openClusters(token) : onEmbedding() ? openEmbedding(token) : openResults(token);
    for (const result of await Promise.allSettled([image, work])) {
      if (result.status === 'rejected' && current()) { fail(result.reason); break; }
    }
    return;
  }

  const data = Promise.all([
    request(pruning ? url('outliers', item, sample) : gate ? url('gates', 'cells', item, sample) : url('cells', step, sample)).then(r => r.arrayBuffer()),
    drawing || pruning || gate ? null : getJSON('histogram', step, sample),
  ]).then(([buffer, bars]) => {
    if (!current()) return;
    const head = gate ? 8 : 0;  // the suggested gate
    const n = (buffer.byteLength - head) / (pruning || gate ? 20 : 16);
    const values = new Float64Array(buffer, head, n), xy = new Float32Array(buffer, head + n * 8, n * 2);
    if (drawing) {
      cells = { values, valid: n };
      viewer.setPoints(xy, values, n, [-1, 1]);  // one color: values are all 0
      return;
    }
    let valid = n;
    while (valid && Number.isNaN(values[valid - 1])) valid--;
    if (pruning || gate) bars = { counts: [], edges: valid ? [values[0], values[valid - 1]] : [0, 1] };
    const at = q => values[Math.min(Math.floor(q * valid), valid - 1)];
    // extreme cells would otherwise leave all others the same color
    const spread = 2.5 * (at(0.75) - at(0.25));
    let range = [Math.max(at(0.01), bars.edges[0], at(0.25) - spread), Math.min(at(0.99), at(0.75) + spread)];
    if (!(range[1] > range[0])) range = [bars.edges[0], bars.edges[bars.edges.length - 1]];
    cells = { values, valid };
    if (gate) range = [-2, -1];  // all positive cells get the last color, yellow: the marker is green
    // cells without a value are negative, but have no place on the axis
    if (gate) viewer.setPoints(xy.subarray(0, valid * 2), values.subarray(0, valid), valid, range, LOW);
    else viewer.setPoints(xy, values, valid, range, pruning ? LOW : undefined);
    Object.assign(histogram, { data: bars, values, valid, range, view: null, label: stepInfo().axis });
    if (pruning) {  // start from keeping everything, and with every outlier in view
      suggested = [0, 100];
      Object.assign(histogram, { areas: new Float32Array(buffer, n * 16, n), label: `log10 ${item} intensity, against cell area` });
    }
    if (gate) {
      suggested = [new Float64Array(buffer, 0, 1)[0]];
      Object.assign(histogram, { areas: new Float32Array(buffer, head + n * 16, n), label: `${item} intensity (0 to 1), against cell area` });
    }
    setCutoffs(drafts.get(draftKey(draftName())) || savedChoice() || suggested, false);
    if (!pruning && !gate) histogram.focus();
  });

  // the mixture model can take a while on big samples; nothing waits for it
  const model = drawing ? data.then(() => current() && showSelection()) : pruning || gate ? loadFacets() :
    Promise.all([getJSON('gmm', step, sample), data]).then(([fit]) => {
      if (!current()) return;
      suggested = fit.cutoffs;
      histogram.gmm = fit;
      if (!chosen) { setCutoffs(suggested, false); histogram.focus(); }
      else { histogram.draw(); renderActions(); }
      const { items } = stepInfo(), next = items[items.findIndex(s => s.name === item) + 1];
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

// numpy.percentile of the open sample, step by step, so that the browser and
// the pipeline draw the line at exactly the same value
function fromPercentile(p) {
  const { values, valid } = cells;
  if (!valid || valid < values.length) return p ? Infinity : -Infinity;  // NaN: nothing is removed
  const at = (valid - 1) * (p / 100), i = Math.min(Math.floor(at), valid - 1), t = at - i;
  const a = values[i], b = values[Math.min(i + 1, valid - 1)];
  return t >= 0.5 ? b - (b - a) * (1 - t) : a + (b - a) * t;
}

// the percentile that puts lower (0) or upper (1) cutoff next to a value
function toPercentile(value, side) {
  if (cells.valid < 2) return side * 100;
  const rank = side ? countBelow(value, true) - 1 : countBelow(value, false);
  const p = Math.min(Math.max(100 * rank / (cells.valid - 1), 0), 100);
  const rounded = +p.toFixed(3);
  return side ? Math.max(rounded, chosen[0] + 0.001) : Math.min(rounded, chosen[1] - 0.001);
}

function setCutoffs(cutoffs, isEdit = true) {
  if (onClusters()) { setClusters(cutoffs, isEdit); return; }
  if (onEmbedding()) { setSize(cutoffs, isEdit); return; }
  if (onContrast()) { setLevels(cutoffs, isEdit); return; }
  if (onTypes()) { setTypes(cutoffs, isEdit); return; }
  chosen = cutoffs;
  if (isEdit) {
    if (cutoffs) drafts.set(draftKey(draftName()), cutoffs); else drafts.delete(draftKey(draftName()));
  }
  const saved = cutoffs, pruning = byPercentile();
  if (pruning && cutoffs) cutoffs = cutoffs.map(fromPercentile);
  if (onGate()) {
    showGate(cutoffs[0]);
    if (isEdit) renderNavigation(); else renderActions();
    return;
  }
  histogram.cutoffs = cutoffs;
  let first = 0, last = cells.valid;
  // same rule as the pipeline: equal cutoffs mean "keep everything"
  if (cutoffs && (pruning || cutoffs[0] !== cutoffs[1])) {
    first = countBelow(cutoffs[0], false);
    last = Math.max(first, countBelow(cutoffs[1], true));
  }
  viewer.setKept(first, last);
  histogram.draw();
  if (document.activeElement !== $('lower')) $('lower').value = saved ? +saved[0].toFixed(4) : '';
  if (document.activeElement !== $('upper')) $('upper').value = saved ? +saved[1].toFixed(4) : '';
  showCounts(cells.values.length, first + cells.valid - last,
    !cutoffs ? 'Working out suggested cutoffs…'
      : pruning ? `${number(first)} low and ${number(cells.valid - last)} high outliers in ${sample}`
        : cutoffs[0] === cutoffs[1] ? 'Equal cutoffs keep every cell' : '');
  if (pruning) drawFacets();
  if (isEdit) renderNavigation(); else renderActions();
}

function remember() {
  undo.push(chosen);
  if (undo.length > 100) undo.shift();
}
function undoLast() {
  if ($('undo').disabled) return;
  if (onRegions()) editRegions({ action: 'undo' });
  else setCutoffs(undo.pop());
}

for (const [index, id] of ['lower', 'upper'].entries()) {
  $(id).addEventListener('change', () => {
    const value = $(id).valueAsNumber, now = chosen || suggested;
    if (!cells || !now) return;
    const next = [...now];
    if (onClusters()) {  // [size, clean, noisy]; both fields say how much was kept before
      if (Number.isFinite(value)) next[index + 1] = +(index ? 1 - value / 100 : value / 100).toFixed(4);
      if (next.slice(1).every(v => v >= 0 && v <= 1) && next[1] >= +(1 - next[2]).toFixed(4)) {
        say(); remember(); setCutoffs(next);
      } else {
        fail(new Error('Use percentages from 0 to 100. “Keep above” must not be lower than “Remove below”.'));
        setCutoffs(chosen, false);
      }
      return;
    }
    if (Number.isFinite(value)) next[index] = value;
    const problem = onGate() ? false
      : onContrast() ? next[0] >= next[1] && 'The black level must be below the white level.'
      : byPercentile()
      ? !(next[0] >= 0 && next[0] < next[1] && next[1] <= 100) && 'Percentiles must be between 0 and 100, and the lower one must be below the upper one.'
      : next[0] > next[1] && 'The lower cutoff must not exceed the upper cutoff.';
    if (problem) {
      fail(new Error(problem));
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
    if (regions.key(e)) { e.preventDefault(); clearUnfinished(); }
    else if ((e.key === 'Backspace' || e.key === 'Delete') && !$('delete').disabled) {
      e.preventDefault();
      $('delete').click();
    }
  }
});

// Single keys press the visible button or checkbox that names them in
// aria-keyshortcuts, so a key can never do more than a click.
let pointerDown = false, lastInput = '';
for (const type of ['pointerdown', 'pointerup', 'pointercancel']) {
  addEventListener(type, () => { pointerDown = type === 'pointerdown'; lastInput = 'pointer'; }, true);
}
addEventListener('blur', () => { pointerDown = false; });
addEventListener('keydown', () => { lastInput = 'key'; }, true);
const UNFINISHED = 'Finish the region first, or press Esc to discard it.';
function clearUnfinished() {
  if ($('message').textContent === UNFINISHED) say();
}
// or the next key would pick another marker from the list
addEventListener('change', e => { if (e.target.matches('select') && lastInput === 'pointer') e.target.blur(); });

addEventListener('keydown', e => {
  // a held key must not save one sample after another
  if (e.defaultPrevented || e.repeat || e.metaKey || e.ctrlKey || e.altKey || pointerDown || !state) return;
  if (e.target.matches('input[type=text]')) return;  // a name is being typed
  const field = e.target.closest('select, input[type=number], input[type=range]');
  const letter = /^[a-z1-9]$/i.test(e.key);
  if (field && (field.matches('select') || !/^[a-z]$/i.test(e.key))) return;  // digits and arrows belong to the field
  let act = null;
  if (letter) {
    const target = [...document.querySelectorAll(`[aria-keyshortcuts="${e.key.toUpperCase()}"]`)]
      .find(t => t.getClientRects().length && !t.disabled);
    if (target) act = () => { if (field) field.blur(); target.click(); };  // blur commits a typed number
  } else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
    const names = listsSamples() ? stepInfo().samples : (stepInfo()?.items || []).map(s => s.name);
    const next = names[names.indexOf(listsSamples() ? sample : item) + (e.key === 'ArrowUp' ? -1 : 1)];
    if (next) {
      act = () => {
        open(step, listsSamples() ? item : next, listsSamples() ? next : sampleFor(stepInfo().items.find(s => s.name === next)));
        document.querySelector('#items [aria-current]')?.scrollIntoView({ block: 'nearest' });
      };
    }
  } else if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && perMarker()) {
    const { samples } = stepInfo();
    const next = samples[samples.indexOf(sample) + (e.key === 'ArrowLeft' ? -1 : 1)];
    if (next) act = () => open(step, item, next);
  } else if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && onResults() && results.kind) {
    const ids = results.sorted.map(p => p.id), next = ids[ids.indexOf(results.picked) + (e.key === 'ArrowLeft' ? -1 : 1)];
    if (next !== undefined) act = () => { pickPopulation(next); document.querySelector('#legend [aria-pressed=true]')?.scrollIntoView({ block: 'nearest' }); };
  } else if ('+=-'.includes(e.key)) act = () => $(e.key === '-' ? 'zoom-out' : 'zoom-in').click();
  else if (e.key === 'Escape' && onMap() && cellMap().selected) act = () => cellMap().selectCluster(null);
  if (!act) return;
  e.preventDefault();
  if (regions.draft && !/^[fkxo+=-]$/i.test(e.key)) say(UNFINISHED);
  else act();
});

$('save-rest').onclick = () => save(true);
$('cutoffs').addEventListener('submit', e => { e.preventDefault(); save(); });

async function save(rest = false) {
  document.activeElement.blur();  // commit a number still being typed
  if ($('save').disabled) return;
  const [savedStep, savedItem, savedSample, cutoffs] = [step, item, sample, chosen];
  $('save').disabled = true;
  try {
    if (onRegions()) {
      await editRegions({ action: 'save' });
      if (itemInfo()?.edited || !itemInfo()?.saved) return;  // the error is on screen
    } else if (onClusters()) {
      state = await post(['clusters', 'settings'], { size: cutoffs[0], clean: cutoffs[1], noisy: cutoffs[2] });
      if (same(drafts.get(draftKey(savedItem, savedStep)), cutoffs)) drafts.delete(draftKey(savedItem, savedStep));
    } else if (onEmbedding()) {
      state = await post(['embedding', 'settings'], { size: cutoffs[0] });
      if (same(drafts.get(draftKey(savedItem, savedStep)), cutoffs)) drafts.delete(draftKey(savedItem, savedStep));
    } else if (onContrast()) {
      state = await post(['contrast', savedItem], { lower: cutoffs[0], upper: cutoffs[1] });
      if (same(drafts.get(draftKey(savedItem, savedStep)), cutoffs)) drafts.delete(draftKey(savedItem, savedStep));
    } else if (onTypes()) {
      state = await post(['gates', 'classes'], { classes: cutoffs });
      if (same(drafts.get(draftKey(savedItem, savedStep)), cutoffs)) drafts.delete(draftKey(savedItem, savedStep));
    } else if (onGate()) {
      const key = name => draftKey(JSON.stringify([savedItem, name]), savedStep);
      const before = itemInfo().cutoffs;
      state = await post(['gates', 'save', savedItem, savedSample], { gate: cutoffs[0], rest });
      if (same(drafts.get(key(savedSample)), cutoffs)) drafts.delete(key(savedSample));
      if (rest) for (const name in before) if (before[name] === null) drafts.delete(key(name));
    } else {
      state = await post(['cutoffs', savedStep, savedItem], { lower: cutoffs[0], upper: cutoffs[1] });
      const key = draftKey(savedItem, savedStep), draft = drafts.get(key);
      if (same(draft, cutoffs)) drafts.delete(key);
    }
    say(['metaQC', 'clustering'].includes(savedStep) ? 'Saved.' : `Saved ${savedItem}${savedStep === 'gating' && savedItem !== CELL_TYPES && !rest ? ` in ${savedSample}` : ''}.`);
    renderNavigation();
    if (step !== savedStep || item !== savedItem || sample !== savedSample) return;
    const { items } = stepInfo(), here = items.findIndex(s => s.name === item);
    const toGate = onGate() && Object.keys(itemInfo().cutoffs).filter(name => itemInfo().cutoffs[name] === null);
    if (toGate?.length) {  // the next sample of the same marker
      const { samples } = stepInfo();
      open(step, item, toGate.find(name => samples.indexOf(name) > samples.indexOf(sample)) || toGate[0]);
      return;
    }
    const next = [...items.slice(here + 1), ...items.slice(0, here)].find(s => !isFinished(s));
    if (next) open(step, next.name, sampleFor(next));
    else if (stepInfo().status !== 'done') say(`Everything is saved. ${$('apply').textContent} to continue.`);
  } catch (error) {
    fail(error);
    renderActions();
  }
}

// ----------------------------------------------------------------- contrast

let scaling = [0, 1];     // offset and factor from the image's units to those of its tiles
let thumbnails = null;    // { item, samples: [{ name, canvas, pixels, ... }] }
let withCounterstain = false;  // also show it below a marker that is being judged
const itemLayer = () => viewer.layers.find(l => l.name === `channel:${item}`);

// markers are easier to judge without the counterstain on top
function showCounterstain() {
  const base = viewer.layers[0];
  if (onTypes()) base?.show?.(true);
  if ((onContrast() || onGate()) && base?.show) base.show(item === base.label || withCounterstain);
}

async function openContrast(image, carried, token) {
  if (thumbnails?.item !== item) loadThumbnails().catch(fail);
  else markSample();
  const [buffer] = await Promise.all([request(url('contrast', 'pixels', item, sample)).then(r => r.arrayBuffer()), image]);
  if (token !== loading) return;
  const [low, high, offset, factor] = new Float64Array(buffer, 0, 4), values = new Float64Array(buffer, 32);
  scaling = [offset, factor];
  cells = { values, valid: values.length };
  Object.assign(histogram, {
    data: { counts: [], edges: [values[0], values[values.length - 1]] }, values, valid: values.length,
    range: [0, 1], view: null, levels: itemLayer().color, label: `${item} brightness of pixels in ${sample}`,
  });
  suggested = tidyLevels([low, high]);
  setLevels(drafts.get(draftKey(item)) || itemInfo().cutoffs || carried || suggested, false);
  zoomToLevels();
}

function zoomToLevels() {
  const [from, to] = histogram.full, end = Math.max(chosen[1], suggested[1]) * 1.15;
  histogram.setView([from, Math.min(end, to)]);
}

const tidyLevels = ([low, high]) => (scaling[1] === 1
  ? [Math.round(low), Math.max(Math.round(high), Math.round(low) + 1)] : [low, high > low ? high : low + 1 / scaling[1]]);

function setLevels(levels, isEdit) {
  chosen = tidyLevels(levels);
  if (isEdit) drafts.set(draftKey(item), chosen);
  histogram.cutoffs = chosen;
  histogram.draw();
  const layer = itemLayer();
  if (layer) {
    layer.contrast = chosen.map(v => (v - scaling[0]) * scaling[1]);
    layer.showLevels?.();
    for (const row of layer.rows || []) row.hidden = true;  // the plot has these controls
    viewer.draw();
  }
  chosen.forEach((v, i) => { const input = $(i ? 'upper' : 'lower'); if (document.activeElement !== input) input.value = +v.toPrecision(6); });
  const share = n => `${+(100 * n / (cells.valid || 1)).toPrecision(2)}%`;
  $('counts').replaceChildren(`${share(cells.valid - countBelow(chosen[1], false))} of pixels fully bright`,
    element('small', { textContent: `${share(countBelow(chosen[0], true))} fully black in ${sample}` }));
  drawThumbnails();
  if (isEdit) renderNavigation(); else renderActions();
}

async function loadThumbnails() {
  const mine = thumbnails = { item, samples: [] };
  $('facets').replaceChildren(...stepInfo().samples.map(name => {
    const canvas = element('canvas', { className: 'thumbnail', width: 1, height: 1 });
    mine.samples.push({ name, canvas });
    return element('button', { onclick: () => open(step, item, name) }, name, canvas);
  }));
  markSample();
  await Promise.all(mine.samples.map(async plot => {
    const buffer = await (await request(url('contrast', 'thumbnail', mine.item, plot.name))).arrayBuffer();
    const [height, width, offset, factor] = new Float64Array(buffer, 0, 4);
    Object.assign(plot, { offset, factor, pixels: new Uint16Array(buffer, 32) });
    Object.assign(plot.canvas, { width, height });
    if (thumbnails === mine) drawThumbnails([plot]);
  }));
}

function markSample() {
  for (const button of $('facets').children) button.toggleAttribute('aria-current', button.firstChild.textContent === sample);
}

function drawThumbnails(plots = thumbnails?.samples || []) {
  if (!onContrast() || !chosen || thumbnails?.item !== item) return;
  const color = (item === viewer.layers[0]?.label ? [1, 1, 1] : [0.2, 1, 0.3]).map(v => v * 255);
  for (const { canvas, pixels, offset, factor } of plots) {
    if (!pixels) continue;
    const [low, high] = chosen.map(v => (v - offset) * factor);
    const image = new ImageData(canvas.width, canvas.height), { data } = image;
    for (let i = 0; i < pixels.length; i++) {
      const v = Math.min(Math.max((pixels[i] - low) / (high - low), 0), 1);
      data[i * 4] = color[0] * v; data[i * 4 + 1] = color[1] * v; data[i * 4 + 2] = color[2] * v; data[i * 4 + 3] = 255;
    }
    canvas.getContext('2d').putImageData(image, 0, 0);
  }
}

// ------------------------------------------------------------------- gating

function showGate(gate) {
  histogram.cutoffs = [gate, Infinity];
  const first = countBelow(gate, true);  // positive cells are above the gate, not at it
  viewer.setKept(first, cells.valid);
  histogram.draw();
  if (document.activeElement !== $('lower')) $('lower').value = +gate.toFixed(4);
  const total = cells.values.length, positive = cells.valid - first;
  $('counts').replaceChildren(`${number(positive)} of ${number(total)} cells positive`,
    element('small', { textContent: `${(100 * positive / (total || 1)).toFixed(1)}% in ${sample}` }));
  drawFacets();
}

const cellTypes = new CellTypes($('cell-types'), { onChange: types => { say(); remember(); setCutoffs(types); } });
let patterns = null;  // number of the marker pattern of each cell on display
let typeRequest = 0;

async function openTypes(token) {
  thumbnails = facets = null;
  $('facets').replaceChildren(...stepInfo().samples.map(name =>
    element('button', { onclick: () => open(step, item, name) }, name)));
  markSample();
  cellTypes.markers = state.markers;
  cellTypes.preview = null;
  $('groups').replaceChildren();
  patterns = null;
  const { gating, items } = stepInfo();
  if (items.some(s => s.name !== CELL_TYPES && !s.saved)) {
    $('cell-types').replaceChildren(element('p', { textContent: 'Save a gate for every marker and sample first. Cell types are made of positive and negative markers.' }));
    $('counts').textContent = '';
    return;
  }
  if (gating.problem && !drafts.has(draftKey(item))) fail(new Error(gating.problem));
  const buffer = await (await request(url('gates', 'patterns', sample))).arrayBuffer();
  if (token !== loading) return;
  const n = buffer.byteLength / 12;
  patterns = new Uint32Array(buffer, 0, n);
  viewer.setPoints(new Float32Array(buffer, n * 4, n * 2), new Float64Array(n), n, [0, 1]);
  cells = { values: [], valid: 0 };
  await setTypes(drafts.get(draftKey(item)) || savedChoice(), false);
}

async function setTypes(types, isEdit) {
  chosen = types;
  if (isEdit) drafts.set(draftKey(item), types);
  cellTypes.show(types);
  if (isEdit) renderNavigation(); else renderActions();
  const mine = ++typeRequest, token = loading;
  // a type without any mark would claim every cell
  const used = types.map((type, i) => i).filter(i => types[i].definition.length || types[i].subsets.length);
  let preview;
  try {
    preview = await post(['gates', 'preview'], { classes: used.map(i => types[i]) });
  } catch (error) {
    if (mine === typeRequest && token === loading) fail(error);
    return;
  }
  if (mine !== typeRequest || token !== loading) return;
  for (const type of preview.types) type.base = used[type.base];
  cellTypes.setPreview(preview);
  paintTypes();
  const typed = preview.cells - preview.unclassified, clash = preview.conflicts[0];
  $('counts').replaceChildren(`${(100 * typed / (preview.cells || 1)).toFixed(1)}% of cells have a type`,
    clash ? element('small', { className: 'error', textContent: `${number(clash.cells)} cells fit both ${clash.first} and ${clash.second}. Make them differ in a marker.` })
      : element('small', { textContent: `${number(preview.unclassified)} of ${number(preview.cells)} do not` }));
  $('groups').replaceChildren(...preview.largest.map(group => element('li', {}, element('button', {
    title: 'Add a cell type with this pattern', onclick: () => cellTypes.add(group.positive),
  }, element('span', { textContent: group.positive.map(m => `${m}+`).join(' ') || 'All negative' }),
  element('small', { textContent: `${(100 * group.cells / preview.cells).toFixed(1)}%` })))));
}

function paintTypes() {
  const { preview } = cellTypes;
  if (!onTypes() || !patterns || !preview) return;
  const colors = new Uint8Array(patterns.length * 4), shown = new Uint8Array(patterns.length);
  for (let i = 0; i < patterns.length; i++) {
    const type = preview.patterns[patterns[i]];
    colors.set(type < 0 ? OTHER : typeColor(preview.types[type].base), i * 4);
    shown[i] = type < 0 ? viewer.style.removed : viewer.style.kept;
  }
  viewer.setColors(colors);
  viewer.setPicked(shown, true);
}

function showGatingSetup() {
  const { inConfig } = stepInfo().gating;
  $('counts').textContent = '';
  showSetup(['Give cells a type',
    'This optional step sets a gate for every marker: cells above it are positive. Cell types are then combinations of positive and negative markers.',
    inConfig ? 'You chose to skip it.' : 'It is turned off in your config file (gating). Turning it on here does not change that file.'],
  setupButton('Turn on', async () => {
    try {
      state = await post(['gates', 'switch'], { on: true });
      openStep(step);
    } catch (error) { fail(error); }
  }, 'primary'));
}
$('skip-gating').onclick = async () => {
  try {
    state = await post(['gates', 'switch'], { on: false });
    openStep(step);
  } catch (error) { fail(error); }
};

const setupButton = (textContent, onclick, className = '') => element('button', { textContent, onclick, className, disabled: running() });
function showSetup([title, ...lines], ...buttons) {
  $('cluster-setup').hidden = false;
  document.body.classList.add('setup');
  $('cluster-setup').replaceChildren(element('h2', { textContent: title }),
    ...lines.map(t => element('p', { textContent: t })), ...(buttons.length ? [element('div', {}, ...buttons)] : []));
}

// ------------------------------------------------------------- cluster check

const mapViewer = new Viewer($('map-view'), { onView: () => {}, onTileError: () => {} });
const clusters = new Clusters({
  map: mapViewer, overlay: $('map-overlay'), chart: $('cluster-chart'), tissue: viewer,
  onStart: () => remember(),
  onCutoffs: ([clean, noisy]) => setCutoffs([chosen[0], clean, noisy]),
  onSelect: () => renderColors(),
});
let mapFor = '';         // step and version of the cells that are on the map
let labelsFor = null;    // the cluster size that they were clustered with
let clusterRequest = 0;

const usualSize = cells => Math.round(Math.max(5, Math.min(200, cells / 50, 2e8 / cells)));

// put the step's cells on the map; false if another step was opened meanwhile
async function loadMap(version, token) {
  const at = stepInfo().kind, map = cellMap(), key = `${at} ${version}`;
  const show = () => {
    document.body.classList.add(at);
    $('map').hidden = $('colors-section').hidden = false;
  };
  $('counts').textContent = 'Loading cells…';
  if (mapFor !== key) {
    const [about, buffer] = await Promise.all([
      getJSON(at, 'info'), request(url(at, 'cells')).then(r => r.arrayBuffer()),
    ]);
    if (token !== loading) return false;
    show();
    map.load(about, buffer, Object.fromEntries(state.steps.map(s => [s.name, s.label])));
    [mapFor, labelsFor] = [key, null];
    request(url(at, 'markers')).then(r => r.arrayBuffer()).then(markers => {
      if (mapFor === key) map.setMarkers(markers);
    }).catch(fail);
  }
  show();
  map.showSample(sample);
  return true;
}

async function openClusters(token) {
  const info = stepInfo().clustering;
  if (!info.on || info.nothing || !info.version) { showClusterSetup(info); return; }
  if (!await loadMap(info.version, token)) return;
  suggested = [usualSize(clusters.info.cells), 1, 1];
  setCutoffs(drafts.get(draftKey(item)) || itemInfo().cutoffs || suggested, false);
}

function showClusterSetup(info) {
  const task = (action, body) => async () => {
    try {
      state = await post(['clusters', action], body);
      if (action === 'start') { renderNavigation(); await followJob(); }
      if (step === 'metaQC') open(step, item, sample);
    } catch (error) {
      fail(error);
      renderNavigation();
    }
  };
  $('counts').textContent = '';
  viewer.setPoints(new Float32Array(), new Float64Array(), 0, [0, 1]);
  if (info.nothing) {
    showSetup(['Nothing to check', 'The earlier steps removed no cells, so none can be restored. Apply this step to continue.']);
  } else if (!info.on) {
    showSetup(['Check the earlier steps by clustering',
      'This optional step groups kept and removed cells by their markers. You can then restore cells that were removed by mistake, and remove kept cells that look like artifacts.',
      info.inConfig ? 'You chose to skip it.' : 'It is turned off in your config file (metaQC). Turning it on here does not change that file.'],
    setupButton('Turn on', task('switch', { on: true }), 'primary'));
  } else {
    showSetup(['Group cells by their markers',
      info.chunks > 1
        ? `You choose the settings on ${number(info.first)} of ${number(info.total)} cells, picked at random. Applying the step uses them for all ${info.chunks} parts of the data.`
        : `All ${number(info.total)} cells, kept and removed, are grouped together.`,
      'This can take from seconds to many minutes, depending on the number of cells.'],
    setupButton('Group cells', task('start'), 'primary'), setupButton('Skip this step', task('switch', { on: false })));
  }
}
$('skip-clusters').onclick = async () => {
  try {
    state = await post(['clusters', 'switch'], { on: false });
    open(step, item, sample);
  } catch (error) { fail(error); }
};

async function setClusters(settings, isEdit) {
  chosen = settings;
  if (isEdit) drafts.set(draftKey(item), settings);
  const [size, clean, noisy] = settings, fields = {
    'cluster-size': size, lower: +(100 * clean).toFixed(2), upper: +(100 - 100 * noisy).toFixed(2),
  };
  for (const [id, value] of Object.entries(fields)) if (document.activeElement !== $(id)) $(id).value = value;
  if (labelsFor !== size) {
    const mine = ++clusterRequest, token = loading;
    cells = null;  // nothing to save until the clusters are on screen
    $('counts').textContent = 'Clustering…';
    renderNavigation();
    try {
      const [labels, names] = await Promise.all([
        request(url('clusters', 'labels', size)).then(r => r.arrayBuffer()), getJSON('clusters', 'names', size),
      ]);
      if (mine !== clusterRequest || token !== loading) return;
      clusters.setLabels(labels, names);
      labelsFor = size;
    } catch (error) {
      if (mine === clusterRequest && token === loading) { $('counts').textContent = ''; fail(error); }
      return;
    }
    setClusters(chosen, false);  // the cutoffs may have moved meanwhile
    return;
  }
  clusterRequest++;
  const [kept, , restored, dropped] = clusters.setCutoffs(clean, noisy);
  const found = clusters.clusters.filter(c => c.id >= 0).length;
  cells = found ? { values: [], valid: 0 } : null;  // the module stops if there are no clusters
  $('counts').replaceChildren(...(found ? [
    `${number(restored)} cells restored, ${number(dropped)} newly removed`,
    element('small', { textContent: `${number(kept + restored)} of ${number(clusters.info.cells)} kept, in ${found} cluster${found > 1 ? 's' : ''}` }),
  ] : ['No clusters found', element('small', { textContent: 'Try a smaller cluster size.' })]));
  renderColors();
  if (isEdit) renderNavigation(); else renderActions();
}

$('cluster-size').addEventListener('change', () => {
  const size = $('cluster-size').valueAsNumber, most = cellMap().info.cells;
  if (!Number.isInteger(size) || size < 2 || size > most) {
    fail(new Error(`The smallest cluster must be a whole number from 2 to ${number(most)}.`));
    $('cluster-size').value = chosen[0];
    return;
  }
  say();
  remember();
  setCutoffs([size, ...chosen.slice(1)]);
});

function renderColors() {
  const map = cellMap(), { modes, colorBy } = map;
  if (!map.info) return;
  $('color-by').replaceChildren(...Object.entries(modes).map(([mode, textContent], i) => {
    const button = element('button', {
      textContent, onclick: () => { map.colorBy = mode; map.paint(); renderColors(); },
    });
    button.setAttribute('aria-pressed', mode === colorBy);
    button.setAttribute('aria-keyshortcuts', i + 1);
    return button;
  }));
  const picked = map.describeSelection();
  const legend = map.legend().map(([name, color, share, cluster]) => {
    const dot = element('span', { className: 'swatch' });
    dot.style.background = color;
    const parts = [dot, element('span', { textContent: name, title: name }), ...(share ? [element('small', { textContent: share })] : [])];
    if (cluster === undefined) return element('li', {}, ...parts);
    const button = element('button', { onclick: () => map.selectCluster(cluster) }, ...parts);
    button.setAttribute('aria-pressed', picked?.cluster === cluster);
    return element('li', {}, button);
  });
  if (colorBy === 'Marker') {
    legend.push(element('li', { textContent: map.info.channels.includes(map.marker)
      ? `${map.marker}: purple is low, yellow is high` : 'Pick a marker under Display' }));
  }
  const at = $('legend').scrollTop;
  $('legend').replaceChildren(...legend);
  $('legend').scrollTop = at;
  $('selection').textContent = !picked ? 'Drag around cells on the map, or click a cluster, to see only those cells in the image.'
    : `${picked.cluster === null ? 'Selection' : picked.cluster < 0 ? 'Unclustered' : `Cluster ${picked.cluster}`}: ${number(picked.size)} cells, ` +
      `${picked.details}. ${number(picked.inSample)} in ${sample}. ` +
      `${picked.names.length ? `High in ${picked.names.join(', ')}. ` : ''}Press Esc to clear.`;
}

// ---------------------------------------------------------------- clustering

const embedding = new Embedding({
  map: mapViewer, overlay: $('map-overlay'), sweep: $('sweep-chart'), heatmap: $('heatmap'), tissue: viewer,
  onSize: size => { say(); remember(); setCutoffs([size]); },
  onSelect: () => renderColors(),
});
const SWEEP_AT_ONCE = 50000;  // cells for which trying other sizes takes seconds
let sweepRun = 0;

async function openEmbedding(token) {
  const info = stepInfo().embedding;
  if (!info.version) { showEmbeddingSetup(info); return; }
  if (!await loadMap(info.version, token)) return;
  $('turn').hidden = embedding.info.dimension !== 3;
  [$('turn-around').value, $('turn-tilt').value] = embedding.angles;
  suggested = [usualSize(embedding.info.cells)];
  await setSize(drafts.get(draftKey(item)) || itemInfo().cutoffs || suggested, false);
  if (token === loading && embedding.info.cells <= SWEEP_AT_ONCE) trySizes();
}

function showEmbeddingSetup(info) {
  $('counts').textContent = '';
  viewer.setPoints(new Float32Array(), new Float64Array(), 0, [0, 1]);
  showSetup(['Group the cells by their markers',
    `First, ${info.algorithm} arranges ${number(info.picked)} cells so that cells with similar levels of ${info.markers === 1 ? 'the marker' : `the ${info.markers} markers`} are close together. Then you choose how small a cluster may be.`,
    ...(info.picked < info.total ? [`Only these cells, picked at random from ${number(info.total)}, are part of the results from here on (fracForEmbedding in your config file).`] : []),
    ...(info.existed ? ['The cells or settings have changed since they were last arranged, so this has to be done again.'] : []),
    'This can take from seconds to many minutes, depending on the number of cells.'],
  setupButton('Arrange cells', async () => {
    try {
      state = await post(['embedding', 'start']);
      renderNavigation();
      await followJob();
      if (step === 'clustering') open(step, item, sample);
    } catch (error) {
      fail(error);
      renderNavigation();
    }
  }, 'primary'));
}

async function setSize([size], isEdit) {
  chosen = [size];
  if (isEdit) drafts.set(draftKey(item), chosen);
  if (document.activeElement !== $('cluster-size')) $('cluster-size').value = size;
  const mine = ++clusterRequest, token = loading;
  if (labelsFor !== size) {
    cells = null;  // nothing to save until the clusters are on screen
    $('counts').textContent = 'Clustering…';
    renderNavigation();
    try {
      const labels = await request(url('embedding', 'labels', size)).then(r => r.arrayBuffer());
      const [summary, result] = await Promise.all([getJSON('embedding', 'summary', size), getJSON('embedding', 'sweep', size)]);
      if (mine !== clusterRequest || token !== loading) return;
      labelsFor = size;
      embedding.setLabels(labels, summary, size);
      embedding.addTried(result);
    } catch (error) {
      if (mine === clusterRequest && token === loading) { $('counts').textContent = ''; fail(error); }
      return;
    }
  }
  const { clusters: found, unclustered } = embedding.tried.get(size);
  cells = found ? { values: [], valid: 0 } : null;
  $('counts').replaceChildren(...(found ? [`${number(found)} clusters`,
    element('small', { textContent: `${(100 * unclustered).toFixed(1)}% of ${number(embedding.info.cells)} cells are in no cluster` }),
  ] : ['No clusters found', element('small', { textContent: 'Try a smaller cluster size.' })]));
  renderColors();
  renderSweep();
  if (isEdit) renderNavigation(); else renderActions();
}

// Sizes spread evenly over the range in which clusters are plausible. Time and
// memory grow with cells times size, so many cells mean smaller sizes.
function sizesToTry() {
  const n = embedding.info.cells, high = Math.max(Math.min(n / 8, 1e8 / n), 20), low = Math.max(5, Math.min(n / 2000, high / 10));
  const round = v => { const unit = 10 ** Math.max(Math.floor(Math.log10(v)) - 1, 0); return Math.round(v / unit) * unit; };
  return [...new Set(Array.from({ length: 14 }, (_, i) => round(low * (high / low) ** (i / 13))))]
    .filter(size => size >= 2 && size <= n && !embedding.tried.has(size));
}

function renderSweep(progress = '') {
  $('sweep').hidden = !progress && !sizesToTry().length;
  $('sweep').disabled = !!progress;
  $('sweep').textContent = progress || 'Try a range of sizes';
}

async function trySizes() {
  const mine = ++sweepRun, token = loading, version = mapFor, left = sizesToTry();
  const current = () => mine === sweepRun && token === loading && version === mapFor;
  try {
    for (const [i, size] of left.entries()) {
      renderSweep(`Trying sizes: ${i + 1} of ${left.length}`);
      const result = await getJSON('embedding', 'sweep', size);
      if (version === mapFor) embedding.addTried(result);
      if (!current()) return;
    }
  } catch (error) {
    if (current()) fail(error);
  }
  if (current()) renderSweep();
}
$('sweep').onclick = trySizes;
for (const id of ['turn-around', 'turn-tilt']) {
  $(id).oninput = () => embedding.turn([$('turn-around').valueAsNumber, $('turn-tilt').valueAsNumber]);
}

// ------------------------------------------------------------------- results

const results = new Results({
  tissue: viewer, overlay: $('overlay'), gallery: $('gallery'), chart: $('share-chart'), heatmap: $('result-heatmap'),
  load: (...names) => request(url('results', 'thumbnails', ...names)).then(r => r.arrayBuffer()),
  onPick: id => pickPopulation(id), onError: fail,
  onSample: async (name, cell) => {
    if (name !== sample) await open(step, item, name);
    if (cell && onResults() && name === sample && results.cells) results.locate(cell);
  },
});
let resultsFor = null;  // version of the results on display

async function openResults(token) {
  if (stepInfo().status !== 'done') { showResultsSetup(); return; }
  const [info, buffer] = await Promise.all([getJSON('results', 'info'), request(url('results', 'cells', sample)).then(r => r.arrayBuffer())]);
  if (token !== loading) return;
  if (!info.kinds.length || info.kinds.every(k => !k.populations.length)) {
    showSetup(['No clusters or cell types', 'No cell is in a cluster or has a cell type, so there is nothing to show.']);
    $('counts').textContent = '';
    return;
  }
  const isNew = resultsFor !== info.version || !results.parts;
  document.body.classList.add('results');
  document.body.classList.toggle('one-sample', info.samples.length < 2);
  for (const id of ['gallery-pane', 'colors-section', 'about-population', 'copy-folder']) $(id).hidden = false;
  $('skip-clusters').hidden = true;
  viewer.tool = results.tool;
  viewer.fit();  // the image has become narrower
  if (isNew) { results.setInfo(info); resultsFor = info.version; }
  results.located = null;
  results.setCells(sample, buffer);
  if (isNew) showPopulation(); else { results.heat.draw(); results.drawChart(); results.markExample(); results.reveal(); renderResults(); }
}

function showResultsSetup() {
  const again = stepInfo().status === 'changed';
  $('counts').textContent = '';
  showSetup([again ? 'Make the results again' : 'Make the results',
    ...(again ? ['The cells or settings have changed since the results were made. Making them again replaces the plots and example cells of the earlier clusters.'] : []),
    'These last steps need no choices. They plot the markers of each cluster and cell type, compare how common each is between groups of samples, and cut out example cells.',
    'This can take from seconds to many minutes, depending on the size of the images and the number of clusters.'],
  setupButton(again ? 'Make them again' : 'Make results', () => $('apply').click(), 'primary'));
}

function pickPopulation(id) {
  if (results.picked === id) return;
  results.picked = id;
  showPopulation();
}

function showPopulation() {
  results.show();
  renderResults();
}

function renderResults() {
  const { info, kind, picked } = results;
  $('population-kinds').replaceChildren(...info.kinds.map((k, i) => {
    const button = element('button', { textContent: `${k.label}s`, disabled: !k.populations.length, onclick: () => {
      if (k !== results.kind) { results.setKind(k.key); showPopulation(); }
    } });
    button.setAttribute('aria-pressed', k === kind);
    button.setAttribute('aria-keyshortcuts', i + 1);
    return button;
  }));
  $('colors-title').textContent = `${kind.label}s`;
  const at = $('legend').scrollTop;
  $('legend').replaceChildren(...results.legend().map(([name, color, share, id]) => {
    const dot = element('span', { className: 'swatch' });
    dot.style.background = color;
    const button = element('button', { onclick: () => pickPopulation(id) }, dot, element('span', { textContent: name, title: name }), element('small', { textContent: share }));
    button.setAttribute('aria-pressed', id === picked);
    return element('li', {}, button);
  }));
  $('legend').scrollTop = at;
  $('selection').textContent = 'You can also click a cell in the image.';
  const { comparisons } = kind;
  $('comparison').hidden = comparisons.length < 2;
  $('comparison').replaceChildren(...comparisons.map((c, i) => element('option', { value: i, textContent: `${c.test} and ${c.control}` })));
  $('comparison').value = results.test;
  const size = results.sizeOf(picked), here = results.population().counts[sample] || 0;
  $('counts').replaceChildren(results.nameOf(picked), element('small', { textContent: `${number(size)} cells, ${number(here)} in ${sample}` }));
  $('about-population').textContent = `${results.isCluster ? `Highest in ${results.population().names.join(', ')}. ` : ''}${results.compared()}`;
}
$('comparison').onchange = () => { results.test = +$('comparison').value; results.drawChart(); renderResults(); };
$('copy-folder').onclick = async () => {
  try { await navigator.clipboard.writeText(results.info.folder); say(`Copied ${results.info.folder}`); } catch (error) { fail(error); }
};

// ------------------------------------------------------------------ outliers

let facets = null;  // small plots of the open marker, one per sample

async function loadFacets() {
  const token = loading;
  thumbnails = null;
  if (facets?.step !== step || facets.item !== item) { facets = null; $('facets').replaceChildren(); }
  // earlier markers' cutoffs may have changed, so always ask again
  const loaded = await (onGate() ? getJSON('gates', 'facets', item) : getJSON('facets', item));
  if (token !== loading) return;
  facets = { step, item, ...loaded };
  $('facets').replaceChildren(...facets.samples.map(plot => {
    const { columns } = facets, rows = plot.density.length / columns;
    plot.canvas = element('canvas', { width: columns * 2, height: rows * 2 });
    const button = element('button', { onclick: () => open(step, item, plot.name) }, plot.name, plot.canvas);
    if (plot.name === sample) button.setAttribute('aria-current', 'true');
    return button;
  }));
  drawFacets();
}

// one percentile falls at a different intensity in every sample
function drawFacets() {
  if (!facets || facets.item !== item || !chosen) return;
  const { columns, range: [low, high] } = facets;
  for (const { name, canvas, density, quantiles } of facets.samples) {
    const c = canvas.getContext('2d'), rows = density.length / columns;
    const gate = !onGate() ? null : name === sample ? chosen[0]
      : (drafts.get(draftKey(draftName(item, name))) || [itemInfo().cutoffs[name]])[0];
    const lines = onGate() ? (gate === null ? [] : [(gate - low) / (high - low) * canvas.width]) : chosen.map(p => {
      const at = p / 100 * (quantiles.length - 1), i = Math.min(Math.floor(at), quantiles.length - 2);
      return (quantiles[i] + (quantiles[i + 1] - quantiles[i]) * (at - i) - low) / (high - low) * canvas.width;
    });
    c.clearRect(0, 0, canvas.width, canvas.height);
    density.forEach((shade, i) => {
      if (!shade) return;
      c.fillStyle = `rgba(200, 212, 224, ${0.3 + 0.7 * shade / 100})`;
      c.fillRect(i % columns * 2, (rows - 1 - Math.floor(i / columns)) * 2, 2, 2);
    });
    lines.forEach((x, i) => {
      c.fillStyle = i ? '#ff8a7a' : '#6db3ff';
      c.fillRect(Math.min(Math.max(x - 0.5, 0), canvas.width - 1), 0, 1, canvas.height);
    });
  }
}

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
  const started = Date.now();
  while (running()) {
    const seconds = Math.round((Date.now() - started) / 1000);
    const waited = seconds < 5 ? '' : ` ${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
    if (state.job.kind === 'cluster') say((state.job.note || 'Preparing cells…') + waited);
    if (state.job.kind === 'apply') say((state.job.note || 'Filtering cells and writing the checkpoint…') + (state.job.step === 'curateThumbnails' ? waited : ''));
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
  if (job.kind === 'cluster') {
    if (job.status === 'error') throw new Error(`The cells were not grouped. ${job.message}`);
    say();
    return;
  }
  if (job.status === 'error') throw new Error(`${stepInfo(job.step).label} was not applied. ${job.message}`);
  if (job.step === 'curateThumbnails') {
    say('Results made. This was the last step.');
    if (step === job.step) open(step, item, sample);
    return;
  }
  const summary = job.step === 'setContrast' ? 'Contrast applied. The next steps show images with these levels.'
    : job.skipped ? 'Gating skipped.'
    : 'clusters' in job ? `Clustering applied: ${number(job.clusters)} clusters in ${number(job.after)} cells.`
    : 'classified' in job ? `Gating applied: ${(100 * job.classified).toFixed(1)}% of ${number(job.after)} cells have a type.`
    : 'restored' in job
    ? `Cluster check applied: ${number(job.restored)} cells restored, ${number(job.dropped)} removed, ${number(job.after)} left.`
    : `${stepInfo(job.step).label} applied: ${number(job.after)} of ${number(job.before)} cells kept.`;
  const next = state.steps[state.steps.findIndex(s => s.name === job.step) + 1];
  if (job.warning) throw new Error(`${summary} ${job.warning}`);
  if (next) {
    say(summary, element('button', {
      textContent: `Open ${next.label.toLowerCase()}`, onclick: () => { say(); openStep(next.name); },
    }));
  } else say(summary);
}

// ------------------------------------------------------------------- display

const settings = {
  'show-kept': true, 'show-removed': true, 'point-size': 4, 'point-opacity': 0.7, 'show-outlines': false,
  // where kept cells would hide the tissue that is being judged
  'show-kept-regions': false, 'show-kept-percentiles': false, 'show-kept-clusters': true, 'show-kept-embedding': true, 'show-removed-embedding': true,
  'show-kept-gates': true, 'show-removed-gates': false, 'show-kept-types': true, 'show-removed-types': true, 'show-kept-results': true, 'show-removed-results': false,
};
try { Object.assign(settings, JSON.parse(localStorage.cylinter || '{}')); } catch { /* use defaults */ }
const settingName = id => (state && gatingOn() && (id === 'show-kept' || id === 'show-removed')
  ? `${id}-${onTypes() ? 'types' : 'gates'}` : id === 'show-kept' && state && (onRegions() || byPercentile() || listsSamples())
  ? `show-kept-${stepInfo().kind}` : id === 'show-removed' && state && (onEmbedding() || onResults()) ? `show-removed-${stepInfo().kind}` : id);

function applySettings() {
  $('show-kept').checked = settings[settingName('show-kept')];
  $('show-removed').checked = settings[settingName('show-removed')];
  const gating = state && gatingOn();
  $('kept-label').textContent = !gating ? (state && onEmbedding() ? 'Cells in a cluster' : 'Kept cells') : onTypes() ? 'Cells with a type' : 'Positive cells';
  $('removed-label').textContent = !gating ? (state && onEmbedding() ? 'Cells in no cluster' : 'Removed cells') : onTypes() ? 'Other cells' : 'Negative cells';
  if (state && onResults()) { $('kept-label').textContent = 'Selected cells'; $('removed-label').textContent = 'Other cells'; }
  Object.assign(viewer.style, {
    kept: $('show-kept').checked, removed: $('show-removed').checked,
    pointSize: settings['point-size'], pointOpacity: settings['point-opacity'],
  });
  const outlines = viewer.layers.find(l => l.name === 'outlines');
  if (outlines) { outlines.visible = settings['show-outlines']; loadLayer(outlines); }
  if (state) paintTypes();
  if (state && onResults()) {
    results.shown = { kept: viewer.style.kept, removed: viewer.style.removed };
    results.paintTissue();
  }
  if (state && onMap()) {
    cellMap().shown = { kept: viewer.style.kept, removed: viewer.style.removed };
    if (!$('map').hidden) cellMap().paintTissue();
  }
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
    layer.rows = [element('label', { className: 'slide' }, 'Black level ', black),
      element('label', { className: 'slide' }, 'White level ', white)];
    return layer.rows;
  };
  const swatch = layer => {
    const dot = element('span', { className: 'swatch' });
    dot.style.background = `rgb(${layer.color.map(v => v * 255)})`;
    return dot;
  };

  const rows = base.flatMap(layer => {
    const box = element('input', { type: 'checkbox', checked: true });
    box.oninput = () => { layer.visible = box.checked; layer.showLevels(); loadLayer(layer); viewer.draw(); };
    box.onchange = () => { if ((onContrast() && item !== layer.label) || onGate()) withCounterstain = box.checked; };
    layer.show = on => { box.checked = on; for (const row of layer.rows) row.hidden = !on; box.oninput(); };
    return [element('label', { className: 'check' }, box, layer.label, swatch(layer)), ...levels(layer)];
  });
  const select = element('select', { id: 'marker' },
    element('option', { value: '', textContent: 'None' }),
    ...state.markers.map(m => element('option', { value: m, textContent: m })));
  select.value = marker;
  const extraLevels = levels(extra);
  select.onchange = () => {
    marker = clusters.marker = embedding.marker = select.value;
    if (onMap() && !$('map').hidden) { if (cellMap().colorBy === 'Marker') cellMap().paint(); renderColors(); }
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
$('fit').onclick = () => { viewer.fit(); if (onMap()) mapViewer.fit(); };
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
