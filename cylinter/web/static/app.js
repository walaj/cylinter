import { Histogram } from './histogram.js';
import { Viewer } from './viewer.js';

const $ = id => document.getElementById(id);
const number = n => n.toLocaleString();
const url = (...parts) => '/api/' + parts.map(encodeURIComponent).join('/');

let state = null;          // server state: steps, samples, saved cutoffs
let step = null, sample = null;
let cells = null;          // { values, valid } of the open sample, sorted by value
let suggested = null;
let loading = 0;           // identifies the newest open() call
let shownImage = null;
const drafts = new Map();  // unsaved cutoffs, by step and sample
let undo = [];

const viewer = new Viewer($('view'), { onView: showScale, onTileError: fail });
const histogram = new Histogram($('histogram'), {
  onStart: () => remember(),
  onChange: cutoffs => setCutoffs(cutoffs),
});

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

// ---------------------------------------------------------------- navigation

const stepInfo = (name = step) => state.steps.find(s => s.name === name);
const sampleInfo = () => stepInfo()?.samples.find(s => s.name === sample);
const draftKey = (name, inStep = step) => JSON.stringify([inStep, name]);
const running = () => state.job?.status === 'running';

function isEdited(name, saved, inStep = step) {
  const draft = drafts.get(draftKey(name, inStep));
  return !!draft && !(saved && draft[0] === saved[0] && draft[1] === saved[1]);
}

function renderNavigation() {
  const notes = { locked: 'Not ready', open: 'In progress', done: 'Applied', changed: 'Needs applying again' };
  $('steps').replaceChildren(...state.steps.map(s => {
    const button = document.createElement('button');
    const note = document.createElement('small');
    note.textContent = notes[s.status];
    button.append(s.label, note);
    button.disabled = s.status === 'locked';
    button.title = s.reason || '';
    if (s.name === step) button.setAttribute('aria-current', 'step');
    button.onclick = () => openStep(s.name);
    return button;
  }));

  const info = stepInfo();
  $('samples').replaceChildren(...(info?.samples || []).map(s => {
    const item = document.createElement('li'), button = document.createElement('button');
    const name = document.createElement('span'), note = document.createElement('small');
    const edited = isEdited(s.name, s.cutoffs);
    name.textContent = name.title = s.name;
    note.textContent = edited ? 'Not saved' : s.cutoffs ? 'Saved' : 'To review';
    note.className = edited || !s.cutoffs ? 'todo' : '';
    if (s.name === sample) button.setAttribute('aria-current', 'true');
    button.append(name, note);
    button.onclick = () => open(step, s.name);
    item.append(button);
    return item;
  }));
  renderActions();
}

function renderActions() {
  const info = stepInfo(), busy = running();
  const left = (info?.samples || []).filter(s => !s.cutoffs || isEdited(s.name, s.cutoffs)).length;
  $('apply').disabled = !info || info.status === 'locked' || busy || left > 0;
  $('apply').textContent = busy ? 'Applying…' : info ? `Apply ${info.label.toLowerCase()}` : 'Apply filter';
  $('apply').classList.toggle('primary', info?.status !== 'done');
  $('apply').title = left ? `${left} sample${left > 1 ? 's' : ''} still to save` : '';
  const cutoffs = histogram.cutoffs;
  $('save').disabled = busy || !cells || !cutoffs;
  $('undo').disabled = !undo.length;
  $('suggest').disabled = !cells || !suggested;
  $('lower').disabled = $('upper').disabled = !cells;
}

function openStep(name) {
  const samples = stepInfo(name).samples;
  const next = samples.find(s => s.name === sample) && name !== step && samples.every(s => s.cutoffs)
    ? sample : (samples.find(s => !s.cutoffs) || samples[0])?.name;
  if (next) open(name, next);
}

async function open(newStep, newSample) {
  const token = ++loading;
  [step, sample] = [newStep, newSample];
  cells = suggested = histogram.data = histogram.gmm = histogram.cutoffs = null;
  undo = [];
  viewer.setPoints(new Float32Array(), new Float64Array(), 0, [0, 1]);
  histogram.draw();
  $('lower').value = $('upper').value = '';
  $('counts').textContent = 'Loading cells…';
  renderNavigation();
  const current = () => token === loading;

  const image = shownImage === sample ? null : getJSON('image', sample).then(loaded => {
    if (!current()) return;
    shownImage = sample;
    viewer.setImage(sample, loaded);
    showImageControls(loaded);
  });
  if (image) { shownImage = null; viewer.setImage(sample, null); $('scale-bar').hidden = true; }

  const data = Promise.all([
    request(url('cells', step, sample)).then(r => r.arrayBuffer()),
    getJSON('histogram', step, sample),
  ]).then(([buffer, bars]) => {
    if (!current()) return;
    const n = buffer.byteLength / 16;
    const values = new Float64Array(buffer, 0, n), xy = new Float32Array(buffer, n * 8);
    let valid = n;
    while (valid && Number.isNaN(values[valid - 1])) valid--;
    const at = q => values[Math.min(Math.floor(q * valid), valid - 1)];
    let range = [Math.max(at(0.01), bars.edges[0]), at(0.99)];
    if (!(range[1] > range[0])) range = [bars.edges[0], bars.edges[bars.edges.length - 1]];
    cells = { values, valid };
    viewer.setPoints(xy, values, valid, range);
    Object.assign(histogram, { data: bars, range, label: stepInfo().axis });
    setCutoffs(drafts.get(draftKey(sample)) || sampleInfo().cutoffs, false);
  });

  // the mixture model can take a while on big samples; nothing waits for it
  const model = Promise.all([getJSON('gmm', step, sample), data]).then(([fit]) => {
    if (!current()) return;
    suggested = fit.cutoffs;
    histogram.gmm = fit;
    if (!histogram.cutoffs) setCutoffs(suggested, false);
    else { histogram.draw(); renderActions(); }
    const samples = stepInfo().samples, next = samples[samples.findIndex(s => s.name === sample) + 1];
    if (next) getJSON('gmm', step, next.name).catch(() => {});  // so it is ready when opened
  });

  for (const result of await Promise.allSettled([image, data, model])) {
    if (result.status === 'rejected' && current()) { fail(result.reason); break; }
  }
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

  const total = cells.values.length, removed = first + cells.valid - last;
  const detail = document.createElement('small');
  detail.textContent = !cutoffs ? 'Working out suggested cutoffs…'
    : cutoffs[0] === cutoffs[1] ? 'Equal cutoffs keep every cell'
    : `${number(removed)} removed (${(100 * removed / total).toFixed(1)}%)`;
  $('counts').replaceChildren(`${number(total - removed)} of ${number(total)} cells kept`, detail);
  if (isEdit) renderNavigation(); else renderActions();
}

function remember() {
  undo.push(histogram.cutoffs);
  if (undo.length > 100) undo.shift();
}
function undoLast() {
  if (undo.length) { const last = undo.pop(); setCutoffs(last); }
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
  if ((e.metaKey || e.ctrlKey) && !e.shiftKey && e.key.toLowerCase() === 'z' && e.target.type !== 'number') {
    e.preventDefault();
    undoLast();
  }
});

$('cutoffs').addEventListener('submit', async e => {
  e.preventDefault();
  document.activeElement.blur();  // commit a number still being typed
  if ($('save').disabled) return;
  const [savedStep, savedSample, cutoffs] = [step, sample, histogram.cutoffs];
  $('save').disabled = true;
  try {
    state = await post(['cutoffs', savedStep, savedSample], { lower: cutoffs[0], upper: cutoffs[1] });
    const key = draftKey(savedSample, savedStep), draft = drafts.get(key);
    if (draft && draft[0] === cutoffs[0] && draft[1] === cutoffs[1]) drafts.delete(key);
    say(`Saved cutoffs for ${savedSample}.`);
    renderNavigation();
    if (step !== savedStep || sample !== savedSample) return;
    const samples = stepInfo().samples, here = samples.findIndex(s => s.name === sample);
    const next = [...samples.slice(here + 1), ...samples.slice(0, here)]
      .find(s => !s.cutoffs || isEdited(s.name, s.cutoffs));
    if (next) open(step, next.name);
    else if (stepInfo().status !== 'done') say('Every sample has saved cutoffs. Apply the filter to continue.');
  } catch (error) {
    fail(error);
    renderActions();
  }
});

// --------------------------------------------------------------------- apply

$('apply').onclick = async () => {
  $('apply').disabled = true;
  try {
    state = await post(['apply', step]);
    say('Filtering cells and writing the checkpoint…');
    renderNavigation();
    await followJob();
  } catch (error) {
    fail(error);
    renderNavigation();
  }
};

async function followJob() {
  while (running()) {
    await new Promise(resolve => setTimeout(resolve, 500));
    state = await getJSON('state');
  }
  renderNavigation();
  const { job } = state;
  if (job.status === 'error') throw new Error(`The filter was not applied. ${job.message}`);
  const summary = `${stepInfo(job.step).label} applied: ${number(job.after)} of ${number(job.before)} cells kept.`;
  const next = state.steps[state.steps.findIndex(s => s.name === job.step) + 1];
  if (next) {
    const button = document.createElement('button');
    button.textContent = `Open ${next.label.toLowerCase()}`;
    button.onclick = () => { say(); openStep(next.name); };
    say(summary, button);
  } else {
    const code = document.createElement('code');
    code.textContent = `cylinter --module cycleCorrelation '${state.config.replaceAll("'", "'\\''")}'`;
    say(`${summary} Continue in the terminal: `, code);
  }
}

// ------------------------------------------------------------------- display

const settings = {
  'show-kept': true, 'show-removed': true, 'point-size': 4, 'point-opacity': 0.7,
  'show-counterstain': true, 'show-outlines': false,
};
try { Object.assign(settings, JSON.parse(localStorage.cylinter || '{}')); } catch { /* use defaults */ }

function applySettings() {
  Object.assign(viewer.style, {
    kept: settings['show-kept'], removed: settings['show-removed'],
    pointSize: settings['point-size'], pointOpacity: settings['point-opacity'],
    counterstain: settings['show-counterstain'], outlines: settings['show-outlines'],
  });
  viewer.draw();
}
for (const id of Object.keys(settings)) {
  const input = $(id), isCheck = input.type === 'checkbox';
  if (isCheck) input.checked = settings[id]; else input.value = settings[id];
  input.addEventListener('input', () => {
    settings[id] = isCheck ? input.checked : input.valueAsNumber;
    try { localStorage.cylinter = JSON.stringify(settings); } catch { /* not remembered */ }
    applySettings();
  });
}

function showImageControls({ layers }) {
  const [low, high] = layers.counterstain.contrast;
  const most = Math.min(65535, high * 2);
  for (const [id, value] of [['black', low], ['white', high]]) {
    Object.assign($(id), { min: 0, max: most });
    $(id).value = value;
  }
  viewer.contrast = {};
  $('outlines-row').hidden = !layers.outlines;
}
for (const id of ['black', 'white']) {
  $(id).addEventListener('input', () => {
    const black = $('black').valueAsNumber, white = $('white').valueAsNumber;
    if (black >= white) $(id === 'black' ? 'white' : 'black').value = id === 'black' ? black + 1 : white - 1;
    const low = $('black').valueAsNumber;
    viewer.contrast.counterstain = [low, Math.max($('white').valueAsNumber, low + 1)];
    viewer.draw();
  });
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

applySettings();
try {
  state = await getJSON('state');
  $('counterstain-name').textContent = state.counterstain;
  const ready = state.steps.filter(s => s.status !== 'locked');
  const first = ready.find(s => s.status !== 'done') || ready[0];
  if (first) openStep(first.name);
  else { renderNavigation(); $('counts').textContent = ''; say(state.steps[0].reason); }
  if (running()) { say('Filtering cells and writing the checkpoint…'); await followJob(); }
} catch (error) {
  fail(error);
}
