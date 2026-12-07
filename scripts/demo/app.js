const byId = id => document.getElementById(id);
const select = byId('clip');
const player = byId('audio');
const button = byId('run');
const status = byId('status');
let clips = [], running = false, connected = false;
const percent = value => value == null ? '—' : (100 * value).toFixed(2) + '%';
const seconds = value => Number(value).toFixed(3) + ' s';

function node(tag, text) {
  const element = document.createElement(tag);
  if (text != null) element.textContent = text;
  return element;
}

function table(headers, rows) {
  const wrap = node('div');
  wrap.className = 'scroll';
  const grid = node('table');
  const head = grid.createTHead().insertRow();
  headers.forEach(label => head.append(node('th', label)));
  const body = grid.createTBody();
  for (const cells of rows) {
    const row = body.insertRow();
    for (const value of cells) {
      const cell = row.insertCell();
      if (value instanceof HTMLElement) cell.append(value);
      else cell.textContent = value;
    }
  }
  wrap.append(grid);
  return wrap;
}

function seek(time) {
  const anchor = node('button', seconds(time));
  anchor.type = 'button';
  anchor.addEventListener('click', () => {
    player.currentTime = time;
    player.play().catch(() => {});
  });
  return anchor;
}

function eventTracks(result, coverage) {
  const tracks = node('div');
  tracks.className = 'event-tracks';
  const duration = result.clip.seconds;
  const series = [['Ground truth', result.clip.events.flatMap(event => [
    {time: event.start, name: event.name, start: true},
    {time: event.end, name: event.name, start: false}])]];
  for (const [policy, trace] of Object.entries(result.traces || {})) {
    series.push([policy, trace.events.map(event => ({
      time: event.audio_sample / trace.sample_rate_hz, name: event.event, start: event.boundary === 'onset'
    }))]);
  }
  for (const [name, events] of series) {
    const row = node('div');
    row.className = 'event-track';
    row.append(node('strong', name));
    const rail = node('div');
    rail.className = 'event-rail';
    if (coverage) {
      const span = node('div');
      span.className = 'scored-span';
      span.style.left = 100 * coverage[0] / duration + '%';
      span.style.width = 100 * (coverage[1] - coverage[0]) / duration + '%';
      rail.append(span);
    }
    events.forEach(event => {
      const marker = seek(event.time);
      marker.textContent = '';
      marker.className = 'event-marker ' + (event.start ? 'onset' : 'offset');
      marker.style.left = Math.min(100, Math.max(0, 100 * event.time / duration)) + '%';
      marker.title = event.name + ' · ' + (event.start ? 'Onset' : 'Offset') + ' · ' + seconds(event.time);
      marker.setAttribute('aria-label', marker.title);
      rail.append(marker);
    });
    row.append(rail);
    tracks.append(row);
  }
  return tracks;
}

function selectionChanged() {
  const clip = clips[Number(select.value)];
  button.disabled = running || !connected || !select.value || !clip?.eligible;
  if (!clip || !select.value) {
    player.removeAttribute('src');
    byId('audio-meta').textContent = 'No matching recordings.';
    return;
  }
  const source = '/audio/' + clip.id;
  if (player.getAttribute('src') !== source) {
    player.src = source;
    byId('results').hidden = true;
    if (!running) status.textContent = '';
  }
  byId('audio-meta').textContent = clip.seconds.toFixed(3) + ' s · ' +
    (clip.eligible ? 'Nano replays the first 9.584 s' : 'Shorter than 9.584 s. Playback only.');
}

function filterClips() {
  const query = byId('filter').value.trim().toLowerCase();
  const previous = select.value;
  select.replaceChildren(...clips.filter(clip => !query ||
    clip.name.toLowerCase().includes(query) || clip.events.some(e => e.name.toLowerCase().includes(query)))
    .map(clip => new Option(clip.name + (clip.eligible ? '' : ' · playback only'), clip.id)));
  if (Array.from(select.options).some(option => option.value === previous)) select.value = previous;
  selectionChanged();
}

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Request failed');
  return data;
}

function showResults(result) {
  byId('results').hidden = false;
  const comparison = result.summary?.runs || [];
  const valid = result.summary?.accepted_pairs.includes(result.clip.name);
  const referenceTrace = result.traces?.REPORT || result.traces?.['V1.3'];
  const coverage = referenceTrace?.coverage_samples.map(sample => sample / referenceTrace.sample_rate_hz);
  byId('result-info').textContent = result.clip.name + ' · ' + result.link.toUpperCase() +
    (coverage ? ' · Scored window ' + coverage.map(seconds).join(' – ') : '');
  const metrics = byId('metrics');
  metrics.replaceChildren();
  if (comparison.length) {
    metrics.append(table(['Policy', 'Timely boundary F1', 'Mean delay', 'Late frames', 'PCM bytes', 'Verification'],
      comparison.map(run => [run.policy, percent(run.timely_boundary?.micro_f1),
        run.mean_frame_delay_ms == null ? '—' : run.mean_frame_delay_ms.toFixed(1) + ' ms',
        run.late_frames, run.pcm_wire_bytes, run.wire_audit.status === 'pass' && run.status === 'pass' ? 'Pass' : 'Fail'])));
  }
  const delta = result.summary?.v13_minus_report_f1_percentage_points;
  const deltaText = valid && delta != null ? 'V1.3 − REPORT: ' + (delta >= 0 ? '+' : '') +
    delta.toFixed(2) + ' percentage points' : 'No paired F1 difference for this run.';
  const conclusion = node('p', deltaText);
  conclusion.className = 'delta';
  metrics.append(conclusion);
  for (const run of comparison.filter(run => run.wire_audit.status !== 'pass' || run.status !== 'pass')) {
    metrics.append(node('p', run.policy + '  failed verification: ' + (run.wire_audit.error || run.error || 'Incomplete board replay')));
  }
  const timeline = byId('timeline');
  timeline.replaceChildren(eventTracks(result, coverage), node('h3', 'Ground truth'), table(['Sound', 'Onset', 'Offset'],
    result.clip.events.map(event => [event.name, seek(event.start), seek(event.end)])));
  for (const [policy, trace] of Object.entries(result.traces || {})) {
    timeline.append(node('h3', policy));
    if (!trace.events.length) timeline.append(node('p', 'No event boundaries reported.'));
    else timeline.append(table(['Audio time', 'Sound', 'Boundary', 'Report time'],
      trace.events.map(event => [seek(event.audio_sample / trace.sample_rate_hz), event.event,
        event.boundary === 'onset' ? 'Onset' : 'Offset', seconds(event.host_report_ms / 1000)])));
  }
  const actions = result.traces?.['V1.3'];
  const details = byId('decisions');
  details.replaceChildren();
  if (actions) {
    details.append(node('p', 'REPORT ' + (actions.actions.REPORT || 0) + ' · WAIT ' +
      (actions.actions.LOOKAHEAD || 0) + ' · REFINE ' + (actions.actions.REFINE || 0) + ''));
    const rows = table(['Frame', 'Audio time', 'Action', 'Report time'],
      actions.frames.map(frame => [frame.frame, seek(frame.audio_sample / actions.sample_rate_hz),
        ['REPORT', 'WAIT', 'REFINE'][frame.action], seconds(frame.host_report_ms / 1000)]));
    rows.classList.add('decision-scroll');
    details.append(rows);
  }
}

async function monitor(id, clip) {
  while (true) {
    const result = await api('/api/run/' + id);
    if (result.state !== 'running') {
      showResults(result);
      status.textContent = result.error || (result.summary?.accepted_pairs.length ?
        'Paired run complete. Board output verified.' : 'Run ended. See the verification results.');
      return;
    }
    status.textContent = clip.name + ' · ' + result.link.toUpperCase() + ' · ' +
      (result.policy ? 'Running ' + result.policy : 'Loading models');
    await new Promise(resolve => setTimeout(resolve, 1000));
  }
}

function setRunning(value) {
  running = value;
  select.disabled = byId('filter').disabled = byId('link').disabled = value;
  selectionChanged();
}

async function followRun(id) {
  const result = await api('/api/run/' + id);
  byId('filter').value = '';
  filterClips();
  select.value = result.clip.id;
  byId('link').value = result.link;
  setRunning(result.state === 'running');
  try {
    await monitor(id, result.clip);
  } finally {
    setRunning(false);
  }
}

async function run() {
  const clip = clips[Number(select.value)];
  setRunning(true);
  byId('results').hidden = true;
  status.textContent = 'Preparing ' + clip.name;
  try {
    const {id} = await api('/api/run', {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({clip:clip.id, link:byId('link').value})});
    history.replaceState(null, '', '?run=' + id);
    await followRun(id);
  } catch (error) {
    status.textContent = error.message;
  } finally {
    setRunning(false);
  }
}

select.addEventListener('change', () => {
  history.replaceState(null, '', '/');
  selectionChanged();
});
byId('filter').addEventListener('input', filterClips);
button.addEventListener('click', run);
api('/api/catalog').then(async data => {
  clips = data.clips;
  connected = data.connected;
  byId('device').textContent = data.connected ? 'USB port detected: ' + data.port : 'Port not found: ' + data.port + '. Connect the Nano and refresh.';
  byId('firmware').textContent = data.firmware ? 'Dual-link firmware binary: output/batch-ble/zephyr.bin.' : 'See firmware/batch/README.md to build and flash the dual-link firmware.';
  filterClips();
  const requested = new URLSearchParams(location.search).get('run');
  const id = requested || (await api('/api/latest')).id;
  if (id && /^[a-f0-9]{32}$/.test(id)) await followRun(id);
}).catch(error => { status.textContent = error.message; });
