'use strict';

const $ = id => document.getElementById(id);
const finite = Number.isFinite;
// AGI-Coop local LiDAR coordinates have no assumed compass orientation.
let qualityLayer='raw', hideFlagged=false, hideEdges=false;
const mapPoint = p => qualityLayer==='refined' ? p?.refined ?? p :
  qualityLayer==='limited' ? p?.limited ?? p :
  qualityLayer==='raised' ? p?.alternative ?? p : p;
const mapX = p => mapPoint(p)?.local_x_m ?? p?.map_east_m;
const mapY = p => mapPoint(p)?.local_y_m ?? p?.map_north_m;
const mapped = p => finite(mapX(p)) && finite(mapY(p));
const located = p => mapped(p) || (finite(p?.latitude) && finite(p?.longitude))
  || (finite(p?.north_m) && finite(p?.east_m));
const clamp = (v, lo, hi) => Math.max(lo, Math.min(v, hi));
const fixed = (v, d = 2) => finite(v) ? v.toFixed(d) : '—';
const pressed = el => el.getAttribute('aria-pressed') === 'true';
const press = (el, on) => el.setAttribute('aria-pressed', String(on));
const btn = (label, onClick, cls = '') => {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = cls;
  b.textContent = label;
  b.onclick = onClick;
  return b;
};
const names = new Map(Object.entries({
  car: 'Car', truck: 'Truck', van: 'Van', bus: 'Bus', person: 'Person'
}));
const className = key => names.get(key) ?? key;
const lineColors = ['#00816f','#3662bb','#bd651c','#773caa','#b63462','#376318'];
const vivid = ['#55ffbb','#8fcaff','#ffc073','#d2acff','#ff94be','#c4ff70'];

const paths = {
  swap:'M3 8h18l-5-5M21 16H3l5 5',
  download:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  box:'M3 8V3h5m8 0h5v5m0 8v5h-5m-8 0H3v-5M7 8h10v8H7Z',
  bookmark:'M6 3h12v18l-6-4-6 4Z',
  marker:'M19 10c0 5-7 11-7 11S5 15 5 10a7 7 0 1 1 14 0ZM15 10a3 3 0 1 1-6 0 3 3 0 1 1 6 0Z',
  focus:'M3 8V3h5m8 0h5v5m0 8v5h-5m-8 0H3v-5M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0Z',
  prev:'M17 5 7 12l10 7ZM5 5v14',next:'M7 5l10 7-10 7ZM19 5v14',
  play:'M7 4l13 8-13 8Z',pause:'M6 5h3v14H6zm9 0h3v14h-3z',
  gap:'M3 7h4v10H3zM16 7h5v10h-5zM11 5v14',
  filter:'M3 7h4m4 0h10M3 17h10m4 0h4M7 5h4v4H7zM13 15h4v4h-4z',
  reset:'M4 5v5h5M5 10a8 8 0 1 1 0 6',close:'M5 5l14 14M5 19 19 5',
  fit:'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5M7 12h10M12 7v10',
  plus:'M5 12h14M12 5v14', minus:'M5 12h14',
  ellipse:'M4 18c3 4 20-7 16-12S0 13 4 18ZM12 11v2',
  area:'M4 4h2m5 0h2m5 0h2v2m0 5v2m0 5v2h-2m-5 0h-2m-5 0H4v-2m0-5v-2m0-5V4',
  pin:'m15 3 6 6-4 1-3 4-1 4-7-7 4-1 4-3ZM4 20l5-5',
  trash:'M3 6h18M9 6V3h6v3m-9 0 1 15h10l1-15M10 10v7m4-7v7'
};

function setIcon(el, key, label = el.title) {
  const ns = 'http://www.w3.org/2000/svg';
  el.querySelector('svg')?.remove();
  const svg = document.createElementNS(ns, 'svg');
  for (const [k,v] of Object.entries({class:'symbol',viewBox:'0 0 24 24',stroke:'currentColor',
    'aria-hidden':'true','stroke-width':1.8,'stroke-linecap':'round','stroke-linejoin':'round',
    fill:key==='play' || key==='pause'?'currentColor':'none'})) svg.setAttribute(k,v);
  const path = document.createElementNS(ns,'path');
  path.setAttribute('d',paths[key]);
  svg.append(path);
  el.prepend(svg);
  if (label) {
    el.title = label;
    el.setAttribute('aria-label',label);
  }
}
document.querySelectorAll('[data-icon]').forEach(el => setIcon(el, el.dataset.icon));
document.querySelectorAll('[data-close]').forEach(el => el.onclick = () => el.closest('dialog').close());

function clock(t, precise = true) {
  if (!finite(t)) return '—';
  const ms = Math.round(t * 1000);
  const pad = v => String(v).padStart(2, '0');
  const s = pad(Math.floor(ms/60000)) + ':' + pad(Math.floor(ms/1000)%60);
  return precise ? s + '.' + String(ms%1000).padStart(3,'0') : s;
}
let notifyHandle;
function notice(message) {
  $('message').textContent = message;
  $('message').hidden = false;
  clearTimeout(notifyHandle);
  notifyHandle = setTimeout(() => $('message').hidden = true, 3500);
}
async function request(url, options) {
  const r = await fetch(url, options);
  if (!r.ok) throw new Error('Request failed (' + r.status + ')');
  return r.status === 204 ? null : r.json();
}
function canvas(el) {
  const w = el.clientWidth, h = el.clientHeight, ratio = devicePixelRatio || 1;
  const pw = Math.round(ratio*w), ph = Math.round(ratio*h);
  if (el.width !== pw || el.height !== ph) {
    el.width = pw;
    el.height = ph;
  }
  const ctx = el.getContext('2d');
  ctx.setTransform(ratio,0,0,ratio,0,0);
  ctx.clearRect(0,0,w,h);
  ctx.font = '12px "Segoe UI",sans-serif';
  return {ctx,w,h};
}
function xy(el,e) {
  const r = el.getBoundingClientRect();
  return [e.clientX-r.left,e.clientY-r.top];
}
function inArea(p) {
  return !area || (mapped(p) && mapX(p)>=area.left && mapX(p)<=area.right
    && mapY(p)>=area.bottom && mapY(p)<=area.top);
}

let meta, frames, markers, tracks;
let agi = false, review = false, localAxes = false;
let missingPair = null;
let current = null, frameImage = null, chosen = null, area = null;
let visible = [], visibleSet = new Set();
let preview = null;
const inPreview = t => !!preview && t.tracking_id===chosen &&
  t.frame_id>=preview.first && t.frame_id<=preview.last;
const shown = t => visibleSet.has(t) || inPreview(t);
let playing = false, playTimer, loadToken = 0;
const pinned = new Set(), records = new Map(), colorIndex = new Map();
const color = (id, palette = lineColors) => palette[(colorIndex.get(id) ?? 0)%palette.length];
const emphasized = id => id === chosen || pinned.has(id);
const missingReference = obs => !review && (agi || meta.provenance?.kind==='blender_vision') && !obs.evaluation;

// Keep the list of causes in sync with the timeline filters. It also distinguishes
// a measured point outside the rectangle from a frame with no map position.
function filterReason(t) {
  const reasons = [];
  if (hideFlagged && t.review_flag) reasons.push(t.review_flag==='duplicate'?'possible duplicate':'short low-confidence track');
  if (hideEdges && t.edge_clipped) reasons.push('track regularly clipped at image edge');
  if ($('query').value && Number($('query').value)!==t.tracking_id) reasons.push('ID');
  if ($('category').value && $('category').value!==t.class) reasons.push('class');
  if ($('score').value && !(t.confidence >= Number($('score').value)/100)) reasons.push('confidence');
  if ($('from').value && (!finite(t.timestamp) || t.timestamp < Number($('from').value))) reasons.push('start time');
  if ($('to').value && (!finite(t.timestamp) || t.timestamp > Number($('to').value))) reasons.push('end time');
  if (!inArea(t)) reasons.push(mapped(t)?'area':'area (no map point)');
  return reasons.join(', ');
}

function applyFilters(adjust = true) {
  if (adjust) stop();
  preview=null;
  closeComparison();
  visible = [];
  visibleSet = new Set();
  for (const f of frames) {
    for (const t of f.targets) {
      if (filterReason(t)) continue;
      visible.push(t);
      visibleSet.add(t);
    }
  }
  const ids = new Set(visible.map(t=>t.tracking_id).filter(id=>id!=null));
  for (const track of tracks) {
    track.shown = track.items.filter(t => visibleSet.has(t));
  }
  const holdSelected=!$('reviewPanel').hidden && chosen!=null &&
    (!$('query').value || Number($('query').value)===chosen);
  if (!ids.has(chosen) && !holdSelected)
    chosen = tracks.find(t => ids.has(t.tracking_id))?.tracking_id ?? null;
  $('trackCount').textContent = ids.size===tracks.length ? String(ids.size) : ids.size+' / '+tracks.length;
  $('clearArea').hidden = !area;
  $('areaFirst').hidden = !area || !visible.length;
  $('openVisits').hidden = !area;
  $('visitsTab').hidden = !area;
  if (!area && !$('visitsPanel').hidden) tab(false);
  $('filters').textContent = area || [...$('criteria').elements].some(el=>el.value) ? 'Filters •' : 'Filters';
  setIcon($('filters'),'filter');
  buildRows();
  if (!current) return;
  render();
  if (adjust && !holdSelected && visible.length && !current.targets.some(t=>visibleSet.has(t))) seek(visible[0].frame_id);
}

function selectTrack(id, fid) {
  stop();
  preview=null;
  closeComparison();
  if ($('reviewPanel').hidden) tab(false);
  chosen = id;
  if (fid == null && !visibleSet.has(records.get(id)?.byFrame.get(current.frame_id)))
    fid = records.get(id)?.shown[0]?.frame_id;
  if (fid != null && fid !== current.frame_id) seek(fid);
  render();
}
function togglePin(id) {
  if (pinned.has(id)) pinned.delete(id);
  else pinned.add(id);
  render();
}
function nextGap() {
  const gaps = records.get(chosen)?.gaps ?? [];
  const next = gaps.find(([first])=>first>current.frame_id) || gaps[0];
  if (next) jump(next[0]);
}

function frameTitle(fid) {
  if (agi) return 'Clip frame '+fid+' · Source frame '+frames[fid].source_id;
  const first=meta.provenance?.first_frame;
  return first>0 ? 'Clip frame '+fid+' · Source frame '+(first+fid) : 'Source frame '+fid;
}
function render() {
  if (!current) return;
  if (preview && (current.frame_id<preview.first || current.frame_id>preview.last)) preview=null;
  $('endPreview').hidden=!preview;
  if (preview) {
    const t=records.get(chosen).byFrame.get(current.frame_id);
    $('endPreview').textContent='#'+chosen+' · '+className(t.class)+' · Close preview';
  }
  $('time').textContent = clock(current.timestamp);
  $('seek').value = current.frame_id;
  if (document.activeElement!==$('frame')) $('frame').value = current.frame_id;
  $('frame').title = frameTitle(current.frame_id);
  if (agi) {
    $('sourceFrame').textContent='Source '+String(current.source_id).padStart(6,'0');
    if (review && !$('viewMessage').hidden &&
        (chosen!=null || current.frame_id!==Number($('viewMessage').dataset.frame))) {
      $('viewMessage').hidden=true;
    } else if (missingPair && (chosen!=null || current.frame_id!==missingPair.frame)) {
      missingPair=null;
      $('viewMessage').hidden=true;
    }
  }
  drawVideo();
  if (comparing) centerComparison();
  drawMap();
  drawRows();
  inspect();
  renderLogs();
}

// A seek only commits a whole (image, metadata) pair. Slow earlier responses are discarded.
let pending = null;
let playDeadline = 0;
function decodeFrame(fid) {
  const img = new Image();
  img.src = 'api/frame/'+fid;
  // Decoding can finish after a pause. Never publish an unrequested image.
  return img.decode().then(()=>img, ()=>null);
}
async function seek(fid, prepared=null) {
  fid = clamp(Math.round(fid),0,frames.length-1);
  const token = ++loadToken;
  pending = fid;
  if (fid !== current?.frame_id || !frameImage) {
    const img = await (prepared || decodeFrame(fid));
    if (token!==loadToken) return;
    if (!img) {
      stop();
      pending = null;
      if (!current) throw new Error('Could not load the first frame.');
      render();
      notice('Could not load frame '+fid);
      return;
    }
    frameImage = img;
  }
  current = frames[fid];
  pending = null;
  render();
  if (playing) {
    if (fid===frames.length-1) return stop();
    const a = current.timestamp, b = frames[fid+1].timestamp;
    const dt = finite(a) && finite(b) && b > a ? b-a : 1/(meta.fps || 10);
    // Decode exactly one frame ahead while the current exposure is displayed.
    // Do not skip observations or burst through a backlog if the disk is slow.
    const now = performance.now();
    playDeadline = Math.max(playDeadline+1000*dt,now);
    const next = decodeFrame(fid+1);
    playTimer = setTimeout(()=>seek(fid+1,next), Math.max(1,playDeadline-now));
  }
}
function stop() {
  clearTimeout(playTimer);
  playing = false;
  loadToken++;
  pending = null;
  setIcon($('play'),'play','Play (Space)');
}
function jump(fid) {
  stop();
  seek(fid);
}
function play() {
  if (playing) return stop();
  if (!current) return;
  playing = true;
  playDeadline = performance.now();
  setMarker(false);
  setIcon($('play'),'pause','Pause (Space)');
  seek((current.frame_id+1)%frames.length);
}


// Track timelines use source-frame order. A filtered record is distinct from a gap in tracking.
function buildRows() {
  $('rows').replaceChildren();
  for (const t of tracks) {
    const id = t.tracking_id;
    t.row = null;
    if (!t.shown.length) continue;
    const row = document.createElement('div');
    row.className = 'trackRow';
    row.dataset.track = id;
    const pin = btn('',()=>togglePin(id),'icon pin');
    setIcon(pin,'pin','Pin track #'+id);
    const name = btn('',()=>selectTrack(id),'name');
    const dot = document.createElement('i');
    dot.className = 'dot';
    dot.style.setProperty('--color',color(id));
    const label = document.createElement('span');
    label.className = 'kind';
    label.textContent = className(t.class);
    name.append(dot,'#'+id,label);
    name.title = className(t.class)+' #'+id+' · '+t.shown.length+' of '+t.count;
    const strip = document.createElement('canvas');
    strip.tabIndex = 0;
    strip.setAttribute('aria-label','Timeline for track #'+id);
    const index = e => clamp(Math.floor(xy(strip,e)[0]/strip.clientWidth*frames.length),0,frames.length-1);
    strip.onpointermove = e => strip.title = frameTitle(index(e))+' · '+clock(frames[index(e)].timestamp);
    strip.onclick = e => selectTrack(id,index(e));
    strip.onkeydown = e => {
      if (e.key === 'Enter') selectTrack(id);
    };
    row.append(pin,name,strip);
    $('rows').append(row);
    t.row = {row,pin,name,strip};
  }
  if (!$('rows').childElementCount) {
    const p = document.createElement('p');
    p.textContent = tracks.length ? 'No tracks match the filters.' : 'No track IDs in this recording.';
    $('rows').append(p);
  }
  drawRuler();
}
function drawRuler() {
  const ticks = $('ruler').clientWidth < 370 ? 3 : 6;
  $('axis').replaceChildren();
  for (let i=0; i<=Math.min(ticks, frames.length-1); i++) {
    const t = i/Math.min(ticks, frames.length-1) || 0;
    const f = frames[Math.round(t*(frames.length-1))];
    const label = document.createElement('span');
    label.style.left = (100*t)+'%';
    const precise=agi && frames.at(-1).timestamp<ticks*2;
    label.textContent = !finite(f.timestamp) ? '#'+f.frame_id : precise ?
      fixed(f.timestamp,1)+' s' : clock(Math.round(f.timestamp),false);
    $('axis').append(label);
  }
}
let revealedRow;
function drawRows() {
  for (const t of tracks) {
    if (!t.row) continue;
    const {row,pin,name,strip}=t.row;
    const id = t.tracking_id;
    row.classList.toggle('chosen',chosen===id);
    press(name,chosen===id);
    press(pin,pinned.has(id));
    const {ctx,w,h}=canvas(strip);
    const dx = w/frames.length;
    ctx.fillStyle='#e1e7e7';
    ctx.fillRect(0,9,w,h-18);
    ctx.fillStyle='#e0846a';
    for (const [a,b] of t.gaps) ctx.fillRect(a*dx,9,Math.max(1,(b+1-a)*dx),h-18);
    for (const obs of t.shown) {
      const x = obs.frame_id*dx;
      ctx.fillStyle=located(obs) ? color(id) : '#c69145';
      ctx.fillRect(Math.floor(x),9,Math.ceil(x+dx)-Math.floor(x),h-18);
    }
    for (const m of markers) {
      if (m.kind!=='bookmark') continue;
      const b=(m.frame_id+.5)*dx;
      ctx.fillStyle='#bc4b1f';
      ctx.fillRect(b-1.5,3,3,7);
    }
    const cursor = clamp((current.frame_id+.5)*dx,1,w-1);
    ctx.fillStyle='#fff';
    ctx.fillRect(cursor-2,7,4,h-14);
    ctx.fillStyle='#162e36';
    ctx.fillRect(cursor-1,4,2,h-7);
    ctx.beginPath();
    ctx.moveTo(cursor-4,3); ctx.lineTo(cursor+4,3); ctx.lineTo(cursor,8);
    ctx.fill();
    // Keep the selected vehicle in view without moving the page or fighting manual scrolling.
    if (agi && chosen===id && revealedRow!==row) {
      const list=$('rows');
      const top=row.getBoundingClientRect().top-list.getBoundingClientRect().top;
      if (top<0 || top+row.offsetHeight>list.clientHeight)
        list.scrollTop+=top-(list.clientHeight-row.offsetHeight)/2;
      revealedRow=row;
    }
  }
}

function tab(showMarks) {
  showInspector(showMarks?'marks':'details');
}
function showInspector(panel) {
  for (const [name,id] of Object.entries({
    details:'objectTab', marks:'marksTab', reviewPanel:'reviewTab', visitsPanel:'visitsTab'
  })) {
    $(name).hidden=name!==panel;
    press($(id),name===panel);
  }
  if (panel!=='details' && comparing) { closeComparison(); drawMap(); }
  if (current) renderLogs();
}
function metric(label,value,container=$('metrics')) {
  const field = document.createElement('div'), dt=document.createElement('dt'), dd=document.createElement('dd');
  dt.textContent = label;
  dd.textContent = value;
  field.append(dt,dd);
  container.append(field);
}
function pointLabel(o) {
  if (localAxes && mapped(o)) return fixed(mapX(o))+' m, '+fixed(mapY(o))+' m';
  if (finite(o?.latitude) && finite(o?.longitude)) return fixed(o.latitude,6)+', '+fixed(o.longitude,6);
  if (mapped(o)) return fixed(o.map_east_m)+' m E · '+fixed(o.map_north_m)+' m N';
  if (finite(o?.north_m) && finite(o?.east_m)) return fixed(o.east_m)+' m E · '+fixed(o.north_m)+' m N from UAV';
  return '—';
}
function explain(target) {
  const sync = frames[target.frame_id].synchronization;
  if (target.geolocation_error==='missing_camera_pose') return 'Camera pose unavailable.';
  if (target.geolocation_error==='no_ground_intersection') return 'Viewing ray does not reach the ground.';
  if (sync?.status === 'no_telemetry') return 'No telemetry for ground projection.';
  if (sync?.status === 'unavailable' && localAxes) return sync.reason || 'Local calibration unavailable.';
  if (sync?.status === 'unavailable') return 'No synchronised pose. '+(sync.reason || '');
  return target.geolocation_error || 'Position unavailable.';
}
function inspect() {
  const t = records.get(chosen);
  renderProjection(t?.byFrame.get(current.frame_id));
  if (agi) {
    const focus=$('focusTrack'), p=t?.byFrame.get(current.frame_id);
    focus.hidden=!mapped(p) || !visibleSet.has(p) || !!area;
    if (!focus.hidden) {
      focus.textContent=review?'Focus #'+chosen:'#'+chosen+(finite(p.evaluation?.error_m) ?
        ' · '+fixed(p.evaluation.error_m,3)+' m error' : ' · No match');
      setIcon(focus,'focus','Zoom to track #'+chosen+' on the map');
    }
  }
  $('gap').disabled = !t?.gaps.length;
  $('track').hidden = !t;
  $('noSelection').hidden = !!t;
  if (!t) {
    const count = current.targets.filter(o=>o.tracking_id==null && visibleSet.has(o)).length;
    $('noSelection').textContent = count ? 'Observations without an ID in this frame · '+count : 'Select a track in the video, on the map or in the list.';
    return;
  }
  const fid = current.frame_id;
  const obs = t.byFrame.get(fid);
  const dot = document.createElement('i');
  dot.className = 'dot';
  dot.style.setProperty('--color',color(chosen));
  $('selection').replaceChildren(dot,className(obs?.class || t.class)+' #'+chosen);
  $('selection').title = 'IDs are local to this recording';
  $('first').onclick = () => jump(t.first);
  $('last').onclick = () => jump(t.last);
  $('best').title = 'Highest confidence × square root of box area, frame '+t.best_frame;
  $('best').onclick = () => jump(t.best_frame);
  const reason = $('reason');
  reason.replaceChildren();
  const gap = t.gaps.find(([a,b])=>a<=fid && b>=fid);
  reason.title='';
  if (gap) {
    reason.append('Gap · '+gap[0]+'–'+gap[1]+' ');
    if (current.detector_boxes?.length === 0) reason.append('The detector returned no boxes. ');
    reason.append(btn('Before',()=>jump(gap[0]-1)),btn('After',()=>jump(gap[1]+1)));
  } else if (!obs) {
    const dest = fid<t.first ? t.first : t.last;
    reason.append('Track absent from this frame. ',btn('Go to frame '+dest,()=>jump(dest)));
  } else if (!visibleSet.has(obs)) {
    reason.textContent = (inPreview(obs)?'Preview · Hidden by ':'Hidden by ')+filterReason(obs)+'. ';
    if (!inPreview(obs)) reason.append(btn('Preview',()=>previewRange(chosen,fid,fid)));
  } else if (!located(obs)) {
    reason.textContent = explain(obs);
    reason.title = obs.geolocation_error ?? '';
  }
  reason.hidden = !reason.hasChildNodes();
  $('metrics').replaceChildren();
  metric('Frame range',t.first+' – '+t.last);
  metric('Observations shown',t.shown.length+' / '+t.count);
  if (!obs || !shown(obs)) return;
  metric('Detection confidence',finite(obs.confidence) ? fixed(obs.confidence*100,1)+'%' : '—');
  metric(localAxes?'Estimated X, Y':'Coordinates',pointLabel(obs));
  if (review && !$('qualityControls').hidden) {
    if (obs.review_flag) metric('Review flag',obs.review_flag==='duplicate'?'Possible duplicate':'Short low-confidence track');
    if (obs.edge_clipped) metric('Image edge','At least 80% of this track touches the frame edge');
    if (qualityLayer!=='raw' && mapped(obs)) {
      const dist=Math.hypot(mapX(obs)-obs.local_x_m,mapY(obs)-obs.local_y_m);
      metric('Road surface',fixed(obs.local_x_m)+' m, '+fixed(obs.local_y_m)+' m');
      metric('Shift from road',mapPoint(obs)===obs?'Original position only':fixed(dist,3)+' m');
    }
  }
  if (agi && !review) {
    metric('Reference ID',obs.evaluation?.reference_id ?? '—');
    metric('Reference X, Y',pointLabel(obs.evaluation));
  } else if (!localAxes && mapped(obs)) metric('From flight origin · E, N',fixed(obs.map_east_m)+' m, '+fixed(obs.map_north_m)+' m');
  if (meta.mode==='local' && finite(current.synchronization?.max_error_m))
    metric('Max. check point error',fixed(current.synchronization.max_error_m,3)+' m');
  const ellipse=obs.uncertainty?.ellipse95;
  if (ellipse) metric('95% ellipse semi-axes',fixed(ellipse.major_m)+' × '+fixed(ellipse.minor_m)+' m');
  if (!review && finite(obs.evaluation?.error_m)) metric('Position error',fixed(obs.evaluation.error_m,3)+' m');
  else if (missingReference(obs)) metric('Position error','No reference match');
  else if (agi && !review) metric('Position error','Unavailable');
  if (agi && !review && typeof obs.evaluation?.strict==='boolean') {
    const ev=obs.evaluation;
    const reason=ev.detector_match===false?'Detector missed':ev.consistent_id===false?'ID mismatch':
      ev.error_m>2?'Error > 2 m':'No';
    metric('Strict success',ev.strict?'Yes':reason);
    if (finite(ev.iou)) metric('Track overlap (IoU)',fixed(ev.iou,3));
    if (typeof ev.moving==='boolean') metric('Moving reference (≥ 2 m/s)',ev.moving?'Yes':'No');
  }
  if (finite(obs.east_m) && finite(obs.north_m)) metric('Horizontal range to UAV',fixed(Math.hypot(obs.east_m,obs.north_m))+' m');
  metric('Track gaps',t.gaps.length);
}


// Reviewing a hidden interval never changes the selected filters or the stored track.
function previewRange(id, first, last, frame=first) {
  stop();
  closeComparison();
  chosen=id;
  const t=records.get(id);
  preview=t.items.some(o=>o.frame_id>=first && o.frame_id<=last && !visibleSet.has(o))
    ? {first,last} : null;
  seek(frame);
}

function trackEpisodes(t, includeClasses) {
  const events=[];
  // Independent runs allow a missing position and an active filter to overlap.
  function extend(kind, i, reason) {
    const last=tails[kind];
    if (last && last.last===i-1 && last.reason===reason) last.last=i;
    else {
      const run={kind,first:i,last:i,reason};
      events.push(run);
      tails[kind]=run;
    }
  }
  const tails={};
  let prev=null;
  for (const obs of t.items) {
    const i=obs.frame_id;
    if (prev && prev.frame_id+1<i)
      events.push({kind:'gap',first:prev.frame_id+1,last:i-1,reason:'Track gap'});
    else if (prev && includeClasses && prev.class!==obs.class)
      events.push({kind:'class',first:i,last:i,reason:className(prev.class)+' → '+className(obs.class)});
    if (!located(obs)) extend('position',i,explain(obs));
    if (!visibleSet.has(obs)) extend('filter',i,filterReason(obs));
    prev=obs;
  }
  return events;
}

function spanLabel(first,last) {
  return first===last?'Frame '+first:'Frames '+first+'–'+last;
}
function addRow(parent,kind,first,last,title,description) {
  const el=document.createElement('article');
  el.className='logEntry';
  el.dataset.kind=kind;
  el.dataset.first=first;
  el.dataset.last=last;
  const head=document.createElement('b'), detail=document.createElement('p');
  head.textContent=title;
  detail.textContent=description;
  const actions=document.createElement('div');
  actions.className='rowActions';
  el.append(head,detail,actions);
  parent.append(el);
  return actions;
}
function frameButton(label, id, fid, first=fid, last=fid) {
  const b=btn(label,()=>previewRange(id,first,last,fid));
  b.title='Track #'+id+' · '+frameTitle(fid)+' · '+clock(frames[fid].timestamp);
  b.setAttribute('aria-label',label+' · '+b.title);
  return b;
}
function fillReview(t, includeClasses) {
  const list=$('episodes'), counts=$('reviewCounts');
  list.replaceChildren();
  list.scrollTop=0;
  counts.replaceChildren();
  $('reviewTitle').textContent=t?'Track #'+t.tracking_id:'No track selected';
  $('classChanges').disabled=!t;
  if (!t) {
    $('reviewHelp').textContent='Select a track on the video, map or timeline to review it.';
    return;
  }
  const events=trackEpisodes(t,includeClasses);
  const names={gap:'Gaps',position:'No position',filter:'Filtered',class:'Class changes'};
  for (const [k,label] of Object.entries(names)) {
    if (k==='class' && !includeClasses) continue;
    const tag=document.createElement('span');
    tag.textContent=label+' '+events.filter(e=>e.kind===k).length;
    counts.append(tag);
  }
  $('reviewHelp').textContent=events.length
    ?'Choose a frame to inspect it. Preview shows hidden boxes without changing filters.'
    :'No intervals to review for this track.';
  const id=t.tracking_id;
  for (const {kind,first,last,reason} of events) {
    const title=kind==='position'?'No position':kind==='filter'?'Hidden by '+reason:reason;
    const detail=spanLabel(first,last)+' · '+clock(frames[first].timestamp)
      +(kind==='position'?' · '+reason:'');
    const actions=addRow(list,kind,first,last,title,detail);
    if (first>t.first) actions.append(frameButton('Before',id,first-1));
    actions.append(frameButton((kind==='filter'?'Preview ':'Frame ')+first,id,first,first,last));
    if (last!==first) actions.append(frameButton('End '+last,id,last,first,last));
    if (last<t.last) actions.append(frameButton('After',id,last+1));
  }
}

// Every interval is a sequence of observed positions, never a reconstructed crossing.
// Only a directly adjacent observation of the same ID can bound entry or exit.
function areaVisits() {
  const visits=[];
  for (const t of tracks) {
    let visit;
    for (const p of t.items) {
      if (!mapped(p) || !inArea(p)) {visit=null; continue;}
      if (!visit || visit.last+1!==p.frame_id) {
        visit={id:t.tracking_id,first:p.frame_id};
        visits.push(visit);
      }
      visit.last=p.frame_id;
    }
  }
  for (const v of visits) {
    const t=records.get(v.id);
    const boundary=i=>{
      const p=t.byFrame.get(i);
      if (!mapped(p)) return {reason:p?'no position':frames[i]?'track absent':'clip boundary'};
      return {frame:i};
    };
    v.before=boundary(v.first-1);
    v.after=boundary(v.last+1);
  }
  return visits.sort((a,b)=>a.first-b.first || a.id-b.id);
}
function visitCsv(visits) {
  const header=['run_id','source_id','track_id','axes','min_x_m','min_y_m','max_x_m','max_y_m',
    'entry_unbounded_reason','exit_unbounded_reason'];
  for (const k of ['outside_before','first_inside','last_inside','outside_after'])
    header.push(k+'_frame',k+'_source_frame',k+'_time_s',k+'_x_m',k+'_y_m');
  if (meta.quality) header.push('map_layer');
  const rows=[header];
  for (const v of visits) {
    const row=[meta.run_id,meta.source_id,v.id,localAxes?'local_xy':'east_north',
               area.left,area.bottom,area.right,area.top,v.before.reason,v.after.reason];
    for (const i of [v.before.frame,v.first,v.last,v.after.frame]) {
      const obs=records.get(v.id).byFrame.get(i);
      const source=agi?frames[i]?.source_id:i==null?null:(meta.provenance?.first_frame??0)+i;
      row.push(i,source,frames[i]?.timestamp,mapX(obs),mapY(obs));
    }
    if (meta.quality) row.push(qualityLayer);
    rows.push(row);
  }
  function quote(value) {
    const text=String(value??'');
    const guard=typeof value==='string' && /^\s*[+\-=@]/.test(text)?"'":'';
    return '"'+guard+text.replaceAll('"','""')+'"';
  }
  return rows.map(row=>row.map(quote).join(',')).join('\r\n')+'\r\n';
}
function downloadVisits(visits) {
  const file=new Blob([visitCsv(visits)],{type:'text/csv;charset=utf-8'});
  const a=document.createElement('a');
  a.download='area-visits.csv';
  a.href=URL.createObjectURL(file);
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
function fillVisits() {
  const list=$('visits');
  list.replaceChildren();
  list.scrollTop=0;
  const visits=areaVisits();
  const ids=new Set(visits.map(v=>v.id));
  $('visitTitle').textContent=visits.length+' intervals · '+ids.size+' tracks';
  $('saveVisits').disabled=!visits.length;
  $('saveVisits').onclick=()=>downloadVisits(visits);
  if (!visits.length) list.textContent='No tracked positions in this area.';
  for (const {id,first,last,before,after} of visits) {
    const time=i=>clock(frames[i].timestamp);
    const entered=before.reason?'Arrival unknown ('+before.reason+')':'Arrival '+time(before.frame)+' – '+time(first);
    const left=after.reason?'Departure unknown ('+after.reason+')':'Departure '+time(last)+' – '+time(after.frame);
    const obs=records.get(id).byFrame.get(first);
    const detail='First inside '+time(first)+' · '+(localAxes?'X, Y':'E, N')+' ('+
      fixed(mapX(obs))+', '+fixed(mapY(obs))+') m\n'+entered+'\n'+left;
    const actions=addRow(list,'visit',first,last,'#'+id+' · '+spanLabel(first,last),detail);
    actions.parentNode.dataset.trackId=id;
    if (!before.reason) actions.append(frameButton('Before',id,before.frame));
    actions.append(frameButton('First '+first,id,first,first,last));
    if (last!==first) actions.append(frameButton('Last '+last,id,last,first,last));
    if (!after.reason) actions.append(frameButton('After',id,after.frame));
  }
}

let reviewCache, visitArea;
function renderLogs() {
  const t=records.get(chosen);
  const classes=$('classChanges').checked;
  if (!$('reviewPanel').hidden &&
      (reviewCache?.t!==t || reviewCache?.visible!==visibleSet || reviewCache?.classes!==classes)) {
    reviewCache={t,visible:visibleSet,classes};
    fillReview(t,classes);
  }
  if (!$('visitsPanel').hidden && area && visitArea!==area) {
    visitArea=area;
    fillVisits();
  }
  if ($('visitsPanel').hidden && $('reviewPanel').hidden) return;
  const list=$('visitsPanel').hidden?$('episodes'):$('visits');
  for (const el of list.children) {
    const active=(el.dataset.trackId==null || Number(el.dataset.trackId)===chosen) &&
      current.frame_id>=Number(el.dataset.first) && current.frame_id<=Number(el.dataset.last);
    el.classList.toggle('active',active);
  }
}

// The source image and every overlay share a single transform, including letterboxing.
let view = null, imageBoxes = [];
function chip(ctx,text,x,y,bg,fg) {
  ctx.save();
  ctx.font='600 12px "Segoe UI",sans-serif';
  const tw=Math.ceil(ctx.measureText(text).width)+12;
  ctx.fillStyle=bg;
  ctx.beginPath();
  ctx.roundRect(x,y,tw,20,4);
  ctx.fill();
  ctx.fillStyle=fg;
  ctx.fillText(text,x+6,y+14);
  ctx.restore();
  return tw;
}
function drawVideo() {
  const {ctx,w,h}=canvas($('video'));
  const scale = Math.min(w/meta.width,h/meta.height);
  const left=(w-meta.width*scale)/2, top=(h-meta.height*scale)/2;
  view = {left,top,scale};
  ctx.drawImage(frameImage,left,top,meta.width*scale,meta.height*scale);
  $('video').dataset.frame = current.frame_id;
  imageBoxes=[];
  if (agi && !review && (pressed($('refBoxes')) || missingPair?.ref!=null)) {
    const referenceId=missingPair?.ref ?? records.get(chosen)?.byFrame.get(current.frame_id)?.evaluation?.reference_id;
    ctx.save();
    ctx.setLineDash([4,3]);
    for (const {id,bbox:b} of current.references) {
      const selected=referenceId!=null && String(id)===String(referenceId);
      if (!selected && !pressed($('refBoxes'))) continue;
      ctx.strokeStyle='#fff18c';
      ctx.lineWidth=selected?3:1.5;
      ctx.strokeRect(left+b.x1*scale,top+b.y1*scale,(b.x2-b.x1)*scale,(b.y2-b.y1)*scale);
    }
    ctx.restore();
  }
  if (pressed($('boxes'))) {
    const seen=current.targets.filter(shown);
    seen.sort((a,b)=>Number(emphasized(a.tracking_id))-Number(emphasized(b.tracking_id)));
    for (const t of seen) {
      const id=t.tracking_id;
      const x=left+scale*t.bbox.x1, y=top+scale*t.bbox.y1;
      const width=scale*(t.bbox.x2-t.bbox.x1),height=scale*(t.bbox.y2-t.bbox.y1);
      const tint=id==null ? '#ffda82' : color(id,vivid);
      const active=id!=null && emphasized(id);
      ctx.lineWidth=active ? 5 : 3.5;
      ctx.strokeStyle='#0c1625c7';
      ctx.strokeRect(x,y,width,height);
      ctx.lineWidth=active ? 2.7 : 1.7;
      ctx.strokeStyle=tint;
      ctx.strokeRect(x,y,width,height);
      if (agi && !active && !pressed($('ids'))) {
        imageBoxes.push({id,x,y,width,height,t});
        continue;
      }
      const text=id==null ? className(t.class) : '#'+id;
      const labelX=clamp(x-1,2,Math.max(w-70,2));
      let labelY=y>=27 ? y-25 : y+height+5;
      if (imageBoxes.some(b=>Math.abs(labelX-b.labelX)<40 && Math.abs(labelY-b.labelY)<20)) labelY=y+height+5;
      labelY=clamp(labelY,1,h-21);
      const tw=chip(ctx,text,labelX,labelY,active ? tint : '#132331',active ? '#0c2232' : tint);
      imageBoxes.push({id,x,y,width,height,labelX,labelY,tw,t});
    }
  }
  for (const m of markers) {
    if (m.frame_id!==current.frame_id || m.kind!=='point') continue;
    const x=left+m.u*scale, y=top+m.v*scale;
    ctx.beginPath(); ctx.arc(x,y,5,0,Math.PI*2);
    ctx.fillStyle='#d65d13'; ctx.fill();
    ctx.lineWidth=2; ctx.strokeStyle='#fff'; ctx.stroke();
    chip(ctx,'M'+m.id,clamp(x+8,2,w-50),clamp(y-9,2,h-22),'#8c3913','#fff');
  }
}
function boxAt(x,y) {
  const boxes=imageBoxes.slice().reverse();
  const contains=(b,d)=>x>=b.x-d && x<=b.x+b.width+d && y>=b.y-d && y<=b.y+b.height+d;
  // In a queue one car's label can overlap the body of another.
  return (agi && boxes.find(b=>contains(b,0))) || boxes.find(b => contains(b,3) ||
    (x>=b.labelX && x<=b.labelX+b.tw && y>=b.labelY && y<=b.labelY+20));
}
function setMarker(on) {
  press($('marker'),on);
  $('video').classList.toggle('marking',on);
  $('videoHint').textContent='Select a point in the frame · Esc to cancel';
  $('videoHint').hidden=!on;
}
function videoClick(e) {
  if (!view) return;
  const [x,y]=xy($('video'),e);
  if (pressed($('marker'))) {
    const u=(x-view.left)/view.scale, v=(y-view.top)/view.scale;
    if (u<0 || v<0 || u>=meta.width || v>=meta.height) return;
    return editMarker(u,v);
  }
  const hit=boxAt(x,y);
  if (!hit) return;
  if (hit.id==null) return notice('No track ID · '+className(hit.t.class)+' · '+fixed(hit.t.confidence*100,1)+'%'
    +(missingReference(hit.t) ? ' · No reference match' : ''));
  if (e.shiftKey) return togglePin(hit.id);
  selectTrack(hit.id,current.frame_id);
}

// Only coordinates in a fixed map frame can be joined into a trajectory.
let mapView, drag = null, dots = [], positioned = [];
function fitMap() {
  positioned = frames.flatMap(f=>[...f.targets, f.uav]).concat(markers).filter(mapped);
  if (!positioned.length) { mapView=null; return; }
  let x1=Infinity,y1=Infinity,x2=-Infinity,y2=-Infinity;
  for (const p of positioned) {
    x1=Math.min(x1,mapX(p)); x2=Math.max(x2,mapX(p));
    y1=Math.min(y1,mapY(p)); y2=Math.max(y2,mapY(p));
  }
  mapView={e:(x2+x1)/2,n:(y2+y1)/2,ew:Math.max(4,x2-x1),ns:Math.max(4,y2-y1),zoom:1};
}
function transform() {
  const w=$('map').clientWidth, h=$('map').clientHeight, {e,n,ew,ns,zoom}=mapView;
  const scale=Math.max(.00001,Math.min((w-99)/ew,(h-96)/ns)*zoom);
  return {scale,
    x:value=>w/2+(value-e)*scale,
    y:value=>h/2-(value-n)*scale,
    u:px=>e+(px-w/2)/scale,
    v:py=>n-(py-h/2)/scale};
}
function drawGrid(ctx,w,h,tr) {
  const guess=70/tr.scale;
  const decade=10**Math.floor(Math.log10(guess));
  const step=decade*[1,2,5,10].find(v=>v*decade>=guess);
  const spacing=step*tr.scale;
  ctx.lineWidth=1;
  ctx.strokeStyle='#dce6e3';
  ctx.beginPath();
  for (let x=tr.x(0)%spacing;x<w;x+=spacing) { ctx.moveTo(x,0); ctx.lineTo(x,h); }
  for (let y=tr.y(0)%spacing;y<h;y+=spacing) { ctx.moveTo(0,y); ctx.lineTo(w,y); }
  ctx.stroke();
  ctx.strokeStyle='#506563';
  ctx.fillStyle='#405853';
  ctx.beginPath();
  ctx.moveTo(16,h-22);ctx.lineTo(16,h-17);ctx.lineTo(16+spacing,h-17);ctx.lineTo(16+spacing,h-22);
  ctx.stroke();
  ctx.fillText(step.toLocaleString('en-GB')+' m',16,h-27);
  ctx.font='600 12px "Segoe UI",sans-serif';
  ctx.fillText(localAxes?'+Y':'N',20,23);
  ctx.beginPath();ctx.moveTo(24,29);ctx.lineTo(30,46);ctx.lineTo(24,42);ctx.lineTo(18,46);ctx.fill();
}
function setArea(on) {
  press($('area'),on);
  $('map').classList.toggle('marking',on);
  $('mapHint').textContent=on ? 'Drag to select an area on the map' : 'No positions in a shared coordinate system';
  $('mapHint').hidden=!!mapView && !on;
}
function updateArea(bounds) {
  area=bounds;
  for (const [id,k] of Object.entries({west:'left',south:'bottom',east:'right',north:'top'})) {
    $(id).value=area ? area[k] : '';
  }
  applyFilters();
}
function drawBounds(bounds) {
  $('extent').hidden=!bounds;
  $('mapMode').hidden=!!bounds;
  if (bounds) $('extent').textContent=(localAxes?'X ':'E ')+fixed(bounds.left)+' … '+fixed(bounds.right)
    +(localAxes?' m · Y ':' m · N ')+fixed(bounds.bottom)+' … '+fixed(bounds.top)+' m';
}

function drawReference(ctx,tr) {
  const t=records.get(chosen);
  const obs=t?.byFrame.get(current.frame_id), ref=obs?.evaluation;
  if (!mapped(obs) || !visibleSet.has(obs) || !mapped(ref)) return;
  ctx.save();
  // Never join a gap or two different reference IDs, even inside one predicted track.
  let previous=-2;
  ctx.setLineDash([5,4]);
  ctx.lineWidth=2;
  ctx.strokeStyle='#9c3b15';
  ctx.beginPath();
  for (const p of t.shown) {
    const r=p.evaluation;
    if (!mapped(r) || r.reference_id!==ref.reference_id) continue;
    const x=tr.x(mapX(r)), y=tr.y(mapY(r));
    if (p.frame_id===previous+1) ctx.lineTo(x,y);
    else ctx.moveTo(x,y);
    previous=p.frame_id;
  }
  ctx.stroke();
  const x=tr.x(mapX(ref)), y=tr.y(mapY(ref));
  ctx.setLineDash([]);
  ctx.beginPath();ctx.moveTo(tr.x(mapX(obs)),tr.y(mapY(obs)));ctx.lineTo(x,y);ctx.stroke();
  ctx.fillStyle='#fff3df';
  ctx.beginPath();ctx.arc(x,y,4,0,2*Math.PI);ctx.fill();ctx.stroke();
  ctx.restore();
}

// The two planes share one tracked pixel. Keep comparison separate from scoring.
let comparing=null;
function closeComparison() {
  if (!comparing) return;
  mapView=comparing;
  comparing=null;
  press($('compareProjection'),false);
  $('projectionData').hidden=true;
}
function renderProjection(p) {
  const alt=p?.alternative;
  $('projection').hidden=!(review && qualityLayer==='raw' && mapped(p) && shown(p) && mapped(alt));
  if (!comparing || $('projection').hidden) return;
  const d=Math.hypot(mapX(p)-mapX(alt),mapY(p)-mapY(alt));
  const data=$('planePoints');
  data.replaceChildren();
  metric('A · Road surface',pointLabel(p),data);
  metric('B · +'+fixed(alt.height_m)+' m',pointLabel(alt),data);
  metric('Position shift',fixed(d,3)+' m',data);
}
function centerComparison() {
  const p=records.get(chosen)?.byFrame.get(current.frame_id);
  const alt=p?.alternative;
  if (!mapped(p) || !shown(p) || !mapped(alt)) return closeComparison();
  const span=Math.max(1.5,3*Math.hypot(mapX(p)-mapX(alt),mapY(p)-mapY(alt)));
  mapView={e:(mapX(p)+mapX(alt))/2,n:(mapY(p)+mapY(alt))/2,ew:span,ns:span,zoom:1};
}
function drawAlternative(ctx,tr,w,h) {
  const obs=records.get(chosen).byFrame.get(current.frame_id);
  const x=tr.x(mapX(obs)), y=tr.y(mapY(obs));
  const x2=tr.x(mapX(obs.alternative)), y2=tr.y(mapY(obs.alternative));
  ctx.save();
  ctx.strokeStyle='#143c45';
  ctx.lineWidth=2;
  ctx.setLineDash([4,3]);
  ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x2,y2);ctx.stroke();
  ctx.setLineDash([]);
  for (const [cx,cy,label,tint,side] of [[x,y,'A','#006b5e',y>y2?1:-1],[x2,y2,'B','#703eb0',y>y2?-1:1]]) {
    ctx.fillStyle=tint;
    ctx.strokeStyle='white';
    ctx.beginPath();ctx.arc(cx,cy,6,0,2*Math.PI);ctx.fill();ctx.stroke();
    if (cx>=0 && cx<=w && cy>=0 && cy<=h) chip(ctx,label,clamp(cx-10,2,w-24),clamp(cy+(side>0?10:-30),2,h-22),tint,'white');
  }
  ctx.restore();
}

function drawMap() {
  const {ctx,w,h}=canvas($('map'));
  dots=[];
  if (!mapView) return;
  const tr=transform();
  $('map').dataset.centreEast=mapView.e;
  $('map').dataset.centreNorth=mapView.n;
  $('map').dataset.pixelsPerMetre=tr.scale;
  drawBounds(area);
  drawGrid(ctx,w,h,tr);
  const sorted=tracks.slice().sort((a,b)=>Number(emphasized(a.tracking_id))-Number(emphasized(b.tracking_id)));
  for (const t of sorted) {
    const id=t.tracking_id;
    const tint=color(id);
    const active=emphasized(id);
    let previous=-2;
    ctx.save();
    ctx.lineWidth=active?3:2;
    ctx.lineCap='round';
    ctx.strokeStyle=tint;
    ctx.fillStyle=tint;
    ctx.globalAlpha=active ? .85 : agi ? .23 : .55;
    ctx.beginPath();
    for (const p of t.shown) {
      if (!mapped(p)) continue;
      const x=tr.x(mapX(p)), y=tr.y(mapY(p));
      if (p.frame_id===previous+1) ctx.lineTo(x,y);
      else ctx.moveTo(x,y);
      previous=p.frame_id;
      ctx.fillRect(x-1,y-1,2,2);
      dots.push({x,y,id,fid:p.frame_id});
    }
    ctx.stroke();
    ctx.restore();
  }
  const uav=current.uav;
  if (mapped(uav)) {
    const x=tr.x(mapX(uav)),y=tr.y(mapY(uav));
    const obs=records.get(chosen)?.byFrame.get(current.frame_id);
    if (mapped(obs) && visibleSet.has(obs)) {
      // This annotation measures ground distance only, not slant range.
      const ox=tr.x(mapX(obs)), oy=tr.y(mapY(obs));
      const d=Math.hypot(obs.north_m, obs.east_m);
      ctx.save();
      ctx.strokeStyle=color(chosen)+'bb';ctx.lineWidth=1.5;ctx.setLineDash([4,5]);
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(ox,oy);ctx.stroke();
      if (finite(d) && Math.hypot(x-ox,y-oy)>84) {
        chip(ctx,fixed(d,1)+' m',(x+ox)/2-23,(y+oy)/2-10,'#f7faf9',color(chosen));
      }
      ctx.restore();
    }
    ctx.save();
    ctx.translate(x,y);
    if (finite(uav.yaw)) ctx.rotate(uav.yaw*Math.PI/180);
    ctx.beginPath();ctx.moveTo(0,-10);ctx.lineTo(-9,9);ctx.lineTo(0,6);ctx.lineTo(9,9);ctx.closePath();
    ctx.lineWidth=2;ctx.strokeStyle='white';ctx.fillStyle='#24343e';ctx.stroke();ctx.fill();
    ctx.restore();
  }
  const points=agi?current.targets.slice().sort((a,b)=>Number(emphasized(a.tracking_id))-Number(emphasized(b.tracking_id))):current.targets;
  for (const p of points) {
    if (!shown(p) || !mapped(p)) continue;
    const x=tr.x(mapX(p)), y=tr.y(mapY(p)), id=p.tracking_id;
    const tint=id==null?'#7d652d':color(id);
    const ell=p.uncertainty?.ellipse95;
    if (ell && pressed($('ellipse')) && [ell.major_m,ell.minor_m,ell.azimuth_deg].every(finite)) {
      ctx.beginPath();
      ctx.ellipse(x,y,ell.major_m*tr.scale,ell.minor_m*tr.scale,(ell.azimuth_deg-90)*Math.PI/180,0,Math.PI*2);
      ctx.fillStyle=tint+'24';ctx.fill();
      ctx.strokeStyle=tint;ctx.lineWidth=1;ctx.stroke();
    }
    ctx.beginPath();ctx.arc(x,y,emphasized(id)?7:agi?3.5:5,0,Math.PI*2);
    ctx.fillStyle=tint;ctx.strokeStyle='white';ctx.lineWidth=2;ctx.fill();ctx.stroke();
    if (agi && !emphasized(id) && !pressed($('ids'))) continue;
    const labelX=clamp(x+10,0,w-48), labelY=clamp(y-27,0,h-20);
    if (x>=0 && x<=w && y>=0 && y<=h) {
      const tw=chip(ctx,id==null?className(p.class):'#'+id,labelX,labelY,tint,'#fff');
      if(id!=null)dots.push({x:labelX+tw/2,y:labelY+10,id,fid:p.frame_id});
    }
  }
  if (agi && !review) drawReference(ctx,tr);
  if (comparing) drawAlternative(ctx,tr,w,h);
  for (const m of markers) {
    if (!mapped(m)) continue;
    const x=tr.x(mapX(m)), y=tr.y(mapY(m));
    ctx.fillStyle='#bd5117';
    ctx.fillRect(x-4,y-4,8,8);
    dots.push({x,y,fid:m.frame_id,marker:m});
  }
  if (area || drag?.select) {
    const [x1,y1,x2,y2]=drag?.select ? [drag.x,drag.y,drag.lastX,drag.lastY]
      : [tr.x(area.left),tr.y(area.top),tr.x(area.right),tr.y(area.bottom)];
    if (drag?.select) drawBounds({left:tr.u(Math.min(x1,x2)),right:tr.u(Math.max(x1,x2)),
                                  bottom:tr.v(Math.max(y1,y2)),top:tr.v(Math.min(y1,y2))});
    ctx.fillStyle='#008d6a1a';ctx.strokeStyle='#136550';ctx.lineWidth=1;
    ctx.fillRect(x1,y1,x2-x1,y2-y1);
    ctx.strokeRect(x1,y1,x2-x1,y2-y1);
  }
}


function pointerHandlers() {
  const map=$('map');
  function zoom(k, x=map.clientWidth/2, y=map.clientHeight/2) {
    if (!mapView) return;
    const before=transform();
    mapView.zoom=clamp(mapView.zoom*k,.5,128);
    const after=transform();
    mapView.e+=before.u(x)-after.u(x);
    mapView.n+=before.v(y)-after.v(y);
    drawMap();
  }
  function nearest(x,y) {
    let best, distance=14;
    for (const p of dots) {
      const d=Math.hypot(p.x-x,p.y-y);
      if (agi && best?.fid===current.frame_id && distance<=5 && p.fid!==current.frame_id) continue;
      if (agi && p.fid===current.frame_id && d<=5 && best?.fid!==current.frame_id) {
        best=p; distance=d; continue;
      }
      if (d<distance || (d===distance && p.fid===current.frame_id)) { best=p; distance=d; }
    }
    return best;
  }
  $('zoomIn').onclick=()=>zoom(1.5);
  $('zoomOut').onclick=()=>zoom(1/1.5);
  $('resetMap').onclick=()=>{
    closeComparison();
    fitMap();
    setArea(false);
    updateArea(null);
  };
  $('area').onclick=()=>{
    stop();
    if (comparing) {closeComparison();drawMap();}
    setArea(!pressed($('area')));
  };
  $('clearArea').onclick=()=>updateArea(null);
  $('areaFirst').onclick=()=>selectTrack(visible[0].tracking_id,visible[0].frame_id);
  $('applyBounds').onclick=()=>{
    const [left,bottom,right,top]=['west','south','east','north'].map(id=>$(id).valueAsNumber);
    if (![left,bottom,right,top].every(finite) || left>right || bottom>top)
      return notice('Check the area bounds.');
    setArea(false);
    updateArea({left,bottom,right,top});
  };
  $('ellipse').onclick=e=>{press(e.currentTarget,!pressed(e.currentTarget));drawMap()};
  map.onwheel=e=>{
    if (!mapView || !e.deltaY) return;
    e.preventDefault();
    zoom(e.deltaY>0?1/1.18:1.18,...xy(map,e));
  };
  map.onpointerdown=e=>{
    if (!mapView || !e.isPrimary || e.button!==0) return;
    stop();
    const [x,y]=xy(map,e);
    drag={select:pressed($('area')),x,y,lastX:x,lastY:y,e:mapView.e,n:mapView.n};
    map.setPointerCapture(e.pointerId);
  };
  map.onpointermove=e=>{
    if (!mapView || !e.isPrimary) return;
    const [x,y]=xy(map,e);
    if (!drag) {
      const p=nearest(x,y);
      map.title=p ? (p.marker?'Marker':'#'+p.id)+' · frame '+p.fid : '';
      map.style.cursor=pressed($('area'))?'crosshair':p?'pointer':'grab';
      return;
    }
    drag.lastX=x;
    drag.lastY=y;
    if(!drag.select){
      const tr=transform();
      mapView.e=drag.e-(x-drag.x)/tr.scale;
      mapView.n=drag.n+(y-drag.y)/tr.scale;
    }
    drawMap();
  };
  map.onpointercancel=()=>{drag=null;drawMap()};
  map.onpointerup=e=>{
    if (!drag || !e.isPrimary) return;
    const [x,y]=xy(map,e), old=drag;
    drag=null;
    if (old.select) {
      const tr=transform();
      setArea(false);
      if (Math.abs(x-old.x)<3 || Math.abs(y-old.y)<3) return drawMap();
      updateArea({left:tr.u(Math.min(old.x,x)),right:tr.u(Math.max(old.x,x)),
                  bottom:tr.v(Math.max(old.y,y)),top:tr.v(Math.min(old.y,y))});
    } else if (Math.hypot(x-old.x,y-old.y)<5) {
      const p=nearest(x,y);
      if (!p) return;
      if (p.marker) {tab(true); jump(p.fid);}
      else selectTrack(p.id,p.fid);
    }
  };
}

let draft = null;
function editMarker(u=null,v=null) {
  if(!current) return;
  stop();
  draft={frame_id:current.frame_id,kind:u==null?'bookmark':'point',u,v};
  $('saveTitle').textContent=u==null?'Bookmark frame':'Mark point';
  $('saveWhere').textContent='Frame '+draft.frame_id+' · '+clock(current.timestamp)
    +(u==null?'':' · '+fixed(u,1)+' × '+fixed(v,1)+' px');
  $('note').value='';
  $('saveError').hidden=true;
  $('saveDialog').showModal();
  $('note').focus();
}
async function saveMarker(e) {
  e.preventDefault();
  if(!draft) return;
  const submit=$('save').querySelector('[type=submit]');
  if(submit.disabled) return;
  submit.disabled=true;
  try {
    const m=await request('api/markers',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({...draft,note:$('note').value.trim()})});
    markers.unshift(m);
    $('saveDialog').close();
    draft=null;
    setMarker(false);
    renderMarkers();
    tab(true);
    render();
    notice('Marker saved');
  } catch (err) {
    $('saveError').hidden=false;
    $('saveError').textContent=err.message;
  } finally {
    submit.disabled=false;
  }
}
async function removeMarker(m) {
  if (!confirm('Delete marker on frame '+m.frame_id+'?')) return;
  try {
    const r=await fetch('api/markers/'+encodeURIComponent(m.id),{method:'DELETE'});
    if (!r.ok) throw new Error('Could not delete marker');
    markers=markers.filter(p=>p.id!==m.id);
    renderMarkers();
    render();
  } catch (err) { notice(err.message); }
}
function renderMarkers() {
  $('marks').replaceChildren();
  $('markCount').textContent=markers.length;
  if (!markers.length) {
    const p=document.createElement('p');
    p.textContent='Bookmark a frame or mark a point in the video.';
    $('marks').append(p);
    return;
  }
  for (const m of markers) {
    const row=document.createElement('div');
    row.className='markRow';
    row.dataset.marker=m.id;
    const go=btn(m.note || (m.kind==='point'?'Point '+m.id:'Bookmark '+m.id),()=>{
      if (mapped(m)) {
        if (!mapView) {fitMap();mapLegend();setArea(false)}
        mapView.e=mapX(m);
        mapView.n=mapY(m);
      }
      jump(m.frame_id);
    },'jump text');
    const p=document.createElement('small');
    p.textContent='Frame '+m.frame_id+' · '+clock(frames[m.frame_id]?.timestamp)
      +(m.kind==='point'?' · '+(located(m)?pointLabel(m):'no position'):'');
    go.append(p);
    const del=btn('',()=>removeMarker(m),'icon');
    setIcon(del,'trash','Delete marker');
    row.append(go,del);
    $('marks').append(row);
  }
}
function bindings() {
  $('reviewTab').onclick=()=>showInspector('reviewPanel');
  $('openVisits').onclick=$('visitsTab').onclick=()=>showInspector('visitsPanel');
  $('classChanges').onchange=renderLogs;
  $('endPreview').onclick=()=>{preview=null;render()};
  $('compareProjection').onclick=()=>{
    stop();
    setArea(false);
    if (comparing) closeComparison();
    else {
      comparing=mapView;
      press($('compareProjection'),true);
      $('projectionData').hidden=false;
    }
    render();
  };
  $('export').onclick=()=>{stop();$('downloadDialog').showModal()};
  $('prev').onclick=()=>jump((pending??current?.frame_id??0)-1);
  $('next').onclick=()=>jump((pending??current?.frame_id??0)+1);
  $('seek').oninput=e=>jump(e.target.valueAsNumber);
  $('frame').onchange=e=>{
    const fid=e.target.valueAsNumber;
    if (finite(fid)) jump(fid);
    e.target.blur();
    if(current) e.target.value=current.frame_id;
  };
  $('frame').onkeydown=e=>{if(e.key==='Enter') e.target.blur()};
  $('play').onclick=play;
  $('boxes').onclick=e=>{press(e.currentTarget,!pressed(e.currentTarget));drawVideo()};
  $('bookmark').onclick=()=>editMarker();
  $('marker').onclick=()=>{stop();setMarker(!pressed($('marker')))};
  $('save').onsubmit=saveMarker;
  $('saveDialog').onclose=()=>setMarker(false);
  $('video').onclick=videoClick;
  $('video').onpointermove=e=>{
    const hit=boxAt(...xy($('video'),e));
    $('video').style.cursor=pressed($('marker'))?'crosshair':hit?'pointer':'default';
    if (agi) $('video').title=hit ? className(hit.t.class)+' #'+hit.id+(review?'':' · '+
      (finite(hit.t.evaluation?.error_m) ? fixed(hit.t.evaluation.error_m,3)+' m error' : 'No match')) : '';
  };
  $('gap').onclick=nextGap;
  $('filters').onclick=()=>{
    const open=$('criteria').hidden;
    $('criteria').hidden=!open;
    $('filters').setAttribute('aria-expanded',String(open));
  };
  $('criteria').oninput=e=>{ if (!e.target.closest('#bounds')) applyFilters(); };
  $('criteria').onsubmit=e=>e.preventDefault();
  $('criteria').onreset=()=>{area=null;setTimeout(()=>applyFilters(),0)};
  $('objectTab').onclick=()=>tab(false);
  $('marksTab').onclick=()=>tab(true);
  pointerHandlers();
  window.addEventListener('keydown',e=>{
    if (e.key==='Escape') {
      setMarker(false);
      setArea(false);
      if (preview || comparing) {preview=null;closeComparison();render()}
    }
    if (e.target.matches('input,select,textarea') || document.querySelector('dialog[open]')) return;
    if (e.code==='Space' && !e.target.closest('button')) {e.preventDefault();play()}
    if (e.key==='ArrowLeft') $('prev').click();
    if (e.key==='ArrowRight') $('next').click();
  });
  const resize=new ResizeObserver(()=>{drawRuler();render()});
  for(const id of ['map','video','rows']) resize.observe($(id));
}

function mapLegend() {
  $('mapMode').replaceChildren();
  function item(cls,text) {
    const el=document.createElement('span'), dot=document.createElement('i');
    dot.className=cls;
    el.append(dot,text);
    $('mapMode').append(el);
  }
  if (!mapView) {
    $('mapMode').textContent='No map for this recording';
  } else {
    item('',localAxes?'Tracks · local X/Y (m)':'Track');
    if (agi && !review) item('reference','Matched reference');
    if (frames.some(f=>mapped(f.uav))) item('aircraft','UAV');
    if (positioned.some(t=>t.uncertainty?.ellipse95)) item('ring','95% ellipse');
  }
  for(const id of ['zoomIn','zoomOut','area','resetMap']) $(id).disabled=!mapView;
  $('bounds').hidden=!mapView;
  if (localAxes) {
    $('bounds').querySelector('summary').textContent='Local coordinate bounds (m)';
    for (const [i,label] of $('bounds').querySelectorAll('label').entries()) {
      label.firstChild.nodeValue=['Min X','Min Y','Max X','Max Y'][i];
    }
  }
  $('ellipse').disabled=!positioned.some(t=>t.uncertainty?.ellipse95);
  $('ellipse').hidden=$('ellipse').disabled;
}

function clipPicker(clips) {
  const active=Array.isArray(clips) && clips.find(clip=>clip.active);
  if (!active) return;
  const select=$('clipSelect');
  $('runTitle').hidden=true;
  $('clipPicker').hidden=false;
  $('clipPicker').parentElement.classList.add('has-clips');
  if (meta.provenance?.simulation) $('clipLabel').textContent='Simulation';
  for (const clip of clips) {
    select.add(new Option(clip.title,clip.id,!!clip.active,!!clip.active));
  }
  select.title=active.title+' · '+$('runTitle').title;
  document.title=active.title+' · Flight review';
  // A restored history entry must still point at its own frames and notes.
  window.addEventListener('pageshow',()=>{select.value=String(active.id)});
  select.onchange=()=>{
    if (select.value===String(active.id)) return;
    if (review && [meta.compare_key, meta.view_key].includes(select.value)) return switchRecording(select.value);
    stop();
    const options=reviewOptions(new URLSearchParams());
    location.assign('/clips/'+encodeURIComponent(select.value)+'/'+(options.size?'?'+options:''));
  };
}

function reviewOptions(query) {
  if (review && !$('qualityControls').hidden) {
    query.set('layer',qualityLayer);
    if (hideFlagged) query.set('hideFlags','1');
    if (hideEdges) query.set('hideEdges','1');
  }
  return query;
}

function switchRecording(key) {
  if (!current) return;
  stop();
  const query=new URLSearchParams({frame:current.frame_id});
  if (review) query.set('source',current.source_id);
  else {
    const ref=missingPair?.ref ?? records.get(chosen)?.byFrame.get(current.frame_id)?.evaluation?.reference_id;
    if (ref!=null) query.set('ref',ref);
    else query.set('frameOnly','1');
  }
  location.assign('/clips/'+encodeURIComponent(key)+'/?'+reviewOptions(query));
}

function setupReview() {
  const s=meta.summary;
  $('evaluationNote').hidden=true;
  $('reviewNote').hidden=false;
  $('agiSummary').hidden=false;
  $('status').textContent='Review';
  for (const [label,value] of [
    ['Input size',s.detector_size+' px'],['Tracks',s.tracks],['Tracked boxes',s.observations]
  ]) metric(label,value,$('clipStats'));
  const route=new URLSearchParams(location.search);
  if (meta.quality && !route.has('pilot')) {
    $('qualityControls').hidden=$('qualityExport').hidden=false;
    $('flagCount').textContent='('+meta.quality.flagged+' of '+s.observations+')';
    $('edgeCount').textContent='('+meta.quality.edge_clipped+' boxes)';
    const layer=$('qualityLayer'), mask=$('hideFlagged'), edge=$('hideEdges');
    layer.value=['raw','raised','refined','limited'].includes(route.get('layer'))?route.get('layer'):'refined';
    mask.checked=route.get('hideFlags')==='1';
    edge.checked=route.get('hideEdges')==='1';
    function updateQuality() {
      qualityLayer=layer.value;
      hideFlagged=mask.checked;
      hideEdges=edge.checked;
      $('qualityStatus').textContent=(qualityLayer==='limited'?'The XY correction is capped at 0.25 m before smoothing. ':'')+
        (['refined','limited'].includes(qualityLayer)?'Offline smoothing uses up to 4 future frames. ':'')+
        'Flags use the full clip. Hidden boxes remain in exports.';
      if (current) {
        closeComparison();
        visitArea=null;
        fitMap();
        applyFilters();
      }
    }
    layer.onchange=mask.onchange=edge.onchange=updateQuality;
    updateQuality();
  }
  const input=Number(route.get('frame'));
  const selected=route.has('track')?records.get(Number(route.get('track'))):null;
  if (route.has('source')) {
    // The source frame can be synchronized. The track IDs belong to separate runs.
    const paired=frames.find(f=>f.source_id===route.get('source'));
    $('viewMessage').hidden=false;
    $('viewMessage').dataset.frame=paired?.frame_id??0;
    $('viewMessage').textContent=paired?
      'Source frame '+paired.source_id+' synchronized. Select the vehicle again in this recording.':
      'Source frame unavailable in this recording. Showing the first frame.';
    return paired?.frame_id??0;
  }
  chosen=selected?.tracking_id??null;
  return route.has('frame') && frames[input]?input:selected?.first??0;
}

function setupAGI() {
  $('clipLabel').textContent='AGI-Coop';
  if (meta.view_key) {
    const swap=$('swapView');
    const label=meta.view_label+' view';
    swap.hidden=false;
    swap.querySelector('span').textContent=label;
    setIcon(swap,'swap','Switch to '+label+' at the same source frame and detector input size');
    swap.onclick=()=>switchRecording(meta.view_key);
  }
  setIcon($('resetMap'),'fit','Fit all tracks and clear area');
  $('focusTrack').onclick=()=>{
    stop();
    closeComparison();
    const p=records.get(chosen)?.byFrame.get(current.frame_id);
    if (!mapView || !mapped(p)) return;
    const ref=!review && mapped(p.evaluation)?p.evaluation:p;
    mapView.e=(mapX(p)+mapX(ref))/2;
    mapView.n=(mapY(p)+mapY(ref))/2;
    const span=Math.max(6,2*Math.hypot(mapX(p)-mapX(ref),mapY(p)-mapY(ref)));
    const pixels=Math.min($('map').clientWidth,$('map').clientHeight);
    mapView.zoom=clamp(mapView.zoom*pixels/(span*transform().scale),1,128);
    drawMap();
  };
  $('video').setAttribute('aria-label','Select a tracked vehicle in the image.');
  for (const id of ['bookmark','marker','marksTab']) $(id).hidden=true;
  for (const fmt of ['geojson','kml','markers']) {
    document.querySelector('#downloadDialog a[href$="/'+fmt+'"]').hidden=true;
  }
  for(const id of review?['ids']:['ids','refBoxes']){
    const button=$(id);
    button.hidden=false;
    button.onclick=()=>{press(button,!pressed(button));render()};
  }
  $('sourceFrame').hidden=false;
  const s=meta.summary;
  const metres=n=>finite(n)?fixed(n,3)+' m':'—';
  if (meta.compare_key) {
    const compare=$('compareSize');
    compare.hidden=false;
    if (review) compare.title='Open the same source frame at a different detector input size';
    compare.textContent='Compare '+meta.compare_size+' px';
    compare.onclick=()=>switchRecording(meta.compare_key);
  }
  if (review) return setupReview();
  for (const [label,value] of [
    ['Tracked boxes',s.n_pred],['Reference boxes',s.n_ref],['Matched pairs',s.n_pairs],
    ['Mean error',metres(s.mean_m)],['Median error',metres(s.median_m)],['RMSE',metres(s.rmse_m)],
    ['Matched ≤ 2 m',s.within_2m+' / '+s.n_pairs]
  ]) metric(label,value,$('clipStats'));
  if (finite(s.n_strict)) {
    metric('Strict ≤ 2 m',s.n_strict+' / '+s.n_ref,$('clipStats'));
    $('strictNote').hidden=false;
  }
  let worst=null;
  for (const t of tracks) {
    for (const p of t.items) {
      const error=p.evaluation?.error_m;
      if (finite(error) && (!worst || error>worst.evaluation.error_m)) worst=p;
    }
  }
  if (worst) {
    const max=$('maxError');
    max.hidden=false;
    max.title=metres(worst.evaluation.error_m)+' · '+frameTitle(worst.frame_id);
    max.onclick=()=>{
      for (const input of $('criteria').querySelectorAll('input,select')) input.value='';
      area=null;
      fitMap();
      setArea(false);
      applyFilters(false);
      selectTrack(worst.tracking_id,worst.frame_id);
    };
  }
  $('agiSummary').hidden=false;
  const route=new URLSearchParams(location.search);
  const requested=Number(route.get('frame'));
  const frame=(route.has('frame') && frames[requested])?requested:meta.start_frame;
  let selected=route.has('track')?records.get(Number(route.get('track'))):null;
  if (route.has('ref') || route.has('frameOnly')) {
    const ref=route.get('ref');
    const hit=frames[frame].targets.find(p=>p.evaluation && String(p.evaluation.reference_id)===ref);
    selected=records.get(hit?.tracking_id);
    if (!selected) {
      missingPair={ref,frame};
      const annotated=frames[frame].references.some(r=>String(r.id)===ref);
      $('viewMessage').textContent=ref==null ?
        'Only the frame was synchronized. The previous selection had no matched reference.' :
        (annotated ? 'Reference #'+ref+' is marked in yellow. No track matches it in this view.' :
          'Reference #'+ref+' is absent from the annotations for this view at source frame '+frames[frame].source_id+'.');
      $('viewMessage').hidden=false;
    }
  }
  // Prefer a vehicle that can be inspected from both cameras on first open.
  const shared=new Set(frame===meta.start_frame ? meta.other_start_refs : []);
  const first=frames[frame].targets.filter(p=>p.tracking_id!=null).sort((a,b)=>
    Number(!!b.evaluation)-Number(!!a.evaluation) ||
    Number(shared.has(b.evaluation?.reference_id))-Number(shared.has(a.evaluation?.reference_id)) ||
    Number(!!b.evaluation?.moving)-Number(!!a.evaluation?.moving) ||
    records.get(b.tracking_id).count-records.get(a.tracking_id).count);
  chosen=selected?.tracking_id ?? first[0]?.tracking_id ?? null;
  if (selected && !route.has('frame') && !selected.byFrame.has(frame)) return selected.first;
  return frame;
}

async function start() {
  const session=await request('api/session');
  $('publicLink').hidden = !session.public_datasets;
  $('workspaceLink').hidden=session.workspace_url!=='/';
  ({meta,frames,tracks,markers}=session);
  review=meta.provenance?.kind==='agi_review';
  agi=review || meta.provenance?.kind==='agi_coop';
  localAxes=agi || meta.provenance?.local_plane===true || meta.mode==='local';
  $('localSetup').hidden=session.workspace_url!=='/' || meta.mode!=='video';
  if (meta.mode==='local' || meta.mode==='video') {
    for (const fmt of ['geojson','kml'])
      document.querySelector('#downloadDialog a[href$="/'+fmt+'"]').hidden=true;
  }
  if (review && frames.some(f=>f.references || f.targets.some(t=>t.evaluation)))
    throw new Error('Prediction review requires a recording without reference labels.');
  $('runTitle').textContent=(meta.provenance?.simulation ? 'Simulation · ' : '')+(meta.provenance?.kind==='archived_vision'?'Flight 707':(meta.title || meta.source_id));
  $('runTitle').title='Source '+meta.source_id+' · Run '+meta.run_id;
  clipPicker(session.clips);
  if (!frames.length) throw new Error('This recording has no frames');
  if (!frames.every((f,i)=>f.frame_id===i)) throw new Error('Source frames are out of order');
  if (!(meta.width>0 && meta.height>0)) throw new Error('Missing image dimensions');
  markers ??= [];
  for (const [index,t] of tracks.entries()) {
    t.items=[];
    t.byFrame=new Map();
    colorIndex.set(t.tracking_id,index);
    records.set(t.tracking_id,t);
  }
  const categories=new Set();
  for (const f of frames) for (const obs of f.targets) {
    obs.frame_id ??= f.frame_id;
    obs.timestamp ??= f.timestamp;
    categories.add(obs.class);
    const t=records.get(obs.tracking_id);
    if (t) { t.items.push(obs); t.byFrame.set(f.frame_id,obs); }
  }
  for (const c of categories) $('category').append(new Option(className(c),c));
  $('source').textContent=frames.length+' frames'+(finite(meta.fps)?' · '+Number(meta.fps.toFixed(2))+' fps':'');
  const ok=meta.status==='finished';
  $('status').classList.toggle('ready',ok);
  $('status').textContent=ok?'Processed':'Status · '+meta.status;
  $('dimensions').textContent=meta.width+' × '+meta.height;
  $('seek').max=$('frame').max=frames.length-1;
  $('end').textContent=clock(frames.at(-1).timestamp);
  $('video').parentNode.style.aspectRatio=meta.width+'/'+meta.height;
  const firstFrame=agi?setupAGI():0;
  // Keep the recording and the rest of the controls identical in both pilot arms.
  const pilot=review && new URLSearchParams(location.search).get('pilot');
  if (pilot==='baseline' || pilot==='review') {
    if (chosen!=null && categories.has('car')) {
      $('category').value='car';
      $('query').value=String(chosen);
    }
    $('reviewTab').hidden=pilot==='baseline';
    $('clipSelect').disabled=true;
    $('swapView').hidden=true;
    $('compareSize').hidden=true;
  }
  document.querySelector('main').hidden=false;
  fitMap();
  mapLegend();
  setArea(false);
  renderMarkers();
  applyFilters(false);
  if (missingPair || (review && !$('viewMessage').hidden)) chosen=null;
  await seek(firstFrame);
  bindings();
}
start().catch(err=>{
  document.querySelector('main').hidden=true;
  $('export').disabled=true;
  $('failure').hidden=false;
  $('failure').textContent='Could not open recording. '+err.message;
  $('status').textContent='Loading failed';
});
