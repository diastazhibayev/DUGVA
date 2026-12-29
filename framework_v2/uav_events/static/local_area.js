'use strict';
const $ = id => document.getElementById(id);
const letters = 'ABCDEF'.split('');
const frames = new Map();
const rows = [];
let meta, frame = 0, index = 0, show = false, revision = 0;
let lens = null, verified = null, pending = false;

function report(text, error=false) {
  $('feedback').textContent = text;
  $('feedback').classList.toggle('error', error);
}
async function json(url, spec) {
  const options = spec ? {method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify(spec)} : {};
  const res = await fetch(url, options);
  const data = await res.json();
  if (!res.ok) throw Error(data.error || 'Request failed');
  return data;
}
function invalidate() {
  ++revision;
  verified = null;
  $('launch').disabled = true;
  $('results').replaceChildren();
  report('');
}
function button(parent, label, action) {
  const el = document.createElement('button');
  el.textContent = label;
  el.onclick = action;
  parent.append(el);
  return el;
}
function points() {return frames.get(frame) || Array(6).fill(null)}
function choose(i) {index=i; render()}
function jump(fid) {
  if (!meta || !Number.isInteger(fid)) return;
  show = false;
  frame = Math.max(0,Math.min(meta.stats.frames-1,fid));
  $('prev').disabled = frame===0;
  $('next').disabled = frame===meta.stats.frames-1;
  $('frame').value = $('seek').value = frame;
  $('glass').hidden = true;
  $('photo').src = 'api/frame/'+frame;
  choose(Math.max(0,points().indexOf(null)));
}
function layout() {
  const w = $('photo').clientWidth, h = $('photo').clientHeight;
  const scale = Math.min(w/meta.width,h/meta.height);
  return {scale,x:(w-meta.width*scale)/2,y:(h-meta.height*scale)/2};
}
function pixel(e) {
  if (!show) return null;
  const box = $('photo').getBoundingClientRect();
  const {scale,x,y}=layout();
  const u=(e.clientX-box.left-x)/scale, v=(e.clientY-box.top-y)/scale;
  if (u<0 || v<0 || u>=meta.width || v>=meta.height) return null;
  return [Math.max(0,Math.round((u-.5)*100)/100),Math.max(0,Math.round((v-.5)*100)/100)];
}
function draw() {
  $('marks').replaceChildren();
  if (!show) return;
  const {scale,x,y}=layout();
  const screen = points().map(p=>p ? [x+(p[0]+.5)*scale,y+(p[1]+.5)*scale] : null);
  function item(type, attrs) {
    const el=document.createElementNS('http://www.w3.org/2000/svg',type);
    for (const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
    $('marks').append(el);
    return el;
  }
  if (screen.slice(0,4).every(Boolean)) {
    item('polygon',{points:screen.slice(0,4).map(p=>p.join(',')).join(' '),
      stroke:'#47f9c2','stroke-width':2,fill:'#07896a','fill-opacity':.11});
  }
  screen.forEach((p,i)=>{
    if (!p) return;
    const [cx,cy]=p, tint=i<4?'#71ffe0':'#ffd263';
    item('circle',{cx,cy,r:6,fill:tint,stroke:'#0b242e','stroke-width':1.5});
    item('circle',{cx,cy,r:1.8,fill:'#0b242e'});
    if (i===index) item('circle',{cx,cy,r:10,fill:'none',stroke:'#fff','stroke-width':2});
    item('text',{x:cx>=$('photo').clientWidth-24?cx-21:cx+9,y:cy<24?cy+18:cy-9,
      'font-weight':750,'font-size':16,'paint-order':'stroke',stroke:'#0b242e',
      'stroke-width':3,fill:tint}).textContent=letters[i];
  });
}
function render() {
  const coords=points();
  const count=coords.filter(Boolean).length;
  $('count').textContent = count+' / 6';
  $('clear').disabled = count===0;
  $('guide').textContent = count<6
    ? 'Mark '+letters[index]+' on the image. '+(index<4
      ? 'Follow the perimeter from A to D.' : 'Use a separate check marker.')
    : 'Frame '+frame+' is marked. Choose a row to reposition a point or move to another frame.';
  rows.forEach(({tr,btn,uv},i)=>{
    tr.classList.toggle('active', i===index);
    btn.setAttribute('aria-pressed',i===index?'true':'false');
    uv.textContent = coords[i] ? coords[i].map(Math.round).join(', ') : '—';
  });
  $('chips').replaceChildren();
  for (const [fid,ps] of [...frames].sort((a,b)=>a[0]-b[0])) {
    const b = button($('chips'),'Frame '+fid+(ps.every(Boolean)?'':' · incomplete'),()=>jump(fid));
    b.classList.toggle('current',fid===frame);
  }
  draw();
}
function setPoint(e) {
  const p=pixel(e);
  if (!p) return;
  const ps = points();
  ps[index] = p;
  frames.set(frame,ps);
  invalidate();
  const next = ps.indexOf(null);
  choose(next>=0 ? next : index);
}
function hover(e) {
  const p=pixel(e);
  const glass=$('glass');
  glass.hidden=!p;
  if (!p) {$('cursor').textContent='';return}
  $('cursor').textContent = p.map(Math.round).join(' × ')+' px';
  const bounds=$('photo').getBoundingClientRect();
  glass.style.right=e.clientX-bounds.left>bounds.width/2 ? 'auto' : '12px';
  glass.style.left=glass.style.right==='auto'?'12px':'auto';
  const g=glass.getContext('2d');
  g.imageSmoothingEnabled=false;
  g.clearRect(0,0,125,125);
  g.drawImage($('photo'),p[0]-12,p[1]-12,25,25,0,0,125,125);
  g.fillStyle='#76ffdf';
  g.fillRect(0,62,125,1);
  g.fillRect(62,0,1,125);
}
function number(el, name) {
  const n=el.valueAsNumber;
  if (!Number.isFinite(n)) throw Error('Enter '+name+'.');
  return n;
}
function setup() {
  if (!meta) throw Error('Recording is unavailable.');
  if (!frames.size) throw Error('Mark all six points on at least one frame.');
  const all = [...frames].sort((a,b)=>a[0]-b[0]).map(([fid,ps])=>{
    if (!ps.every(Boolean)) throw Error('Complete or clear frame '+fid+'.');
    return {frame_id:fid,anchors:ps.slice(0,4),checks:ps.slice(4)};
  });
  const world=rows.map(({inputs},i)=>inputs.map((el,k)=>number(el,letters[i]+' '+(k?'Y':'X')+' in metres')));
  const tolerance=number($('limit'),'a positive check limit in metres');
  if (tolerance<=0) throw Error('The check limit must be positive.');
  const rectified=$('rectified').checked;
  if (!rectified && !lens) throw Error('Confirm lens correction or load camera parameters.');
  return {version:1,source_id:meta.source_id,width:meta.width,height:meta.height,
    rectified,lens:rectified?null:lens,auto_track:$('track').checked,
    anchor:$('anchor').value,tolerance_m:tolerance,
    anchors:world.slice(0,4),checks:world.slice(4),frames:all};
}
function optionsChanged() {
  invalidate();
  $('lensGroup').hidden=$('rectified').checked;
  $('lensInfo').textContent=lens ? 'Camera parameters loaded' : '';
  $('scope').textContent=$('track').checked ?
    'Use textured markers with little camera motion. Tracking stops on a lost mark or failed check until the next marked frame.' :
    'Only marked frames will have local positions.';
}
async function check() {
  invalidate();
  const seq=revision;
  try {
    const spec=setup();
    const data=await json('api/local-check',spec);
    if (seq!==revision) return;
    for (const row of data.frames) {
      const values = row.check_errors_m.map(d=>d.toFixed(3)+' m');
      const ok = row.status==='local';
      const b=button($('results'),'Frame '+row.frame_id+' · E '+values[0]+' · F '+values[1]+
        (ok?' · Pass':' · Failed'),()=>jump(row.frame_id));
      b.classList.toggle('error',!ok);
    }
    report(data.accepted+' of '+data.frames.length+' marked frames passed. '+
      (data.accepted?'Failed frames receive no positions.':'Check the six marks before continuing.'),
      data.accepted!==data.frames.length);
    if (data.accepted) {verified=spec;$('launch').disabled=false}
  } catch (err) {if (seq===revision) report(err.message,true)}
}
async function submit() {
  if (!verified || pending) return;
  pending=true;
  $('launch').disabled=true;
  report('Starting local projection…');
  try {
    const jsonResult=await json('api/local-area',verified);
    if (!jsonResult.job_id) throw Error('The server did not return a job ID.');
    location.assign('/?job='+encodeURIComponent(jsonResult.job_id));
  } catch (err) {
    report(err.message,true);
    pending=false;
    $('launch').disabled=!verified;
  }
}
function save() {
  try {
    const file=new Blob([JSON.stringify(setup(),null,2)],{type:'application/json'});
    const a=document.createElement('a');
    a.download='local-area-'+meta.run_id.slice(0,8)+'.json';
    a.href=URL.createObjectURL(file);a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),5000);
  } catch (err) {report(err.message,true)}
}
async function readFile(el) {
  const file=el.files[0];
  if (!file || file.size>1024**2) throw Error('Choose a JSON file up to 1 MiB.');
  el.value='';
  return JSON.parse(await file.text());
}
async function load() {
  try {
    const spec=await readFile($('loadFile'));
    await json('api/local-check',spec);
    if (frames.size && !confirm('Replace the current marks with this setup?')) return;
    const points=[...spec.anchors,...spec.checks];
    rows.forEach(({inputs},i)=>inputs.forEach((el,k)=>el.value=points[i][k]));
    $('limit').value=spec.tolerance_m;
    $('rectified').checked=spec.rectified;
    $('track').checked=!!spec.auto_track;
    $('anchor').value=spec.anchor || 'center';
    lens=spec.lens || null;
    frames.clear();
    for (const row of spec.frames) frames.set(row.frame_id,[...row.anchors,...row.checks]);
    optionsChanged();
    jump(Math.min(...frames.keys()));
    report('Setup loaded. Check the marks before creating a run.');
  } catch (err) {report(err.message,true)}
}
function fill() {
  try {
    const x=number($('length'),'the length of AB'), y=number($('depth'),'the length of AD');
    if (!(x>0 && y>0)) throw Error('Set both side lengths above zero.');
    [[0,0],[x,0],[x,y],[0,y]].forEach((p,i)=>rows[i].inputs.forEach((el,k)=>el.value=p[k]));
    $('rectangle').open=false;
    invalidate();
  } catch (err) {report(err.message,true)}
}
function buildRows() {
  for (let i=0;i<6;i++) {
    const tr=$('coords').insertRow();
    tr.classList.toggle('check',i>=4);
    const btn=button(tr.insertCell(),letters[i]+(i>=4?' · test':''),()=>choose(i));
    btn.id='mark'+letters[i];
    const inputs=['X','Y'].map(axis=>{
      const el=document.createElement('input');
      el.type='number';el.step='any';el.id=axis+letters[i];
      el.setAttribute('aria-label',letters[i]+' '+axis+' in metres');
      el.oninput=invalidate;
      tr.insertCell().append(el);
      return el;
    });
    rows.push({tr,btn,inputs,uv:tr.insertCell()});
  }
}
async function start() {
  buildRows();
  $('guide').textContent='Opening the recording…';
  meta=await json('api/meta');
  $('run').textContent=meta.title;
  $('seek').max=$('frame').max=meta.stats.frames-1;
  $('last').textContent='/ '+(meta.stats.frames-1);
  $('photo').onload=()=>{
    show=$('photo').naturalWidth===meta.width && $('photo').naturalHeight===meta.height;
    if (!show) report('The frame dimensions do not match this recording.',true);
    draw();
  };
  $('photo').onerror=()=>{show=false;report('Could not open this frame.',true); draw()};
  $('display').onclick=setPoint;
  $('display').onpointermove=hover;
  $('display').onpointerleave=()=>{$('glass').hidden=true;$('cursor').textContent=''};
  new ResizeObserver(draw).observe($('photo'));
  $('seek').oninput=e=>jump(+e.target.value);
  $('frame').onchange=e=>jump(+e.target.value);
  $('prev').onclick=()=>jump(frame-1);
  $('next').onclick=()=>jump(frame+1);
  $('clear').onclick=()=>{frames.delete(frame);invalidate();choose(0)};
  $('fill').onclick=fill;
  $('rectified').onchange=$('track').onchange=optionsChanged;
  $('limit').oninput=$('anchor').onchange=invalidate;
  $('lens').onchange=async()=>{
    lens=null; optionsChanged();
    try {
      const {width,height,K,distortion}=await readFile($('lens'));
      lens={width,height,K,distortion};
      optionsChanged();
    } catch (err) {report(err.message,true)}
  };
  $('save').onclick=save;
  $('load').onclick=()=>$('loadFile').click();
  $('loadFile').onchange=load;
  $('verify').onclick=check;
  $('launch').onclick=submit;
  jump(Number(new URLSearchParams(location.search).get('frame')) || 0);
}
start().catch(err=>report(err.message,true));
