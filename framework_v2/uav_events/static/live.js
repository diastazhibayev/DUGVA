'use strict';

const el = id => document.getElementById(id);
const finite = Number.isFinite;
const number = (v,d=0,unit='') => finite(v) ? v.toFixed(d)+unit : '—';
let latest, lastUpdate, disconnected=false;

function position(t) {
  const result=(a,b,label,digits=2)=>[a.toFixed(digits)+', '+b.toFixed(digits),label];
  if (finite(t.latitude) && finite(t.longitude))
    return result(t.latitude,t.longitude,'Latitude, longitude (°)',6);
  if (finite(t.local_x_m) && finite(t.local_y_m))
    return result(t.local_x_m,t.local_y_m,'Local X, Y (m)');
  if (finite(t.map_east_m) && finite(t.map_north_m))
    return result(t.map_east_m,t.map_north_m,'Map E, N (m)');
  if (finite(t.east_m) && finite(t.north_m))
    return result(t.east_m,t.north_m,'E, N from UAV (m)');
  return null;
}

function trackLabel(t) {
  return t.tracking_id==null ? 'No ID' : '#'+t.tracking_id;
}

function tint(t) {
  const palette=['#a15118','#006b5e','#355aba','#753f9a','#af3157','#42741d'];
  return t.tracking_id==null?'#586570':palette[t.tracking_id%palette.length];
}

function cell(text, hint) {
  const td=document.createElement('td');
  td.textContent=text;
  if(hint) {
    const sub=document.createElement('small');
    sub.textContent=hint;
    td.append(sub);
  }
  return td;
}

function refresh() {
  const {data} = latest;
  el('placeholder').hidden=true;
  el('stage').style.aspectRatio=data.width+'/'+data.height;
  el('viewTitle').textContent=data.input_kind==='camera'?'Camera view':
    data.input_kind==='replay'?'Recording replay':'Processed frame';
  el('dimensions').textContent=data.width+' × '+data.height;
  el('frame').textContent=number(data.source_frame);
  el('fps').textContent=number(data.fps,1,' fps');
  el('latency').textContent=number(data.capture_to_result_ms,1,' ms');
  el('skipped').textContent=number(data.skipped_total);
  el('skipNote').textContent=number(data.skipped)+' skipped since the previous processed frame. Display sampling is separate.';
  el('elapsed').textContent='Source time '+number(data.timestamp,3,' s');
  el('count').textContent=data.targets.length;
  const rows=document.createDocumentFragment();
  let located=0;
  for (const t of data.targets) {
    const row=document.createElement('tr');
    row.style.setProperty('--tint',tint(t));
    const xy=position(t);
    if (xy) located++;
    const cls=t.class || 'Object';
    row.append(cell(cls[0].toUpperCase()+cls.slice(1)+' '+trackLabel(t),
                    finite(t.confidence)?number(100*t.confidence,1,'% confidence'):''),
               xy?cell(...xy):cell('Unavailable'));
    rows.append(row);
  }
  el('targets').replaceChildren(rows);
  el('empty').hidden=!!data.targets.length;
  el('empty').textContent='No objects in this frame';
  el('located').textContent=located+' / '+data.targets.length;
  const note={unavailable:'Pose unavailable for this frame.',
    no_telemetry:'Video only. No flight telemetry is connected.',
    interpolated:'Positions use the interpolated flight log.',
    held:'Latest pose sample · '+number(data.pose_age_ms,0,' ms')+' old at capture.'};
  el('positionNote').textContent=note[data.pose_status] ||
    (located?'Positions are estimates for this frame. IDs belong to this stream.':
      'Positions appear when the camera geometry and pose support a projection.');
  draw();
}

function draw() {
  if(!latest)return;
  const {data,image}=latest;
  const canvas=el('picture'), ctx=canvas.getContext('2d');
  const w=canvas.clientWidth, h=canvas.clientHeight, ratio=devicePixelRatio || 1;
  if (!w || !h) return;
  if(canvas.width!==Math.round(w*ratio))canvas.width=Math.round(w*ratio);
  if(canvas.height!==Math.round(h*ratio))canvas.height=Math.round(h*ratio);
  ctx.setTransform(ratio,0,0,ratio,0,0);
  ctx.clearRect(0,0,w,h);
  const scale=Math.min(w/data.width,h/data.height);
  const left=(w-data.width*scale)/2, top=(h-data.height*scale)/2;
  ctx.drawImage(image,left,top,data.width*scale,data.height*scale);
  ctx.font='600 12px system-ui, sans-serif';
  ctx.textBaseline='middle';
  for (const t of data.targets) {
    const b=t.bbox;
    if (!b || ![b.x1,b.y1,b.x2,b.y2].every(finite))continue;
    const x=left+b.x1*scale,y=top+b.y1*scale;
    const width=(b.x2-b.x1)*scale,height=(b.y2-b.y1)*scale;
    ctx.strokeStyle='#fff';
    ctx.lineWidth=3;
    ctx.strokeRect(x,y,width,height);
    ctx.strokeStyle=tint(t);
    ctx.lineWidth=1.8;
    ctx.strokeRect(x,y,width,height);
    const label=trackLabel(t), chip=ctx.measureText(label).width+10;
    const u=Math.max(0,Math.min(w-chip,x)),v=Math.max(0,Math.min(h-18,y>=19?y-19:y+1));
    ctx.fillStyle=tint(t);
    ctx.fillRect(u,v,chip,18);
    ctx.fillStyle='white';
    ctx.fillText(label,u+5,v+9);
  }
  canvas.dataset.sourceFrame=data.source_frame;
}

function status() {
  const badge=el('status');
  const age=latest?(performance.now()-lastUpdate)/1000:0;
  const state=disconnected?'lost':!latest?'waiting':age>2?'idle':'live';
  if(badge.dataset.state!==state) {
    badge.dataset.state=state;
    badge.textContent={live:'Receiving',idle:'No new frame',lost:'Disconnected',waiting:'Waiting for data'}[state];
  }
  if (latest) el('age').textContent='Last update '+number(Math.max(0,age),1,' s ago');
  else el('placeholder').textContent=disconnected?'Waiting for the local server…':'Waiting for the first result…';
}

// One request and one decode at a time. The JPEG and observations are one atomic response.
async function poll() {
  try {
    const after=latest && !disconnected?'?after='+latest.data.version:'';
    const result=await fetch('api/latest'+after,{cache:'no-store',signal:AbortSignal.timeout(5000)});
    if(!result.ok)throw Error('Preview unavailable');
    if(result.status!==204) {
      const data=await result.json();
      const received=performance.now()-data.age_ms;
      const image=new Image();
      image.src='data:image/jpeg;base64,'+data.jpeg;
      delete data.jpeg;
      await image.decode();
      latest={data,image};
      lastUpdate=received;
      refresh();
    }
    disconnected=false;
  } catch {
    disconnected=true;
  }
  status();
  setTimeout(poll,disconnected?1300:document.hidden?750:65);
}
new ResizeObserver(draw).observe(el('picture'));
setInterval(status,500);
poll();
