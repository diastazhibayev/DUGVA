'use strict';
const $=id=>document.getElementById(id);
const el=(tag,text,cls='')=>{
  const e=document.createElement(tag);e.textContent=text;e.className=cls;return e;
};
const action=(label,fn)=>{
  const e=el('button',label);e.type='button';e.onclick=fn;return e;
};
const link=(label,href,cls='')=>{
  const e=el('a',label,cls);e.href=href;return e;
};
const labels={relative:'Relative',geographic:'GPS',video:'Video only',local:'Local area'};
const format=f=>f.width+' × '+f.height+'  ·  '+f.frames.toLocaleString('en-US')+' frames  ·  '+f.fps.toFixed(2)+' fps';
const done=j=>['finished','stopped','error'].includes(j.stage);
let video=null,parent=null,processing=false,payload=null,running=false,job=new URLSearchParams(location.search).get('job');
let previousLibrary='',ready=false,timer=null,version=0;

async function request(url, options={}){
  const res=await fetch(url,options);
  const type=res.headers.get('content-type')||'';
  if(!type.includes('json')) throw Error('The server could not process this input.');
  const data=await res.json();
  if(!res.ok) throw Error(data.error||'Request failed');
  return data;
}
const post=(url,obj)=>request(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(obj)});
function result(text,bad=false){
  $('result').hidden=!text;$('result').textContent=text;$('result').className=bad?'bad':'';
}
function lock(value){
  processing=value;
  for(const e of $('plan').elements) e.disabled=value;
  $('start').disabled=processing || !payload || running || (!ready && !parent);
  $('mode').options[0].disabled=!!parent;
}
function inputs(){
  payload=null;
  const mode=$('mode').value;
  $('pose').hidden=mode==='video';$('guide').hidden=mode!=='video';
  $('columns').textContent='timestamp,'+(mode==='geographic'?'latitude,longitude,':'')+'altitude,roll,pitch,yaw';
  $('jsonBox').hidden=$('source').value!=='camera';$('angles').hidden=!$('jsonBox').hidden;
  $('start').disabled=true;
  result('');
}
function discard(){
  if(video) request('/api/video/'+video.video_id,{method:'DELETE'}).catch(()=>{});
  video=null;
}
function reset(){
  discard();parent=null;
  $('plan').reset();$('newTitle').textContent='Import a flight';
  $('fileBox').hidden=false;$('previous').hidden=true;
  $('picked').textContent='Choose a recording';$('start').textContent='Process flight';
  inputs();lock(false);
}
function attach(flight){
  if(processing)return;
  reset();parent=flight;
  $('newTitle').textContent='Add telemetry';$('fileBox').hidden=true;
  $('previous').hidden=false;$('previous').textContent=parent.title+'\n'+format(parent)+'\nReuse saved tracks in a new session.';
  $('mode').value='geographic';$('start').textContent='Reproject';inputs();lock(false);
  $('newTitle').scrollIntoView({block:'start'});
}
async function read(id,limit){
  const f=$(id).files[0];
  if(!f)throw Error('Choose a '+(id==='camera'?'camera JSON':'telemetry CSV')+' file.');
  if(f.size>limit)throw Error('Input file is too large.');
  return f.text();
}
async function options(){
  const data={mode:$('mode').value};
  if(parent)data.parent_id=parent.id;
  else {
    const file=$('video').files[0];
    if(!file)throw Error('Choose a video first.');
    if(!ready)throw Error('Import needs the local model, OpenCV and Ultralytics in the server environment.');
    if(file.size>4*1024**3)throw Error('Select a recording up to 4 GiB.');
    if(!video){
      result('Reading the video on this computer…');
      video=await request('/api/video',{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:file});
    }
    data.video_id=video.video_id;data.title=$('title').value.trim()||file.name;
  }
  if(data.mode!=='video'){
    data.telemetry=await read('telemetry',12*1024**2);
    data.offset=$('offset').valueAsNumber;data.max_gap=$('gap').valueAsNumber;
    data.confirmed=$('confirmed').checked;
    if($('source').value==='camera')data.camera=JSON.parse(await read('camera',1024**2));
    else {data.hfov=$('hfov').valueAsNumber;data.vfov=$('vfov').valueAsNumber;}
  }
  return data;
}
$('plan').oninput=inputs;
$('video').onchange=()=>{
  discard();
  const file=$('video').files[0];
  $('picked').textContent=file?.name||'Choose a recording';
  $('title').value=file?.name.replace(/\.[^.]+$/,'')||'';
  inputs();
};
$('plan').onsubmit=async ev=>{
  ev.preventDefault();if(processing)return;
  payload=null;lock(true);
  try{
    const data=await options();
    const plan=await post('/api/check',data);
    const media=video||parent;
    let notes=[format(media),labels[plan.mode]+' · inputs accepted'];
    if(plan.mode!=='video')notes.push(plan.samples+' poses · '+plan.first.toFixed(2)+' to '+plan.last.toFixed(2)+' s',
      'Estimated overlap '+plan.nominal_overlap_s.toFixed(2)+' s · '+plan.nominal_available+' / '+plan.frames+' nominal frames with poses. Actual timestamps are checked during processing.');
    else notes.push('Positions require telemetry or a measured area.');
    notes.push('Lossless frames may use up to about '+(media.width*media.height*media.frames*3/1024**3).toFixed(2)+' GiB.');
    result(notes.join('\n'));payload=data;
  } catch(e){result(e.message,true);}
  finally{lock(false);}
};
$('clearPlan').onclick=reset;
$('start').onclick=async()=>{
  if(!payload||processing)return;
  lock(true);
  try{
    const data=await post('/api/start',payload);job=data.job_id;
    video=null;reset();history.replaceState(null,'','/?job='+job);
    await refresh();$('jobsCard').scrollIntoView({block:'nearest'});
  }catch(e){result(e.message,true);}
  finally{lock(false);}
};
function showFlights(flights){
  const list=$('library');list.replaceChildren();
  $('total').textContent=flights.length;
  if(!flights.length){
    const empty=el('div','','empty');
    empty.innerHTML='<svg viewBox="0 0 80 56" width="80" height="56" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="9" y="8" width="62" height="40" rx="6"/><path d="M10 36h61M37 16l10 6-10 6zM17 42h24m13 0h10"/></svg>';
    empty.append(el('h3','Your first flight will appear here'),el('p','Review tracks, locate vehicles or add telemetry later.'));
    list.append(empty);return;
  }
  for(const f of flights){
    const url='/clips/'+f.id+'/';
    const entry=el('article','',''+(f.id===job?'ready':''));
    const head=el('div','','row');
    head.append(el('strong',f.title),el('span',labels[f.mode]||f.mode,'badge'));
    const buttons=el('div','','row buttons');
    buttons.append(link('Review flight',url,'primary'),link('Calibrate area',url+'local_area.html'));
    if(f.mode==='video')buttons.append(action('Add telemetry',()=>attach(f)));
    entry.append(head,el('p',format(f)),el('p',f.observations.toLocaleString('en-US')+' tracker observations'),buttons);
    if(f.calibration)entry.append(el('p',f.calibration.checked_frames+' calibrated frames · '+f.calibration.rejected_frames+' rejected · '+f.calibration.unmarked_frames+' unmarked'));
    if(f.pose_frames!=null)entry.append(el('p',f.pose_frames+' / '+f.frames+' frames with synchronized poses'));
    list.append(entry);
  }
}
function showJobs(jobs){
  const active=jobs.filter(j=>!done(j)||j.job_id===job);
  running=jobs.some(j=>!done(j));$('jobsCard').hidden=!active.length;
  $('progressTitle').textContent=running?'Processing':'Last run';
  const box=$('jobs');box.replaceChildren();
  for(const j of active){
    const e=el('article','');
    e.append(el('strong',j.title),el('p',j.stage+' · '+j.count+' / '+j.expected+' frames'));
    const p=document.createElement('progress');p.max=j.expected;p.value=j.count;
    if(!done(j))e.append(p,action('Stop',async()=>{await post('/api/stop/'+j.job_id,{});refresh();}));
    if(j.error)e.append(el('p',j.error,'bad'));
    if(j.stage==='finished')e.append(link('Open result','/clips/'+j.job_id+'/','primary'));
    box.append(e);
  }
  $('start').disabled=processing || !payload || running || (!ready && !parent);
}
async function refresh(){
  clearTimeout(timer);
  const v=++version;
  try{
    const data=await request('/api/workspace');
    if(version!==v)return;
    ready=data.ready;
    $('warnings').hidden=!data.warnings?.length;
    $('warnings').textContent=(data.warnings||[]).join('\n');
    $('device').textContent=ready?'Local inference · '+data.device.toUpperCase():'Viewer only · check inference dependencies';
    $('storage').textContent='Local storage · '+data.free_gib+' GiB free. Files stay on this computer.';
    showJobs(data.jobs);
    const key=JSON.stringify([data.flights,job]);
    if(previousLibrary!==key){showFlights(data.flights);previousLibrary=key;}
    if(running)timer=setTimeout(refresh,1100);
  }catch(e){result(e.message,true);}
}
$('refresh').onclick=refresh;
inputs();refresh();
