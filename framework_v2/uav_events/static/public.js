'use strict';
const $ = id => document.getElementById(id);
const studies = {
  berlin: {
    title:'TU Berlin · Surveyed ground markers', start:700, unit:'Marker',
    scope:'83 sampled frames from one flight · 5 fixed markers · 61 frames with measurements',
    methods:{direct:'Ground projection',gps:'Drone GPS only'},
    note:'The main mean gives each of the five markers equal weight. The count includes repeated observations. Selecting a marker jumps to a frame where it is visible.',
    context:'Every 100th frame. Marker centres were annotated with AI assistance and refined by colour.',
    url:'https://link.springer.com/article/10.1007/s11263-025-02713-y'
  },
  kim: {
    title:'Kim · Ground control points', start:0, unit:'GCP',
    scope:'One oblique photograph · 9 surveyed points · Direct projection and three local calibrations',
    methods:{direct:'Ground projection',translation_loo:'Local offset',affine_loo:'Affine mapping',homography_loo:'Homography'},
    note:'The direct method uses nominal camera parameters. Each local calibration fits the other eight ground points in this same photograph. The ninth point is held out.',
    context:'Survey coordinates use UTM zone 52N. Each image point is used once for evaluation.',
    url:'https://zenodo.org/records/23249633'
  },
  powder: {
    title:'POWDER · Road markings', start:720, unit:'Patch',
    scope:'240 frames during a single hover · 6 stationary patches · 8.008 seconds',
    methods:{log:'Flight log',registered:'Image registration'},
    note:'Each patch is compared with its own position in frame 600. The markings have no surveyed coordinates. A stable estimate can still be in the wrong location.',
    context:'Both methods use the same lens model and time alignment. No vehicle tracks are shown.',
    url:'https://zenodo.org/records/23717707'
  }
};
let key, study, data, index, selected, groups, timer, version=0;
const value = point => point.values[$('method').value];
const mean = a => a.reduce((s,v)=>s+v,0)/a.length;
const fmt = v => Number.isFinite(v) ? v.toFixed(3)+' m' : '—';
const groupName = id => study.unit+' '+id.replace(/^GCP/,'');
const frame = () => data.frames[index];
function element(tag,text,cls) {
  const e = document.createElement(tag);
  if (text != null) e.textContent=text;
  if (cls) e.className=cls;
  return e;
}
function button(text,click,cls) {
  const e=element('button',text,cls);
  e.type='button';
  e.onclick=click;
  return e;
}
function stop() {
  clearInterval(timer);
  timer=null;
  $('play').textContent='Play';
}
function seek(i,id,playing=false) {
  if (!playing) stop();
  index=Math.max(0,Math.min(i,data.frames.length-1));
  const f=frame();
  selected=f.points.find(p=>p.id===(id??selected?.id))??f.points[0];
  $('frameNum').textContent='Frame '+f.id;
  $('clock').textContent=key==='kim'?'Single image':((f.id-data.frames[0].id)/data.fps).toFixed(2)+' s';
  $('which').textContent=data.width+' × '+data.height;
  $('scrub').value=index;
  $('counter').textContent=(index+1)+' / '+data.frames.length;
  $('prev').disabled=index===0;
  $('next').disabled=index===data.frames.length-1;
  const src=key+'/'+f.id+'.jpg';
  if ($('photo').getAttribute('src')!==src) {
    $('photo').hidden=true;
    $('pins').hidden=true;
    $('missing').hidden=true;
    $('photo').alt=study.title+' · frame '+f.id;
    $('photo').src=src;
  }
  detail();
}
function jump(id,advance=false) {
  const entries=groups.get(id);
  const match=entries.find(r=>r.i===index);
  const target=(!advance&&match)||entries.find(r=>r.i>index)||entries[0];
  seek(target.i,id);
}
function line(label,text) {
  const p=element('p');
  p.append(element('b',label+'  '),document.createTextNode(text));
  $('detail').append(p);
}
function detail() {
  const f=frame(),p=selected;
  $('pins').replaceChildren();
  $('detail').replaceChildren();
  for(const b of $('groups').querySelectorAll('button')) b.setAttribute('aria-pressed',b.dataset.id===p?.id);
  for (const pt of f.points) {
    const pin=button('',()=>{stop();selected=pt;detail()});
    pin.style.left=(100*pt.u/data.width)+'%';
    pin.style.top=(100*pt.v/data.height)+'%';
    pin.classList.toggle('edge',pt.v/data.height<.15);
    pin.classList.toggle('tiny',key==='powder');
    pin.dataset.label=pt.id.replace(/^GCP/,'');
    pin.setAttribute('aria-pressed',p===pt);
    pin.title=groupName(pt.id)+' · '+fmt(value(pt));
    pin.setAttribute('aria-label',pin.title);
    $('pins').append(pin);
  }
  if(!p){
    $('detail').append(element('p',f.status==='partial'?'A marker is partially outside the frame. Excluded from scoring.':'No full marker in this sampled frame.'));
    return;
  }
  const title=element('div',null,'row');
  title.append(element('strong',groupName(p.id)),element('span',f.status==='reference'?'Baseline frame':fmt(value(p))+' '+(key==='powder'?'drift':'error')));
  if(key==='berlin')title.append(button('Next sighting',()=>jump(p.id,true)));
  $('detail').append(title);
  line('Pixel',p.u.toFixed(1)+', '+p.v.toFixed(1)+' in the original image');
  if(key==='berlin'){
    if($('method').value==='gps')line('Drone GPS',p.drone_lat.toFixed(7)+', '+p.drone_lon.toFixed(7));
    else line('Projected position',p.lat.toFixed(7)+', '+p.lon.toFixed(7));
    if(p.ref_lat!=null&&p.ref_lon!=null)line('Surveyed position',p.ref_lat.toFixed(7)+', '+p.ref_lon.toFixed(7));
    line('Comparison','Projection '+fmt(p.values.direct)+'  ·  Drone alone '+fmt(p.values.gps));
    if(f.id===700 && p.id==='7')line('Annotation','The number is hard to read here. Colour and frame 800 informed the label.');
  } else if(key==='kim'){
    const [east,north]=p.positions[$('method').value];
    line($('method').selectedOptions[0].textContent,fmt(east)+' E, '+fmt(north)+' N');
    line('Surveyed point',fmt(p.ref_e)+' E, '+fmt(p.ref_n)+' N');
    line('Comparison','Projection '+fmt(p.values.direct)+'  ·  Homography '+fmt(p.values.homography_loo));
  } else if(f.status==='reference'){
    line('Reference','The first frame defines the origin of each displacement series.');
  } else line('Displacement','Flight log '+fmt(p.values.log)+'  ·  Registered '+fmt(p.values.registered));
}
function stats(){
  const powder=key==='powder';
  const points=Array.from(groups,([id,items])=>{
    const scores=items.map(r=>value(r.pt)).filter(Number.isFinite);
    return {id,avg:mean(scores),scores};
  });
  const distances=points.flatMap(r=>r.scores);
  const avg=key==='berlin'?mean(points.map(r=>r.avg)):mean(distances);
  $('resultTitle').textContent=powder?'Repeatability':'Horizontal error';
  $('total').textContent=distances.length.toLocaleString('en-US')+' observations';
  $('stats').replaceChildren();
  function stat(label,txt){
    const item=element('div');
    item.append(element('span',label),element('strong',txt));
    $('stats').append(item);
  }
  stat(key==='berlin'?'Mean across markers':powder?'Mean drift':'Mean error',fmt(avg));
  if(powder)stat('Maximum drift',fmt(Math.max(...distances)));
  else stat('Within 2 m',distances.filter(v=>v<=2).length+' / '+distances.length);
  const max=Math.max(...points.map(x=>x.avg),powder ? 0.55 : 3.5);
  $('groups').replaceChildren(element('p',key==='berlin'?'Mean by marker':powder?'Mean drift from frame 600':'Error by point'));
  for(const {id,avg} of points.sort((a,b)=>a.id.localeCompare(b.id,'en',{numeric:true}))){
    const row=button(null,()=>jump(id),'row');
    row.dataset.id=id;
    const bar=element('span',null,'bar'),fill=element('i');
    fill.style.width=100*avg/max+'%';
    if(!powder && avg>2) fill.className='high';
    bar.append(fill);
    row.append(element('span',groupName(id)),bar,element('span',fmt(avg)));
    $('groups').append(row);
  }
  $('exceptions').replaceChildren();
  if(key==='berlin' && $('method').value==='direct'){
    $('exceptions').append(element('span','Projection errors above 2 m · jump to frame'));
    data.frames.forEach((f,i)=>f.points.filter(pt=>value(pt)>2).forEach(pt=>{
      const jumpTo=button(''+f.id,()=>seek(i,pt.id));
      jumpTo.title=groupName(pt.id)+' · '+fmt(value(pt));
      $('exceptions').append(jumpTo);
    }));
  }
  $('note').textContent=study.note;
  detail();
}
async function load(){
  const request=++version;
  stop();
  key=location.hash.slice(1);
  if(!Object.hasOwn(studies,key))key='berlin';
  study=studies[key];
  document.querySelector('main').hidden=true;
  $('csv').hidden=true;
  $('failure').hidden=false;
  $('failure').textContent='Loading results…';
  try{
    const response=await fetch(key+'/data');
    const results=await response.json();
    if(request!==version)return;
    if(!response.ok)throw Error(results.error||'Missing results');
    data=results;
    document.title=study.title+' · Flight review';
    $('flights').hidden=!data.has_flights;
    $('csv').href=key+'/results.csv';
    $('csv').hidden=false;
    for(const tab of document.querySelectorAll('nav a')){
      if(tab.hash==='#'+key)tab.setAttribute('aria-current','page');
      else tab.removeAttribute('aria-current');
    }
    for(const name of ['scope','context'])$(name).textContent=study[name];
    $('sourceLink').href=study.url;
    $('study').textContent=study.title;
    $('method').replaceChildren(...Object.entries(study.methods).map(([v,t])=>new Option(t,v)));
    $('screen').style.aspectRatio=data.width+'/'+data.height;
    $('player').hidden=data.frames.length<2;
    $('scrub').max=data.frames.length-1;
    groups=new Map();
    data.frames.forEach((f,i)=>f.points.forEach(pt=>{
      if(!groups.has(pt.id))groups.set(pt.id,[]);
      groups.get(pt.id).push({i,pt});
    }));
    selected=null;
    seek(data.frames.findIndex(f=>f.id===study.start));
    stats();
    $('failure').hidden=true;
    document.querySelector('main').hidden=false;
  } catch(err){
    if(request===version)$('failure').textContent='Unable to load results. '+err.message;
  }
}
$('prev').onclick=()=>seek(index-1);
$('next').onclick=()=>seek(index+1);
$('scrub').oninput=e=>seek(Number(e.target.value));
$('method').onchange=stats;
$('play').onclick=()=>{
  if(timer){stop();return}
  if(index===data.frames.length-1)seek(0);
  $('play').textContent='Pause';
  timer=setInterval(()=>{
    if(index===data.frames.length-1){stop();return}
    seek(index+1,null,true);
  },key==='powder'?120:600);
};
$('photo').onload=()=>{$('photo').hidden=false;$('pins').hidden=false;$('missing').hidden=true};
$('photo').onerror=()=>{$('photo').hidden=true;$('pins').hidden=true;$('missing').hidden=false};
window.addEventListener('hashchange',load);
load();
