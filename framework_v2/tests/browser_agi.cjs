// Smoke test a running AGI-Coop viewer, including read-only controls and navigation.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

async function run(){
  const url = new URL(process.argv[2]);
  assert.equal(url.hostname,'127.0.0.1');
  const chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
  const work=path.join(__dirname,'..','.work');
  fs.mkdirSync(work,{recursive:true});
  const downloads=fs.mkdtempSync(path.join(work,'agi-download-'));
  const browser = await chromium.launch({
    downloadsPath:downloads,
    executablePath:process.env.CHROME_PATH || (fs.existsSync(chrome) ? chrome : undefined)
  });
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    const errors=[];
    page.on('pageerror', err=>errors.push(String(err)));
    page.on('response', r=>{if(r.status()>=400)errors.push(r.url()+' '+r.status())});
    page.setDefaultTimeout(15000);
    const get=s=>page.locator(s);
    const wait=()=>get('#video[data-frame]').waitFor();
    const frame=f=>get('#video[data-frame="'+f+'"]').waitFor();
    const choose=async id=>{
      await get('#clipSelect').selectOption(id);
      await page.waitForURL('**/clips/'+id+'/');
      await wait();
    };
    const checkWidth=async(width)=>{
      await page.setViewportSize({width,height:1000});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'Overflow at '+width);
    };
    await page.goto(url.href);
    await wait();
    assert.ok(await get('#agiSummary').isVisible());
    assert.ok(await get('#marker').isHidden());
    assert.ok(await get('#marksTab').isHidden());
    assert.ok(await get('#bookmark').isHidden());
    assert.match(await get('#mapMode').innerText(),/local X\/Y/);
    assert.match(await get('#metrics').innerText(),/Estimated X, Y/);
    assert.doesNotMatch(await get('#metrics').innerText(),/flight origin|m N|from UAV|latitude/i);
    assert.ok(await get('#video').getAttribute('data-frame'));
    if(process.argv[3])await page.screenshot({path:process.argv[3],fullPage:true});
    for(const width of [320,390,768,1024,1366]) await checkWidth(width);
    const active = await get('#clipSelect').inputValue();
    const session = await (await page.request.get(new URL('api/session',page.url()).href)).json();
    const summary = session.meta.summary;
    assert.equal(await get('#video').getAttribute('data-frame'),String(session.meta.start_frame));
    assert.match(await get('#clipStats').innerText(),new RegExp(String(summary.n_pairs)));
    const box=await page.evaluate(()=>{
      const b=imageBoxes.toReversed().find(b=>b.id!==chosen && b.t.evaluation &&
        boxAt(b.x+b.width/2,b.y+b.height/2)===b);
      return {id:b.id,x:b.x+b.width/2,y:b.y+b.height/2};
    });
    await get('#video').click({position:{x:box.x,y:box.y}});
    const selected=async id=>{
      assert.ok((await get('#selection').innerText()).endsWith('#'+id));
      const row=get('.trackRow[data-track="'+id+'"].chosen');
      assert.equal(await row.count(),1);
      assert.ok(await row.evaluate(el=>{
        const parent=el.parentNode.getBoundingClientRect(),rect=el.getBoundingClientRect();
        return rect.top>=parent.top-1 && rect.bottom<=parent.bottom+1;
      }));
    };
    await selected(box.id);
    assert.match(await get('#video').getAttribute('title'),/m error/);
    const scale=async()=>Number(await get('#map').getAttribute('data-pixels-per-metre'));
    const original=await scale();
    await get('#focusTrack').click();
    assert.ok(await scale()>original);
    await get('#resetMap').click();
    assert.equal(await scale(),original);
    await get('#zoomIn').click();
    assert.ok(await scale()>original);
    await get('#zoomOut').click();
    const dot=await page.evaluate(()=>dots.find(p=>p.id!==chosen && p.fid===current.frame_id));
    await get('#map').click({position:{x:dot.x,y:dot.y}});
    await selected(dot.id);
    assert.equal(await get('#video').getAttribute('data-frame'),String(session.meta.start_frame));
    await get('#filters').click();
    await get('#query').fill(String(box.id));
    assert.equal(await get('#rows .name').count(),1);
    await selected(box.id);
    await get('#query').fill('');
    await get('#filters').click();
    await get('#ids').click();
    assert.equal(await get('#ids').getAttribute('aria-pressed'),'true');
    await get('#refBoxes').click();
    assert.equal(await get('#refBoxes').getAttribute('aria-pressed'),'true');
    if (summary.n_pairs>0) {
      const worst = session.frames.flatMap(f=>f.targets.map(t=>({...t,frame_id:f.frame_id})))
        .filter(t=>Number.isFinite(t.evaluation?.error_m))
        .sort((a,b)=>b.evaluation.error_m-a.evaluation.error_m)[0];
      if (worst) {
        await get('#maxError').click();
        await frame(worst.frame_id);
        assert.match(await get('#metrics').innerText(),new RegExp(worst.evaluation.error_m.toFixed(3)+' m'));
      }
    }
    await get('#seek').fill('0');
    await frame(0);
    await get('#next').click();
    await frame(1);
    await get('#prev').click();
    await frame(0);
    await get('#play').click();
    await page.waitForFunction(()=>Number(document.querySelector('#video').dataset.frame)>=2);
    if(await get('#play').getAttribute('title')==='Pause (Space)') await get('#play').click();
    await get('#export').click();
    assert.equal(await get('#downloadDialog a:visible').count(),2);
    for (const type of ['csv','jsonl']) {
      const [download]=await Promise.all([page.waitForEvent('download'),
        get('a[href$="/'+type+'"]').click()]);
      assert.equal(download.suggestedFilename(),active+'.'+type);
      assert.equal(await download.failure(),null,'Failed download: '+type);
      assert.ok(fs.statSync(await download.path()).size>0);
      await download.delete();
    }
    await page.keyboard.press('Escape');
    if (session.meta.compare_key) {
      const at=await get('#video').getAttribute('data-frame');
      const source=await get('#sourceFrame').innerText();
      await get('#compareSize').click();
      await page.waitForURL(u=>u.pathname==='/clips/'+session.meta.compare_key+'/' && u.searchParams.get('frame')===at);
      await frame(at);
      assert.equal(await get('#sourceFrame').innerText(),source);
      const ref=new URL(page.url()).searchParams.get('ref');
      if (ref!=null) {
        const hit=await page.evaluate(ref=>current.targets.find(
          p=>p.evaluation && String(p.evaluation.reference_id)===ref)?.tracking_id,ref);
        if (hit!=null) await selected(hit);
      }
    }
    for (const c of session.clips) {
      if(await get('#clipSelect').inputValue()!==c.id) await choose(c.id);
      else if(new URL(page.url()).search) {
        await page.goto(new URL('/clips/'+c.id+'/',url).href);
        await wait();
      }
      await get('#track .summary').waitFor();
      assert.ok(await get('#failure').isHidden());
      if (c.id.endsWith('_1')) assert.ok(await get('#swapView').isHidden());
      if (c.id.startsWith('nms_')) {
        assert.match(await page.title(),/Shared NMS/);
        assert.ok(await get('#compareSize').isHidden());
      }
      assert.ok(await get('#rows .name').count()>0);
      const last = Number(await get('#seek').getAttribute('max'));
      await get('#seek').fill(String(last));
      await frame(last);
    }
    // Interval 2 has both shared vehicles and vehicles annotated in only one view.
    for (const prefix of ['', 'hi_', 'nms_']) {
      const from=prefix+'cam3_2',to=prefix+'cam4_2';
      if (![from,to].every(k=>session.clips.some(c=>c.id===k))) continue;
      const link=k=>new URL('/clips/'+k+'/',url);
      const record=async(k,id)=>(await page.request.get(new URL('api/record/'+id,link(k)).href)).json();
      const swap=async(k,id,ref)=>{
        await get('#swapView').click();
        await page.waitForURL(u=>u.pathname===link(k).pathname);
        await frame(id);
        assert.equal(new URL(page.url()).searchParams.get('ref'),String(ref));
      };
      const checked=new Set();
      for (const id of [0,40]) {
        const [a,b]=await Promise.all([record(from,id),record(to,id)]);
        assert.equal(a.source_id,b.source_id);
        for (const obs of a.targets) {
          const ref=obs.evaluation?.reference_id;
          if (ref==null) continue;
          const other=b.targets.find(o=>o.evaluation?.reference_id===ref);
          const annotated=b.references.some(r=>r.id===ref);
          const category=other?'found':annotated?'untracked':'missing';
          if (checked.has(category)) continue;
          checked.add(category);
          await page.goto(link(from).href+'?frame='+id+'&track='+obs.tracking_id);
          await frame(id);
          await selected(obs.tracking_id);
          await swap(to,id,ref);
          if (other) {
            await selected(other.tracking_id);
            assert.ok(await get('#viewMessage').isHidden());
          } else {
            assert.ok(await get('#track').isHidden());
            assert.ok(await get('#viewMessage').isVisible());
            assert.match(await get('#viewMessage').innerText(),annotated?/No track matches/:/absent from the annotations/);
          }
          await swap(from,id,ref);
          await selected(obs.tracking_id);
        }
      }
      assert.ok(checked.has('found') && checked.has('missing'));
      console.log('View switching '+from+' / '+to+': '+[...checked].join(', '));
    }
    assert.deepEqual(errors,[]);
    console.log('AGI-Coop OK: '+session.clips.length+' clips, overlays, errors, playback, local map, exports and mobile layout.');
  }finally{
    await browser.close();
    fs.rmdirSync(downloads);
  }
}
run().catch(e=>{console.error(e);process.exitCode=1;});
