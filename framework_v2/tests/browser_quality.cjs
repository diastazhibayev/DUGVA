// Start with python framework_v2/tests/run_browser_review.py --quality [--real].
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {chromium} = require('playwright');
const [url, mode, preview] = process.argv.slice(2);
const real = mode === 'real';
const chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const layers = ['raw','raised','refined','limited'];
const mapXY = (target, name)=>name==='raw' ? target : target[name==='raised'?'alternative':name];
const leak = /"(?:evaluation|references|reference_id|ref_id|ref_x|ref_y|error_m|in_area|strict|iou|detector_match|ref_boxes)"\s*:/;

async function test() {
  assert.equal(new URL(url).hostname, '127.0.0.1');
  const browser = await chromium.launch({
    downloadsPath:process.env.QUALITY_TEST_DOWNLOADS,
    executablePath:process.env.CHROME_PATH || (fs.existsSync(chrome) ? chrome : undefined)
  });
  try {
    const page = await browser.newPage({viewport:{width:1440, height:960}, acceptDownloads:true});
    page.setDefaultTimeout(15000);
    const errors = [];
    page.on('pageerror', e=>errors.push(e.message));
    page.on('response', r=>{if(r.status()>=400)errors.push(r.url())});
    const find = selector=>page.locator(selector);
    const click = selector=>find(selector).click();
    const layer = value=>find('#qualityLayer').selectOption(value);
    const clip = real ? 'cam3_1' : 'cam3_2';
    const base = url+'clips/'+clip+'/';
    async function navigate(suffix) {
      await page.goto(base+suffix);
      await find('#video[data-frame]').waitFor();
    }
    async function download(selector) {
      const event = page.waitForEvent('download');
      await click(selector);
      const file = await event;
      assert.equal(await file.failure(),null,file.suggestedFilename());
      const contents = fs.readFileSync(await file.path(),'utf8');
      await file.delete();
      return contents;
    }
    for(const pilot of ['baseline','review']) {
      await navigate('?pilot='+pilot+'&track=76&frame=2');
      assert.ok(await find('#qualityControls').isHidden());
      assert.equal(await find('#reviewTab').isHidden(),pilot==='baseline');
      assert.equal(await find('#category').inputValue(),'car');
      assert.deepEqual(await page.evaluate(()=>[qualityLayer,hideFlagged,chosen]),['raw',false,76]);
    }
    await navigate('?track=76&frame=2&ref=999');
    const session = await (await page.request.get(base+'api/session')).json();
    assert.doesNotMatch(JSON.stringify(session),leak);
    const {quality, summary} = session.meta;
    const all = session.frames.flatMap(f=>f.targets);
    assert.equal(all.length,summary.observations);
    assert.equal(quality.flagged,all.filter(t=>t.review_flag).length);
    assert.equal(quality.edge_clipped,all.filter(t=>t.edge_clipped).length);
    assert.equal(quality.refined,all.filter(t=>t.refined).length);
    assert.equal(quality.limited_xy_m,.25);
    assert.ok(all.every(t=>Boolean(t.limited)===Boolean(t.refined)),'Limited coverage differs from refined');
    assert.ok(all.some(t=>t.limited && (t.limited.local_x_m!==t.refined.local_x_m ||
      t.limited.local_y_m!==t.refined.local_y_m)),'No correction was capped');
    if(!real) {
      // The first frame has no symmetric neighbours. A (-0.3, 0.4) m shift is capped at 0.25 m.
      const first = session.frames[0].targets[0];
      assert.ok(Math.abs(first.limited.local_x_m - (first.local_x_m-.15))<1e-9);
      assert.ok(Math.abs(first.limited.local_y_m - (first.local_y_m+.20))<1e-9);
    }
    assert.ok(quality.flagged>0 && quality.refined>0 && quality.offline);
    assert.ok(await find('#qualityControls').isVisible());
    assert.equal(await find('#qualityLayer').inputValue(),'refined');
    assert.deepEqual(await find('#qualityLayer option').evaluateAll(items=>items.map(t=>t.value)),layers);
    assert.equal(await find('#qualityLayer option[value="limited"]').textContent(),'Capped XY shift + smoothing');
    assert.equal(await find('#flagCount').innerText(),'('+quality.flagged+' of '+all.length+')');
    assert.match(await find('#qualityStatus').innerText(),/4 future frames/i);
    assert.doesNotMatch(await find('body').innerText(),/Matched pairs|Reference ID|Position error|Largest error/i);
    const selected = session.frames[2].targets.find(t=>t.tracking_id===76);
    for(const name of layers) {
      await layer(name);
      const expected = mapXY(selected,name);
      assert.ok(expected,'Missing selected '+name+' position');
      if(name==='limited') assert.match(await find('#qualityStatus').innerText(),/4 future frames/i);
      const point = await page.evaluate(()=>{
        const d=dots.find(p=>p.fid===2 && p.id===76);
        return [transform().u(d.x),transform().v(d.y)];
      });
      assert.ok(Math.abs(point[0]-expected.local_x_m)<1e-7 && Math.abs(point[1]-expected.local_y_m)<1e-7);
      const xy = expected.local_x_m.toFixed(2)+' m, '+expected.local_y_m.toFixed(2)+' m';
      assert.ok((await find('#metrics').innerText()).includes(xy),xy);
      if(name==='raw') {
        await click('#compareProjection');
        assert.match(await find('#projectionData').innerText(),/Position shift/);
      } else {
        assert.ok(await find('#projection').isHidden());
        assert.match(await find('#metrics').innerText(),/Shift from road/);
      }
    }
    for(const width of [320,390,768,1024,1440]) {
      await page.setViewportSize({width,height:960});
      const fits = await page.evaluate(()=> document.documentElement.scrollWidth<=innerWidth &&
        [...document.querySelectorAll('#qualityControls label, #qualityLayer, #qualityStatus')].every(el=>{
          const r=el.getBoundingClientRect();
          return r.width>0 && r.x>=0 && r.right<=innerWidth;
        }));
      assert.ok(fits,'Quality controls overflow at '+width);
      if(width===320) {
        await layer('raw');
        await layer('refined');
        await layer('limited');
        await find('#hideFlagged').check();
        await find('#hideFlagged').uncheck();
      }
    }
    await find('#hideEdges').check();
    assert.deepEqual(await page.evaluate(()=>[visible.length,visible.some(t=>t.edge_clipped)]),
      [all.length-quality.edge_clipped,false]);
    await find('#hideEdges').uncheck();
    const flaggedFrame = session.frames.find(f=>f.targets.some(t=>t.review_flag));
    const flagged = flaggedFrame.targets.find(t=>t.review_flag);
    await navigate('?track='+flagged.tracking_id+'&frame='+flaggedFrame.frame_id);
    assert.match(await find('#metrics').innerText(),/Review flag/);
    await layer('limited');
    await find('#hideFlagged').check();
    const shown = await page.evaluate(()=>({
      count:visible.length,
      marked:visible.some(t=>t.review_flag) || imageBoxes.some(b=>b.t.review_flag) ||
        dots.some(d=>records.get(d.id).byFrame.get(d.fid).review_flag)
    }));
    assert.deepEqual(shown,{count:all.length-quality.flagged,marked:false});
    await click('#export');
    assert.ok(await find('#qualityExport').isVisible());
    const text = await download('#downloadDialog a[href$="/csv"]');
    const [header,...rows] = text.trimEnd().split(/\r?\n/);
    assert.equal(rows.length,all.length);
    assert.doesNotMatch(header,/reference|strict|error_m|ref_id|in_area/);
    const names=header.split(',');
    assert.deepEqual(names.slice(-6),['limited_x_m','limited_y_m','edge_clipped',
      'refined_x_m','refined_y_m','review_flag']);
    let flags=0;
    for(const [i,row] of rows.entries()) {
      const cells=row.split(',');
      assert.equal(cells.length,names.length);
      const value=key=>cells[names.indexOf(key)];
      const t=all[i];
      assert.equal(value('edge_clipped'),t.edge_clipped?'1':'0');
      assert.equal(value('review_flag'),t.review_flag ?? '');
      if(t.review_flag) flags++;
      for(const axis of ['x','y']) {
        for(const [column,point] of [['local',t],['alternative',t.alternative],['refined',t.refined],['limited',t.limited]]) {
          const expected = point?.['local_'+axis+'_m'];
          const actual = value(column+'_'+axis+'_m');
          if(expected==null) assert.equal(actual,'');
          else {assert.notEqual(actual,''); assert.equal(Number(actual),expected);}
        }
      }
    }
    assert.equal(flags,quality.flagged);
    const lines = await download('#downloadDialog a[href$="/jsonl"]');
    assert.doesNotMatch(lines,leak);
    assert.deepEqual(lines.trimEnd().split(/\r?\n/).map(r=>JSON.parse(r)),session.frames);
    await page.keyboard.press('Escape');
    await find('#hideFlagged').uncheck();
    assert.equal(await page.evaluate(()=>visible.length),all.length);
    if(preview) await page.screenshot({path:preview,fullPage:true});

    // Change the map layer while the same visit list remains open. Its
    // cached intervals and export must both refer to the selected layer.
    await click('#filters');
    await click('#bounds summary');
    const bounds=real ? [24,6,26,11] : [0,-1,2,1];
    for(const [i,id] of ['west','south','east','north'].entries()) await find('#'+id).fill(String(bounds[i]));
    await click('#applyBounds');
    await click('#openVisits');
    for(const name of layers) {
      await layer(name);
      const expected=[];
      const ends=new Map();
      for(const f of session.frames) {
        for(const t of f.targets) {
          const xy=mapXY(t,name) ?? t;
          const x=xy.local_x_m,y=xy.local_y_m;
          if(x==null || y==null || x<bounds[0] || y<bounds[1] || x>bounds[2] || y>bounds[3])continue;
          if(ends.get(t.tracking_id)!==f.frame_id-1) expected.push([t.tracking_id,f.frame_id,x,y]);
          ends.set(t.tracking_id,f.frame_id);
        }
      }
      assert.ok(expected.length>0);
      assert.equal(await find('#visits .logEntry').count(),expected.length,'Visit count '+name);
      const csv=await download('#saveVisits');
      const parse=s=>s.slice(1,-1).split('","');
      const [labels,...entries]=csv.trimEnd().split(/\r?\n/).map(parse);
      assert.equal(entries.length,expected.length);
      const expectedByKey=new Map(expected.map(([tid,fid,x,y])=>[tid+':'+fid,[x,y]]));
      for(const row of entries) {
        const get=key=>row[labels.indexOf(key)];
        assert.equal(get('map_layer'),name);
        const key=get('track_id')+':'+get('first_inside_frame');
        assert.deepEqual([Number(get('first_inside_x_m')),Number(get('first_inside_y_m'))],
          expectedByKey.get(key),'Visit origin '+key+' in '+name);
        expectedByKey.delete(key);
      }
      assert.equal(expectedByKey.size,0);
    }
    await click('#clearArea');
    await layer('raised');
    await find('#hideEdges').check();
    await click('#compareSize');
    await page.waitForURL('**/clips/hi_'+clip+'/?**');
    await find('#video[data-frame]').waitFor();
    assert.ok(await find('#qualityControls').isVisible());
    assert.equal(await find('#qualityLayer').inputValue(),'raised');
    assert.ok(await find('#hideEdges').isChecked());
    assert.ok(await find('#selection').isHidden());
    await layer('limited');
    await click('#compareSize');
    await page.waitForURL('**/clips/'+clip+'/?**');
    await find('#video[data-frame]').waitFor();
    assert.equal(new URL(page.url()).searchParams.get('layer'),'limited');
    assert.equal(await find('#qualityLayer').inputValue(),'limited');
    assert.ok(await find('#hideEdges').isChecked());
    assert.ok(await find('#selection').isHidden());
    assert.deepEqual(errors,[]);
    console.log('Quality browser passed ('+mode+'): 4 map layers, masks, pilot, CSV, JSONL, visits, recording switch, no labels and 320 px.');
  } finally {
    await browser.close();
  }
}
test().catch(e=>{console.error(e);process.exitCode=1;});
