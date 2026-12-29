// Run via run_browser_review.py to verify prediction-only review, comparisons and area visits.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {chromium} = require('playwright');
const [url, mode, preview] = process.argv.slice(2);
const real = mode === 'real';
const native = 'C:/Program Files/Google/Chrome/Application/chrome.exe';

async function test(){
  assert.equal(new URL(url).hostname, '127.0.0.1');
  const browser = await chromium.launch({
    executablePath:process.env.CHROME_PATH || (fs.existsSync(native)?native:undefined)
  });
  try {
    const p = await browser.newPage({viewport:{width:1440,height:1020},acceptDownloads:true});
    p.setDefaultTimeout(9000);
    const errors=[];
    p.on('pageerror',e=>errors.push(e.message));
    p.on('response',res=>{if(res.status()>=400)errors.push(res.url())});
    const find=s=>p.locator(s);
    const click=sel=>find(sel).click();
    const checkFrame=id=>find('#video[data-frame="'+id+'"]').waitFor();
    async function checkWidth(){
      for (const width of [320,390,768,1024,1440]){
        await p.setViewportSize({width,height:1020});
        assert.ok(await p.evaluate(()=>innerWidth>=document.documentElement.scrollWidth),
          'Page overflow at '+width);
      }
    }
    const clip=real?'cam3_1':'cam3_2';
    for(const pilot of ['baseline','review']){
      await p.goto(url+'clips/'+clip+'/?pilot='+pilot+'&track=76&frame=2');
      await checkFrame(2);
      assert.equal(await find('#reviewTab').isHidden(),pilot==='baseline');
      assert.equal(await find('#category').inputValue(),'car');
      assert.equal(await find('#query').inputValue(),'76');
      assert.ok(await find('#clipSelect').isDisabled());
      assert.ok(await find('#swapView').isHidden() && await find('#compareSize').isHidden());
      assert.match(await find('#selection').innerText(),/#76/);
    }
    await p.goto(url+'clips/'+clip+'/?track=76&frame=2&ref=999');
    await checkFrame(2);
    await checkWidth();
    assert.match(await find('#selection').innerText(),/#76/);
    assert.match(await find('#reviewNote').innerText(),/Predictions only/);
    assert.doesNotMatch(await find('body').innerText(),/Matched pairs|Reference ID|Position error|Largest error|GPS|latitude|longitude/i);
    for(const id of ['refBoxes','marker','bookmark','marksTab','maxError','evaluationNote'])
      assert.ok(await find('#'+id).isHidden(),id);
    await click('#compareProjection');
    assert.match(await find('#projectionData').innerText(),/Position shift/);
    if(!real)assert.match(await find('#projectionData').innerText(),/0\.500 m/);
    await click('#compareProjection');
    await click('#filters');
    await find('#query').fill('76');
    await find('#category').selectOption('car');
    await click('#filters');
    await click('#reviewTab');
    assert.equal(await find('#episodes [data-kind=class]').count(),0);
    await click('#classChanges');
    assert.ok(await find('#episodes [data-kind=class]').count()>=2);
    const event='#episodes [data-kind=filter][data-first="'+(real?3:2)+'"][data-last="'+(real?4:3)+'"]';
    assert.match(await find(event).innerText(),/Hidden by class/);
    await click(event+' button:has-text("Preview")');
    await checkFrame(real?3:2);
    assert.equal(await find('#category').inputValue(),'car');
    assert.equal(await find('#query').inputValue(),'76');
    assert.ok(await p.evaluate(()=>imageBoxes.some(b=>b.id===76 && b.t.class==='van')));
    if (preview) await p.screenshot({path:preview,fullPage:true});
    await click('#next');
    await checkFrame(real?4:3);
    assert.ok(await find('#endPreview').isVisible());
    await click('#endPreview');
    assert.ok(await p.evaluate(()=>!imageBoxes.some(b=>b.id===76)));
    await click(event+' button:has-text("After")');
    await checkFrame(real?5:4);
    if (!real){
      assert.equal(await find('#episodes [data-kind=gap]').count(),1);
      assert.equal(await find('#episodes [data-kind=position]').count(),1);
      await click('#episodes [data-kind=gap] button:has-text("Frame 6")');
      await checkFrame(6);
      await click('#episodes [data-kind=position] button:has-text("Frame 8")');
      await checkFrame(8);
      await click('#objectTab');
      assert.match(await find('#reason').innerText(),/unavailable/i);
    }
    await click('#filters');
    await click('#bounds summary');
    const bounds = real?[24,6,26,11]:[0,-1,2,1];
    for (const [index,id] of ['west','south','east','north'].entries())
      await find('#'+id).fill(String(bounds[index]));
    await click('#applyBounds');
    await click('#openVisits');
    await find('#visits .logEntry').first().waitFor();
    await checkWidth();
    if (!real) {
      assert.equal(await find('#visits .logEntry').count(),4);
      const first=find('#visits .logEntry').first();
      assert.match(await first.innerText(),/Frames 1–3/);
      assert.match(await first.innerText(),/Arrival 00:00.000 – 00:00.100/);
      assert.match(await first.innerText(),/Departure 00:00.300 – 00:00.400/);
      assert.match(await find('#visits').innerText(),/Arrival unknown \(track absent\)/);
      assert.match(await find('#visits').innerText(),/Arrival unknown \(no position\)/);
      assert.match(await find('#visits').innerText(),/Departure unknown \(clip boundary\)/);
      await first.getByText('Before').click();
      await checkFrame(0);
      assert.ok(await find('#endPreview').isVisible());
      await first.getByText('Last 3').click();
      await checkFrame(3);
      assert.equal(await find('#category').inputValue(),'car');
    }
    const download=p.waitForEvent('download');
    await click('#saveVisits');
    const file=await download;
    const csv=fs.readFileSync(await file.path(),'utf8');
    assert.match(csv,/entry_unbounded_reason/);
    assert.doesNotMatch(csv,/reference|strict|error_m/);
    if (!real) assert.equal(csv.trimEnd().split('\n').length,5);
    await file.delete();
    await click('#clearArea');
    assert.ok(await find('#visitsTab').isHidden());
    await click('#objectTab');
    const source=await find('#sourceFrame').innerText();
    await click('#compareSize');
    await p.waitForURL('**/clips/hi_'+clip+'/?**');
    await find('#video[data-frame]').waitFor();
    assert.doesNotMatch(p.url(),/ref=|track=/);
    assert.equal(await find('#sourceFrame').innerText(),source);
    assert.ok(await find('#selection').isHidden());
    assert.match(await find('#noSelection').innerText(), /Select a track/);
    assert.ok(await find('#viewMessage').isVisible());
    await click('#next');
    await find('#viewMessage').waitFor({state:'hidden'});
    if (real) {
      await p.goto(url+'clips/cam3_3/?track=93&frame=9');
      await checkFrame(9);
      await click('#compareProjection');
      assert.match(await find('#projectionData').innerText(),/0\.519 m/);
    }
    const initial=await find('#sourceFrame').innerText();
    await click('#swapView');
    await p.waitForURL('**/clips/*cam4_*/?**');
    await find('#video[data-frame]').waitFor();
    assert.equal(await find('#sourceFrame').innerText(),initial);
    assert.ok(await find('#selection').isHidden());
    await find('#rows .name').first().click();
    await find('#viewMessage').waitFor({state:'hidden'});
    if (real) {
      // Retain the inspected ID when a category excludes its whole track.
      await click('#reviewTab');
      await click('#filters');
      const id=await p.evaluate(()=>chosen);
      const excluded=await p.evaluate(()=>{
        const seen=new Set(records.get(chosen).items.map(t=>t.class));
        return [...$('category').options].find(o=>o.value && !seen.has(o.value))?.value;
      });
      assert.ok(excluded);
      await find('#category').selectOption(excluded);
      assert.equal(await p.evaluate(()=>chosen),id);
      assert.ok(await find('#episodes [data-kind=filter]').count()>0);
    }
    assert.deepEqual(errors,[]);
    console.log('Review UI passed ('+mode+'): preview, class, gaps, sensitivity, visits, CSV, paired frames and mobile widths.');
  } finally {
    await browser.close();
  }
}
test().catch(e=>{ console.error(e); process.exitCode=1; });
