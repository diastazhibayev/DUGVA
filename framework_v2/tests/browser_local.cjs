'use strict';
const {chromium} = require('playwright');
const assert = require('node:assert/strict');

(async () => {
  const [base, preview] = process.argv.slice(2);
  const browser = await chromium.launch({channel:'chrome', headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1420,height:950}});
    page.setDefaultTimeout(7000);
    const errors=[];
    page.on('pageerror',err=>errors.push(err.message));
    await page.goto(base+'local_area.html');
    const get=id=>page.locator('#'+id);
    const dims=async fid=> {
      await page.waitForFunction(id=>{
        const pic=document.getElementById('photo');
        return pic.src.endsWith('/'+id) && pic.complete && pic.naturalWidth===320;
      },fid);
      const box = await get('photo').boundingBox();
      const scale=Math.min(box.width/320,box.height/180);
      return {scale,x:box.x+(box.width-scale*320)/2,y:box.y+(box.height-scale*180)/2};
    };
    async function mark(fid) {
      const b=await dims(fid);
      const points=[[40,30],[280,30],[280,150],[40,150],[100,70],[220,110]];
      for(const [u,v] of points){
        await page.mouse.click(b.x+(u+.5+2*fid)*b.scale,b.y+(v+.5+fid)*b.scale);
      }
      assert.equal(await get('count').innerText(),'6 / 6');
    }
    await mark(0);
    await page.locator('#rectangle summary').click();
    await get('length').fill('24');
    await get('depth').fill('12');
    await get('fill').click();
    for (const [id,value] of Object.entries({XE:6,YE:4,XF:18,YF:8,limit:.25})) {
      await get(id).fill(String(value));
    }
    await get('rectified').check();
    await get('track').check();
    await get('frame').fill('5');
    await get('frame').press('Tab');
    await mark(5);
    await get('verify').click();
    await page.waitForSelector('#results button');
    assert.match(await get('feedback').innerText(),/2 of 2/);
    await page.mouse.move(1,1);
    if (preview) await page.screenshot({path:preview,fullPage:true});
    const download=page.waitForEvent('download');
    await get('save').click();
    const file=await (await download).path();
    await get('XF').fill('19');
    assert.equal(await get('launch').isDisabled(),true);
    await get('verify').click();
    await page.waitForSelector('#results button.error');
    assert.match(await get('feedback').innerText(),/0 of 2/);
    page.once('dialog', d=>d.accept());
    await get('loadFile').setInputFiles(file);
    await page.waitForFunction(()=>document.getElementById('feedback').textContent.includes('Setup loaded'));
    await get('verify').click();
    await page.waitForSelector('#results button');
    assert.match(await get('feedback').innerText(),/2 of 2/);
    await page.setViewportSize({width:380,height:780});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
    await get('launch').click();
    await page.waitForURL(/\?job=/);
    const jobId=new URL(page.url()).searchParams.get('job');
    await get('jobs').getByRole('link',{name:'Open result'}).waitFor();
    const parentUrl=new URL('/clips/'+jobId+'/',base).href;
    const data=await page.evaluate(async url=>await (await fetch(url)).json(),parentUrl+'api/session');
    assert.ok(data.meta,JSON.stringify(data));
    assert.equal(data.meta.provenance.calibration.checked_frames,4);
    assert.equal(data.frames[3].synchronization.code,'local_check_failed');
    assert.equal(data.frames[6].synchronization.code,'local_tracking_lost');
    await page.setViewportSize({width:1420,height:950});
    await page.goto(parentUrl);
    await page.waitForSelector('#video[data-frame="0"]');
    assert.match(await get('mapMode').textContent(),/local X\/Y/);
    assert.match(await get('metrics').innerText(),/Estimated X, Y/);
    assert.match(await get('metrics').innerText(),/Max\. check point error/);
    assert.ok(await get('workspaceLink').isVisible());
    await get('reviewTab').click();
    await page.waitForSelector('#episodes [data-kind="position"]');
    assert.deepEqual(errors,[]);
    console.log('Local calibration passed, including six marks, failed checks, JSON, mobile and child replay.');
  } finally {await browser.close();}
})().catch(err=>{console.error(err);process.exitCode=1});
