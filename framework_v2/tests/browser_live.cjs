// Run via run_browser_live.py on a throwaway local camera fixture.
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const {existsSync} = require('node:fs');
const [base, preview] = process.argv.slice(2);

(async () => {
  assert.equal(new URL(base).hostname, '127.0.0.1');
  const win = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH || (existsSync(win) ? win : undefined)
  });
  try {
    const page = await browser.newPage({viewport:{width:1400,height:940}});
    page.setDefaultTimeout(6000);
    const errors=[];
    page.on('pageerror', e=>errors.push(e.message));
    await page.goto(base);
    await page.locator('#picture[data-source-frame="255"]').waitFor();
    assert.equal(await page.innerText('#frame'),'255');
    assert.equal(await page.innerText('#fps'),'10.2 fps');
    assert.equal(await page.innerText('#latency'),'43.2 ms');
    assert.equal(await page.innerText('#skipped'),'5');
    assert.equal(await page.innerText('#located'),'2 / 3');
    const rows=await page.innerText('#targets');
    assert.match(rows,/Car #4/);
    assert.match(rows,/40.100000, 10.199000/);
    assert.match(rows,/-3.21, 4.67/);
    assert.match(rows,/Unavailable/);
    assert.equal(await page.locator('button, input, form').count(),0);
    if (preview) await page.screenshot({path:preview,fullPage:true});
    for (const width of [320,390,768,1080]) {
      await page.setViewportSize({width,height:800});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
    }
    await page.locator('#status[data-state=idle]').waitFor();
    await page.route('**/api/latest*',route=>route.abort());
    await page.locator('#status[data-state=lost]').waitFor();
    assert.equal(await page.innerText('#frame'),'255');
    assert.deepEqual(errors,[]);
    console.log('Live preview passed: boxes, ID, coordinates, latency, skipped frames, mobile, stale and disconnected.');
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
