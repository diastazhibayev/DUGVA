const assert = require('node:assert/strict');
const fs = require('node:fs');
const { chromium } = require('playwright');

async function run() {
  const url = new URL(process.argv[2]);
  assert.equal(url.hostname, '127.0.0.1');
  const native = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH || (fs.existsSync(native) ? native : undefined)
  });
  const page = await browser.newPage({viewport: {width: 1440, height: 1080}});
  const errors = [];
  page.on('pageerror', error => errors.push(String(error)));
  page.on('response', response => {
    if (response.status() >= 400) errors.push(response.url()+' '+response.status());
  });
  page.setDefaultTimeout(12000);
  const get = s => page.locator(s);
  const frame = i => get('#video[data-frame="'+i+'"]').waitFor();
  const go = async i => {
    await get('#frame').fill(String(i));
    await get('#frame').press('Enter');
    await frame(i);
  };
  try {
    await page.goto(url.href);
    await frame(0);
    assert.equal(await get('html').getAttribute('lang'), 'en');
    assert.doesNotMatch(await get('#clipSelect').textContent(), /\p{Script=Cyrillic}/u);
    assert.equal(page.url(), url+'clips/new_1080/');
    const ids = await get('#clipSelect option').evaluateAll(xs => xs.map(x => x.value));
    assert.equal(new Set(ids).size,24);
    assert.equal(await get('#dimensions').textContent(),'1920 × 1080');
    assert.equal(await get('.trackRow').count(),2);
    assert.match(await get('#metrics').innerText(), /Position error/);
    assert.match(await get('#metrics').innerText(), /ellipse semi-axes/);
    if (process.argv[3]) {
      await page.evaluate(() => document.fonts.ready);
      await page.screenshot({path:process.argv[3],fullPage:true});
    }
    await go(150);
    assert.match(await get('#metrics').innerText(), /Coordinates/);
    const start=Date.now();
    await get('#play').click();
    await page.waitForFunction(() => +document.getElementById('video').dataset.frame >= 170);
    await get('#play').click();
    console.log('Full HD playback for 20 frames (ms)', Date.now()-start);
    for (const id of ids) {
      if (id !== ids[0]) {
        await get('#clipSelect').selectOption(id);
        await page.waitForURL(url+'clips/'+id+'/');
        await frame(0);
      }
      assert.equal(await get('#clipSelect').inputValue(), id);
      // Reproduce both examples in the proposal from the saved observations.
      if (id === 'new_360') {
        await get('[data-track="3"] .name').click();
        await get('#best').click();
        await frame(228);
        assert.equal(await get('#selection').textContent(), 'Van #3');
        const metrics = await get('#metrics').innerText();
        for (const value of ['73.5%', 'No reference match', 'Horizontal range to UAV', '39.42 m']) {
          assert(metrics.includes(value), 'Missing metric: '+value);
        }
      }
      if (id === 'height65_1') {
        await get('[data-track="1"] .name').click();
        for (const i of [38, 39, 40]) {
          await go(i);
          assert.equal(await get('#selection').textContent(), i === 39 ? 'Van #1' : 'Car #1');
          assert.equal((await get('#metrics').innerText()).includes('No reference match'), i === 39);
        }
      }
      const last = id.startsWith('new_') ? 299 : 59;
      assert.equal(await get('#seek').getAttribute('max'),String(last));
      await go(last);
      if (last === 59) assert.match(await get('#frame').getAttribute('title'),/89$/);
      const csv = await get('a[href$="api/export/csv"]').evaluate(a=>a.href);
      assert.equal(csv, url+'clips/'+id+'/api/export/csv');
      assert.equal((await page.request.get(csv)).status(),200);
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
      assert(await get('#failure').isHidden());
    }
    await page.setViewportSize({width:375,height:812});
    await get('#clipSelect').selectOption('sunset_1');
    await page.waitForURL(url+'clips/sunset_1/');
    await frame(0);
    assert(await get('#clipSelect').isVisible());
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
    await page.goBack();
    await frame(0);
    assert.equal(await get('#clipSelect').inputValue(),ids.at(-1));
    assert.deepEqual(errors,[]);
    console.log('All 24 clips opened, seeks, CSV, playback and mobile switching passed.');
  } finally {
    await browser.close();
  }
}
run().catch(err=>{ console.error(err); process.exitCode=1; });
