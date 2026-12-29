// Run against public.py or the flight collection with prepared study frames.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const { chromium } = require('playwright');

async function check() {
  const url = new URL('/public/#berlin', process.argv[2]);
  assert.equal(url.hostname, '127.0.0.1');
  const chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH || (fs.existsSync(chrome) ? chrome : undefined)
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
    page.setDefaultTimeout(6000);
    const errors = [];
    page.on('pageerror', err => errors.push(String(err)));
    page.on('response', r => { if (r.status() >= 400) errors.push(r.url()); });
    const get = s => page.locator(s);
    const text = s => get(s).innerText();
    const photo = path => get('#photo[src="'+path+'.jpg"]:visible').waitFor();
    async function verifyStudy(id, frame, n, csv) {
      await photo(id+'/'+frame);
      assert.equal(await get('#pins button').count(), n);
      assert.equal(await get('nav a[aria-current="page"]').getAttribute('href'), '#'+id);
      const [download] = await Promise.all([page.waitForEvent('download'), get('#csv').click()]);
      assert.equal(download.suggestedFilename(), id+'-'+csv);
      assert.equal(await download.failure(), null);
      for (const width of [320, 390, 768, 1366]) {
        await page.setViewportSize({ width, height: 768 });
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), id+' '+width);
      }
    }
    await page.goto(url.href);
    await verifyStudy('berlin', 700, 2, 'errors.csv');
    assert.match(await text('#stats'), /0\.878 m[\s\S]+59 \/ 63/);
    assert.deepEqual(await get('#exceptions button').allTextContents(), ['700','1000','2400','7300']);
    await get('#exceptions button').first().click();
    assert.equal(await text('#detail strong'), 'Marker 7');
    await get('#detail button').click();
    await photo('berlin/800');
    await get('#exceptions button').nth(2).click();
    await photo('berlin/2400');
    assert.match(await text('#detail'), /2\.520 m error/);
    await get('#method').selectOption('gps');
    assert.match(await text('#detail'), /Drone GPS/);
    assert.match(await text('#stats'), /2\.591 m/);
    await get('a[href="#kim"]').click();
    await verifyStudy('kim', 0, 9, 'points.csv');
    assert.ok(await get('#player').isHidden());
    assert.match(await text('#stats'), /2\.142 m/);
    await get('#method').selectOption('homography_loo');
    assert.match(await text('#stats'), /0\.061 m/);
    assert.match(await text('#detail'), /0\.043 m error/);
    assert.doesNotMatch(await text('#detail'), /318863\.178/);
    await get('#pins button').last().click();
    assert.equal(await text('#detail strong'), 'GCP 9');
    await get('a[href="#powder"]').click();
    await verifyStudy('powder', 720, 6, 'pavement.csv');
    assert.match(await text('#stats'), /0\.393 m/);
    await get('#method').selectOption('registered');
    assert.match(await text('#stats'), /0\.035 m/);
    await get('#scrub').fill('0');
    await photo('powder/600');
    assert.match(await text('#detail'), /Baseline frame/);
    await get('#play').click();
    await page.waitForFunction(() => Number(document.querySelector('#scrub').value) > 1);
    await get('#play').click();
    await get('a[href="#berlin"]').click();
    await photo('berlin/700');
    assert.deepEqual(errors, []);
    console.log('Public datasets: frames, markers, methods, playback, CSV and viewport checks passed.');
  } finally {
    await browser.close();
  }
}

check().catch(err => { console.error(err); process.exitCode = 1; });
