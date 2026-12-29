// Run via run_browser_edges.py. Every URL points to a temporary SQLite run.
const assert = require('node:assert/strict');
const { existsSync } = require('node:fs');
const { chromium } = require('playwright');
const [missing, map, video] = process.argv.slice(2);
const native = 'C:/Program Files/Google/Chrome/Application/chrome.exe';

async function run() {
  for (const url of [missing, map, video]) assert.equal(new URL(url).hostname, '127.0.0.1');
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH || (existsSync(native) ? native : undefined)
  });
  try {
    const page = await browser.newPage({viewport: {width: 1400, height: 920}});
    page.setDefaultTimeout(7000);
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    const get = sel => page.locator(sel);

    const first = page.waitForResponse(missing + 'api/frame/0');
    await page.goto(missing);
    assert.equal((await first).status(), 404);
    await get('#failure').waitFor();
    assert(await get('main').isHidden());

    await page.goto(map);
    await get('#video[data-frame="0"]').waitFor();
    const changed = page.waitForResponse(map + 'api/frame/1');
    await get('#next').click();
    assert.equal((await changed).status(), 409);
    await get('#message').waitFor();
    assert.equal(await get('#video').getAttribute('data-frame'), '0');
    assert.equal(await get('#seek').inputValue(), '0');

    // The first track lies exactly at the lower-left corner. The second is outside.
    await get('#filters').click();
    await get('#bounds summary').click();
    for (const [k, v] of Object.entries({west: 5, south: 10, east: 7, north: 12}))
      await get('#' + k).fill(String(v));
    await get('#applyBounds').click();
    assert.equal(await get('.trackRow').count(), 1);
    assert.equal(await get('.trackRow').getAttribute('data-track'), '1');
    await get('#filters').click();
    await get('#clearArea').click();
    await get('#zoomIn').click();
    await get('#marksTab').click();
    await get('#marks .jump').click();
    await get('#video[data-frame="2"]').waitFor();
    assert.deepEqual(await get('#map').evaluate(c => [+c.dataset.centreEast, +c.dataset.centreNorth]), [25, 45]);

    await page.goto(video);
    await get('#video[data-frame="0"]').waitFor();
    assert.equal(await get('.trackRow').count(), 0);
    assert(await get('#area').isDisabled());
    await get('#marker').click();
    await get('#video').click();
    const note = '<b>Проверка</b> & 📍';
    await get('#note').fill(note);
    const posted = page.waitForResponse(video + 'api/markers');
    await get('#save button[type=submit]').click();
    const marker = await (await posted).json();
    assert.equal(marker.latitude, null);
    assert.equal(marker.longitude, null);
    assert(marker.geolocation_error && Number.isFinite(marker.u) && Number.isFinite(marker.v));
    assert.equal(marker.note, note);
    await get('#marks .jump').waitFor();
    await page.reload();
    await get('#video[data-frame="0"]').waitFor();
    await get('#marksTab').click();
    assert((await get('#marks').innerText()).includes(note));
    assert.equal(await get('#marks b').count(), 0);
    assert.deepEqual(errors, []);
    console.log('Browser edge cases passed: 404, 409, EN bounds, marker focus, no telemetry or ID, saved note.');
  } finally {
    await browser.close();
  }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
