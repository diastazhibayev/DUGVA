// Run against an isolated Flight 707 workspace. Only the marker inserted here is removed.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const { randomUUID } = require('node:crypto');
const fs = require('node:fs');

const base = new URL(process.argv[2] || 'http://127.0.0.1:8765/');
assert(['localhost', '127.0.0.1'].includes(base.hostname), 'Use a loopback session');
const nativeChrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const chrome = process.env.CHROME_PATH || (fs.existsSync(nativeChrome) ? nativeChrome : undefined);

async function run() {
  const browser = await chromium.launch({ executablePath: chrome, headless: true });
  const page = await browser.newPage({ viewport: { width: 1366, height: 900 } });
  const errors = [];
  page.on('pageerror', err => errors.push(err.message));
  page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()); });
  page.setDefaultTimeout(15000);
  const get = sel => page.locator(sel);
  const note = 'smoke-' + randomUUID();
  let attemptedSave = false;
  const session = new URL('/api/session', base).href;
  const markers = new URL('/api/markers', base).href;
  const waitFrame = async id => {
    await get('#video[data-frame="' + id + '"]').waitFor();
    assert.equal(await get('#seek').inputValue(), String(id));
    assert.equal(await get('#frame').inputValue(), String(id));
  };
  async function go(id) {
    await get('#frame').fill(String(id));
    await get('#frame').press('Enter');
    await waitFrame(id);
  }
  async function snapshot() {
    return (await page.request.get(markers)).json();
  }
  try {
    const source = await (await page.request.get(session)).json();
    assert.equal(source.frames.length, 300);
    assert.deepEqual(source.tracks.map(t => t.tracking_id).sort(), [1,2]);
    const car = id => source.tracks.find(t => t.tracking_id === id);
    await page.goto(base.href);
    await waitFrame(0);
    assert.equal(await get('.trackRow').count(), 2);
    assert.match(await get('#metrics').innerText(), /Position error/);
    assert.match(await get('#metrics').innerText(), /ellipse semi-axes/);
    assert.match(await get('#metrics').innerText(), /E, N/);
    if (process.argv[3]) {
      await page.setViewportSize({width:1440,height:940});
      await page.evaluate(() => document.fonts.ready);
      await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
      await page.screenshot({path:process.argv[3],type:'png',fullPage:true});
      await page.setViewportSize({width:1366,height:900});
    }
    const video = await get('#video').boundingBox();
    const scale = Math.min(video.width/source.meta.width, video.height/source.meta.height);
    const box = source.frames[0].targets.find(t=>t.tracking_id===2).bbox;
    await get('#video').click({ position: {
      x: (video.width + scale*(box.x1+box.x2-source.meta.width))/2,
      y: (video.height + scale*(box.y1+box.y2-source.meta.height))/2
    }});
    assert.match(await get('#selection').innerText(), /#2/);
    for (const id of [1,2]) {
      const pin = get('[data-track="' + id + '"] .pin');
      await pin.click();
      assert.equal(await pin.getAttribute('aria-pressed'),'true');
    }
    await get('#best').click();
    await waitFrame(car(2).best_frame);
    await get('#last').click();
    await waitFrame(car(2).last);
    await get('#first').click();
    await waitFrame(car(2).first);
    await get('#gap').click();
    await waitFrame(car(2).gaps[0][0]);
    assert.match(await get('#reason').innerText(), /Gap/);
    await get('#reason button').last().click();
    await waitFrame(car(2).gaps[0][1]+1);
    await get('[data-track="1"] .name').click();
    assert.match(await get('#selection').innerText(), /#1/);
    await go(150);
    assert.match(await get('#reason').innerText(), /Gap/);
    assert.equal(await get('#metrics').getByText('Coordinates').count(), 0);
    await get('#prev').click();
    await waitFrame(149);
    await get('#next').click();
    await waitFrame(150);
    // Older image response must not replace the latest selected frame.
    let release;
    const hold = new Promise(resolve => { release = resolve; });
    await page.route('**/api/frame/20', async route => { await hold; await route.continue(); });
    const delayed = page.waitForRequest('**/api/frame/20');
    const seek = id => get('#seek').evaluate((el,i)=>{
      el.value=i;
      el.dispatchEvent(new Event('input'));
    }, id);
    await seek(20);
    await delayed;
    await seek(25);
    try { await waitFrame(25); }
    finally { release(); }
    await page.waitForLoadState('networkidle');
    await waitFrame(25);
    await get('#filters').click();
    await get('#category').selectOption(car(2).class);
    assert.equal(await get('.trackRow').count(),2);
    await get('#query').fill('2');
    assert.equal(await get('.trackRow').count(),1);
    assert.match(await get('#selection').innerText(), /#2/);
    await get('#score').fill('100');
    assert.equal(await get('.trackRow').count(),0);
    await get('#score').fill('0');
    await get('#from').fill('20');
    await page.waitForFunction(()=>Number(document.getElementById('seek').value)>=200);
    await get('#criteria button[type=reset]').click();
    await get('[data-track="1"]').waitFor();
    await get('#filters').click();

    await go(0);
    const map = await get('#map').boundingBox();
    const obs=source.frames[80].targets.find(t=>t.tracking_id===2);
    const routePoint=await get('#map').evaluate((canvas,obs)=>{
      const {centreEast,centreNorth,pixelsPerMetre}=canvas.dataset;
      return {
        x: canvas.clientWidth/2+(obs.map_east_m-Number(centreEast))*Number(pixelsPerMetre),
        y: canvas.clientHeight/2-(obs.map_north_m-Number(centreNorth))*Number(pixelsPerMetre)
      };
    },obs);
    await get('#map').click({position:routePoint});
    await page.waitForFunction(()=>Math.abs(Number(document.getElementById('video').dataset.frame)-80)<=3);
    assert.match(await get('#selection').innerText(), /#2/);
    await get('#area').click();
    await page.mouse.move(map.x+32,map.y+24);
    await page.mouse.down();
    await page.mouse.move(map.x+map.width*.55,map.y+map.height*.9,{steps:5});
    await page.mouse.up();
    await get('#clearArea').waitFor();
    assert.match(await get('#extent').innerText(), /E .+ N /);
    await get('#areaFirst').click();
    await get('#clearArea').click();
    assert.equal(await get('.trackRow').count(), 2);

    await go(40);
    await get('#marker').click();
    await get('#video').click();
    await get('#note').fill(note);
    attemptedSave = true;
    await get('#save button[type=submit]').click();
    await get('#marks').getByText(note,{exact:false}).first().waitFor();
    const created=(await snapshot()).find(m=>m.note===note);
    assert(created && created.kind==='point' && created.frame_id===40);
    assert(Math.abs(created.u-source.meta.width/2)<2 && Math.abs(created.v-source.meta.height/2)<2);
    assert(Number.isFinite(created.latitude) && Number.isFinite(created.longitude));
    await page.reload();
    await waitFrame(0);
    await get('#marksTab').click();
    const row=get('[data-marker="'+created.id+'"]');
    await get('#zoomIn').click();
    await get('#zoomIn').click();
    await row.locator('.jump').click();
    await waitFrame(40);
    const centre=await get('#map').evaluate(canvas=>[+canvas.dataset.centreEast,+canvas.dataset.centreNorth]);
    assert.deepEqual(centre,[created.map_east_m,created.map_north_m],'The map should focus on the saved point');
    page.once('dialog', dialog=>dialog.accept());
    await row.locator('.icon').click();
    await row.waitFor({state:'detached'});
    assert(!(await snapshot()).some(m=>m.note===note));
    await go(150);
    await get('#bookmark').click();
    await get('#note').fill(note);
    await get('#save button[type=submit]').click();
    await get('#marks').getByText(note,{exact:false}).first().waitFor();
    const bookmark=(await snapshot()).find(m=>m.note===note);
    assert(bookmark && bookmark.kind==='bookmark' && bookmark.frame_id===150);
    assert(bookmark.u==null && bookmark.v==null && bookmark.latitude==null);
    const saved=get('[data-marker="'+bookmark.id+'"]');
    await go(5);
    await saved.locator('.jump').click();
    await waitFrame(150);
    page.once('dialog', dialog=>dialog.accept());
    await saved.locator('.icon').click();
    await saved.waitFor({state:'detached'});
    assert(!(await snapshot()).some(m=>m.note===note));
    await get('#export').click();
    const link=await get('a[href$="api/export/csv"]').evaluate(a=>a.href);
    const csv=await page.request.get(link);
    assert.equal(csv.status(),200);
    assert.match(csv.headers()['content-disposition'],/observations\.csv/);
    assert.match(await csv.text(),/^run_id,source_id,frame_id,/);
    await page.keyboard.press('Escape');

    await page.setViewportSize({width:375,height:812});
    await page.reload();
    await waitFrame(0);
    await get('#next').click();
    await waitFrame(1);
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
    await get('#play').click();
    await page.waitForFunction(()=>Number(document.getElementById('seek').value)>1);
    await get('#play').click();
    assert.deepEqual(errors,[]);
    // Simulate a missing initial image with an invalid PNG response.
    await page.route('**/api/frame/0',route=>route.fulfill({contentType:'image/png',body:'invalid image'}));
    await page.reload();
    await get('#failure').waitFor();
    assert(await get('main').isHidden());
    assert.deepEqual(errors,[]);
    console.log('Flight 707 review passed: selection, pins, gaps, seeks, filters, map, marker, bookmark, export, mobile.');
  } catch (err) {
    console.error(errors, await get('#failure').textContent({timeout:500}).catch(()=>null));
    throw err;
  } finally {
    try {
      for (const row of (attemptedSave ? await snapshot() : [])) {
        if (row.note===note) await page.request.delete(markers+'/'+row.id);
      }
    } finally {
      await browser.close();
    }
  }
}
run().catch(err=>{ console.error(err);process.exitCode=1; });
