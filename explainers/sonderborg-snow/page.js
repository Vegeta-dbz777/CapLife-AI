// open index.html in headless Chromium (SwiftShader), with three.js and the font served locally
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
const ROOT = __dirname;
const latin = path.join(ROOT, 'node_modules/@fontsource/oswald/files/oswald-latin-700-normal.woff2');
const latinExt = path.join(ROOT, 'node_modules/@fontsource/oswald/files/oswald-latin-ext-700-normal.woff2');
const CSS = `@font-face{font-family:'Oswald';font-weight:400 700;src:url(https://fonts.gstatic.com/local/oswald-latin.woff2) format('woff2');unicode-range:U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+2000-206F,U+2074,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD;}
@font-face{font-family:'Oswald';font-weight:400 700;src:url(https://fonts.gstatic.com/local/oswald-latin-ext.woff2) format('woff2');unicode-range:U+0100-024F,U+0259,U+1E00-1EFF,U+2020,U+20A0-20AB,U+20AD-20CF,U+2113,U+2C60-2C7F,U+A720-A7FF;}`;
async function open({ samples = 2, query = '' } = {}) {
  const browser = await chromium.launch({ args: ['--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage({ viewport: { width: 1920, height: 1136 } });
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') console.log('[' + m.type() + ']', m.text().slice(0, 400)); });
  page.on('pageerror', (e) => console.log('[pageerror]', e.message, (e.stack || '').split('\n').slice(0, 4).join(' | ')));
  await page.route('https://cdn.jsdelivr.net/**', (r) => r.fulfill({ path: path.join(ROOT, 'node_modules/three/build', path.basename(new URL(r.request().url()).pathname)), contentType: 'application/javascript' }));
  await page.route('https://fonts.googleapis.com/**', (r) => r.fulfill({ body: CSS, contentType: 'text/css' }));
  await page.route('https://fonts.gstatic.com/local/**', (r) => r.fulfill({ path: r.request().url().includes('ext') ? latinExt : latin, contentType: 'font/woff2' }));
  page.on('requestfailed', (q) => console.log('[reqfail]', q.url().slice(0, 120), q.failure() && q.failure().errorText));
  const hb = setInterval(async () => { try { console.log('[hb]', await page.evaluate(() => (document.getElementById('load') ? document.getElementById('load').textContent : 'no-load-el') + ' ' + (performance.now() / 1000).toFixed(0))); } catch (e) { console.log('[hb err]', e.message.slice(0, 100)); } }, 20000);
  await page.goto('file://' + path.join(ROOT, 'index.html') + '?render&samples=' + samples + query);
  await page.waitForFunction(() => window.READY === true || window.__ERR, null, { timeout: 600000 });
  clearInterval(hb); return { browser, page };
}
async function grab(page) {
  const url = await page.evaluate(() => document.getElementById('stage').toDataURL('image/jpeg', 0.9));
  return Buffer.from(url.split(',')[1], 'base64');
}
module.exports = { open, grab };
if (require.main === module) {
  // node page.js samples t1 t2 ...  -> shots/t.jpg
  (async () => {
    const [samples, ...ts] = process.argv.slice(2);
    const t0 = Date.now();
    const { browser, page } = await open({ samples: +samples || 2 });
    console.log('ready in', (Date.now() - t0) / 1000, 's');
    fs.mkdirSync(path.join(ROOT, 'shots'), { recursive: true });
    for (const t of ts) {
      const a = Date.now();
      await page.evaluate((t) => window.seek(t), +t);
      fs.writeFileSync(path.join(ROOT, 'shots', String(t).padStart(6, '0') + '.jpg'), await grab(page));
      console.log('t', t, (Date.now() - a) / 1000, 's');
    }
    await browser.close();
  })().catch((e) => { console.error(e); process.exit(1); });
}
