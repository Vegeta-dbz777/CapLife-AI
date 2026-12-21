// node render.js worker workers samples  -> out/seg_<worker>.mp4 (a contiguous slice of the film)
const { open } = require('./page.js');
const { spawn } = require('child_process');
const fs = require('fs');
(async () => {
  const [w, n, samples] = process.argv.slice(2).map(Number);
  const { browser, page } = await open({ samples });
  const D = await page.evaluate(() => window.DURATION), F = Math.ceil(D * 30);
  const a = Math.floor(F * w / n), b = Math.floor(F * (w + 1) / n);
  fs.mkdirSync('out', { recursive: true });
  const ff = spawn('ffmpeg', ['-loglevel', 'error', '-y', '-f', 'image2pipe', '-framerate', '30', '-c:v', 'mjpeg', '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p', '-r', '30', `out/seg_${w}.mp4`], { stdio: ['pipe', 'inherit', 'inherit'] });
  const t0 = Date.now();
  for (let i = a; i < b; i++) {
    const url = await page.evaluate((t) => { window.seek(t); return document.getElementById('stage').toDataURL('image/jpeg', 0.95); }, i / 30);
    const buf = Buffer.from(url.slice(url.indexOf(',') + 1), 'base64');
    if (!ff.stdin.write(buf)) await new Promise((r) => ff.stdin.once('drain', r));
    if ((i - a) % 100 === 0) { const el = (Date.now() - t0) / 1000, done = i - a + 1; console.log(`w${w} ${done}/${b - a} ${el.toFixed(0)}s eta ${((b - a - done) * el / done / 60).toFixed(1)}min`); }
  }
  ff.stdin.end(); await new Promise((r) => ff.on('close', r));
  console.log(`w${w} done ${b - a} frames in ${((Date.now() - t0) / 60000).toFixed(1)} min`);
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
