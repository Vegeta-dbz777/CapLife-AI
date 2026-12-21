// render the effects score (voiceover mode) to out/effects.wav, 48 kHz stereo 16-bit
const { open } = require('./page.js');
const fs = require('fs');
(async () => {
  const { browser, page } = await open({ samples: 1 });
  const info = await page.evaluate(async () => {
    const o = await SOUND.renderOffline((k) => STYLE.sound(k), window.DURATION, 48000, { voiceover: true });
    const g = o.peak > 0.98 ? 0.98 / o.peak : 1, I = new Int16Array(o.inter.length);
    for (let i = 0; i < I.length; i++) I[i] = Math.max(-32767, Math.min(32767, Math.round(o.inter[i] * g * 32767)));
    window.__fx = I; return { n: I.length, peak: o.peak, frames: o.frames };
  });
  console.log(info);
  const parts = [], CH = 4 << 20;
  for (let s = 0; s < info.n; s += CH) {
    const b64 = await page.evaluate(([s, CH]) => { const u = new Uint8Array(window.__fx.buffer, s * 2, Math.min(CH, window.__fx.length - s) * 2); let bin = ''; for (let i = 0; i < u.length; i += 0x8000) bin += String.fromCharCode.apply(null, u.subarray(i, i + 0x8000)); return btoa(bin); }, [s, CH]);
    parts.push(Buffer.from(b64, 'base64'));
  }
  const data = Buffer.concat(parts), h = Buffer.alloc(44);
  h.write('RIFF', 0); h.writeUInt32LE(36 + data.length, 4); h.write('WAVE', 8); h.write('fmt ', 12); h.writeUInt32LE(16, 16); h.writeUInt16LE(1, 20); h.writeUInt16LE(2, 22);
  h.writeUInt32LE(48000, 24); h.writeUInt32LE(48000 * 4, 28); h.writeUInt16LE(4, 32); h.writeUInt16LE(16, 34); h.write('data', 36); h.writeUInt32LE(data.length, 40);
  fs.mkdirSync('out', { recursive: true }); fs.writeFileSync('out/effects.wav', Buffer.concat([h, data]));
  console.log('effects.wav', data.length);
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
