const fs = require('fs'), path = require('path');
const src = (f) => fs.readFileSync(path.join(__dirname, 'src', f), 'utf8');
const geo = 'window.GEO_LAND = "' + fs.readFileSync(path.join(__dirname, 'data/land.txt'), 'utf8') + '";';
let html = src('shell.html');
const rep = (k, v) => { const i = html.indexOf(k); if (i < 0) throw new Error(k); html = html.slice(0, i) + v + html.slice(i + k.length); };
rep('/*GEO*/', geo); rep('/*STAGE_SRC*/', src('stage.js')); rep('/*SOUND_SRC*/', src('sound.js')); rep('/*STYLE_SRC*/', fs.readdirSync(path.join(__dirname, 'src/style')).filter((f) => f.endsWith('.js')).sort().map((f) => src('style/' + f)).join('\n'));
fs.writeFileSync(path.join(__dirname, 'index.html'), html);
console.log('index.html', html.length);
