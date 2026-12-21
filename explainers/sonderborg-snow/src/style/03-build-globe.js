
  registerStyle({
    id: 'low-poly-sonderborg',
    name: 'Low-Poly',
    family: 'Filters over 3D',
    look: 'A miniature world of flat, faceted shapes, like folded paper or cut stone: every triangle is one tone, and neighbours differ slightly, inside a short palette of sand, coral and cream against teal water and sage greens.',
    motion: 'Things grow by unfolding facet by facet from one point, or pop out of the ground with a bounce; water heaves so its facets keep catching the light, clouds drift, small cut-gem droplets rise and fall.',
    light: 'One low, warm sun from the side with soft-edged shadows, a cool blue sky filling the shadow sides so every facet turns either warm or cool, and peach haze that swallows the distance.',
    materials: 'Matte paper-like facets with no texture at all; only the water is slightly glossy. Colour comes per triangle from the palette, never from gradients.',
    camera: 'One continuous crane move on a long lens with tilt-shift-shallow focus, so the landscape feels like a tabletop model: close on each stage in turn, then out to the whole scene.',
    post: 'True depth of field and motion blur, colours kept true (neutral tone curve), a gentle vignette and only enough grain to keep the sky from banding. No filter pass: the facets are real geometry.',
    explains: 'Processes that happen in a place: cycles, journeys, supply chains, how a system of parts feeds itself. Each stage is a spot in the landscape with a paper flag, and the camera travels the route between them.',
    topic: 'Why it snows so little in Sønderborg, Denmark, despite its northern latitude',
    duration: END,
    fonts: ['700 150px "Oswald"', '700 120px "Oswald"'],
    render: { samples: 24, shutter: 0.4, tone: 'neutral', exposure: 1.0, bloom: 0.35, bloomThreshold: 1.25, vignette: 0.22, grain: 0.014, fov: 30, background: PAL.haze, far: 420 },

    build(S) {
      const { THREE, K, scene, camera } = S;
      const N = K.noise(7), smooth = K.smooth, seg = K.seg, E = K.ease;
      const V3 = (a) => new THREE.Vector3(a[0], a[1], a[2]);
      const BILL = [];                       // cards that turn to face the camera every frame
      const _q = new THREE.Quaternion(), _q2 = new THREE.Quaternion(), _p = new THREE.Vector3(), _d = new THREE.Vector3(), Y = new THREE.Vector3(0, 1, 0);

      // ------------------------------------------------------------ light, sky and haze (they change with the weather)
      const LOOKS = {
        clear: { top: '#66a9cf', pale: '#f7ead9', haze: '#f8dcc0', sun: '#ffe0ba', sunP: 3.5, sky: 0.9, env: 0.55, wave: 1 },
        dawn: { top: '#7fa3c9', pale: '#f6e2d0', haze: '#f3d3bd', sun: '#ffc596', sunP: 3.2, sky: 1.0, env: 0.6, wave: 0.8 },
        grey: { top: '#8796a6', pale: '#d6d7d6', haze: '#cdd0d2', sun: '#e9e6e0', sunP: 1.25, sky: 1.55, env: 0.95, wave: 1.9 },
        snow: { top: '#a3bad2', pale: '#edf0f3', haze: '#e2e6eb', sun: '#fff0de', sunP: 2.1, sky: 1.35, env: 0.85, wave: 1.2 },
        summer: { top: '#4f9fd6', pale: '#fbf0d8', haze: '#fbe0bc', sun: '#fff0cf', sunP: 4.3, sky: 0.9, env: 0.6, wave: 0.7 },
        winter: { top: '#82a3c2', pale: '#e5e9ee', haze: '#dce2e8', sun: '#ffe9d2', sunP: 2.4, sky: 1.25, env: 0.78, wave: 1.2 },
        storm: { top: '#5b6c83', pale: '#b6bfca', haze: '#a9b3be', sun: '#dfe7f2', sunP: 1.0, sky: 1.6, env: 1.0, wave: 2.3 },
      };
      for (const k in LOOKS) for (const c of ['top', 'pale', 'haze', 'sun']) LOOKS[k][c] = new THREE.Color(LOOKS[k][c]);
      // [start, end, look]: the light turns to `look` between start and end and holds there
      const LOOK_KEYS = [
        [0, 0, 'dawn'], [gap('imagine', 'north') - 0.4, gap('imagine', 'north') + 0.4, 'clear'],
        [gap('meet', 'reality') + 0.1, B.reality.a + 1.5, 'grey'], [B.brief.a, W('brief', 'snow') + 0.4, 'snow'], [W('brief', 'disappears'), B.brief.b, 'grey'],
        [gap('howNorth', 'lat55') - 0.3, gap('howNorth', 'lat55') + 0.3, 'clear'],
        [gap('moist', 'arrive') - 0.3, gap('moist', 'arrive') + 0.3, 'grey'], [gap('arrive', 'eastAir') - 0.3, gap('arrive', 'eastAir') + 0.3, 'clear'],
        [gap('easterly', 'heavySnow') - 0.3, gap('easterly', 'heavySnow') + 0.3, 'snow'], [W('heavySnow', 'even'), B.special.a + 1.5, 'clear'],
        [gap('protect', 'shc') - 0.3, gap('protect', 'shc') + 0.3, 'clear'], [W('slow', 'summer') - 0.3, W('slow', 'summer') + 0.4, 'summer'], [W('slow', 'winter') - 0.3, W('slow', 'winter') + 0.5, 'winter'],
        [gap('slow', 'store') - 0.3, gap('slow', 'store') + 0.3, 'summer'], [W('release', 'winter') - 0.3, W('release', 'winter') + 1.2, 'winter'],
        [gap('damp', 'twins') - 0.3, gap('damp', 'twins') + 0.3, 'clear'], [B.swing.a - 0.2, W('swing', 'winter') + 0.8, 'winter'],
        [gap('latter', 'precip') - 0.3, gap('latter', 'precip') + 0.3, 'grey'], [gap('melt', 'dmi') - 0.3, gap('melt', 'dmi') + 0.3, 'clear'],
        [gap('degrees', 'settle') - 0.2, gap('degrees', 'settle') + 0.2, 'snow'], [W('settle', 'mild'), B.settle.b, 'winter'],
        [gap('settle', 'low') - 0.3, gap('settle', 'low') + 0.3, 'clear'], [gap('mountains', 'cc') - 0.2, gap('mountains', 'cc') + 0.2, 'snow'],
        [W('snowToRain', 'instead') - 0.4, W('snowToRain', 'rain') + 0.3, 'grey'], [B.notGone.a, B.notGone.b, 'storm'],
        [gap('seaSnow', 'ultimately') - 0.3, gap('seaSnow', 'ultimately') + 0.3, 'clear'], [gap('sum3', 'window') - 0.3, gap('sum3', 'window') + 0.3, 'grey'],
        [gap('window', 'combined') - 0.3, gap('window', 'combined') + 0.3, 'clear'],
      ];
      const LK = { top: new THREE.Color(), pale: new THREE.Color(), haze: new THREE.Color(), sun: new THREE.Color() };
      function lookAt(t) {
        let cur = LOOKS[LOOK_KEYS[0][2]], prev = cur, u = 1;
        for (let i = 0; i < LOOK_KEYS.length; i++) { const [a, b, name] = LOOK_KEYS[i]; if (t < a) break; prev = cur; cur = LOOKS[name]; u = b > a ? E.inOut(K.clamp((t - a) / (b - a))) : 1; }
        for (const c of ['top', 'pale', 'haze', 'sun']) LK[c].copy(prev[c]).lerp(cur[c], u);
        for (const c of ['sunP', 'sky', 'env', 'wave']) LK[c] = K.lerp(prev[c], cur[c], u);
        return LK;
      }

      const SUN0 = new THREE.Vector3(-0.78, 0.4, 0.3).normalize();
      K.env(S, { top: '#7db7dd', horizon: '#ffe2c4', bottom: '#8fa98a', intensity: 0.55, panels: [{ pos: [SUN0.x * 30, SUN0.y * 30, SUN0.z * 30], size: [10, 10], color: PAL.sun, power: 14, round: true }] });
      const sun = K.sun(S, { pos: [SUN0.x * 45, SUN0.y * 45, SUN0.z * 45], target: [0, 0, 0], color: '#ffe0ba', power: 3.5, size: 15, soft: 2.2, mapSize: 4096, far: 120, normalBias: 0.03 });
      const skyL = K.skyLight(S, { color: '#a9c9ff', power: 0.9, size: 14, center: [0, 1, 0], mapSize: 2048, spread: 0.9 });
      scene.fog = new THREE.Fog(PAL.haze, 12, 56);
      const skyU = { top: { value: new THREE.Color(PAL.skyTop) }, pale: { value: new THREE.Color(PAL.skyPale) }, haze: { value: new THREE.Color(PAL.haze) }, sunC: { value: new THREE.Color(PAL.sun) }, sunDir: { value: SUN0.clone() }, sunK: { value: 1 } };
      const sky = new THREE.Mesh(new THREE.SphereGeometry(300, 32, 16), new THREE.ShaderMaterial({
        side: THREE.BackSide, depthWrite: false, fog: false, uniforms: skyU,
        vertexShader: 'varying vec3 vD; void main(){ vD = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
        fragmentShader: `varying vec3 vD; uniform vec3 top, haze, pale, sunC, sunDir; uniform float sunK;
          void main(){ vec3 d = normalize(vD); float s = max(dot(d, sunDir), 0.0);
            float y = max(d.y, 0.0);
            vec3 c = mix(mix(haze, pale, smoothstep(0.0, 0.12, y)), top, smoothstep(0.06, 0.5, y));
            c += sunC * sunK * (pow(s, 5.0) * 0.35 + pow(s, 40.0) * 0.8 + smoothstep(0.9988, 0.9992, s) * 5.0);
            gl_FragColor = vec4(c, 1.0); }`,
      }));
      sky.frustumCulled = false; scene.add(sky);
      // per set: where the sun comes from, how wide the shadow box is, and where the haze starts and ends
      const setLight = (center, dir, size, fogNear, fogFar, skySize) => {
        const d = _d.copy(dir).normalize();
        sun.target.position.set(center[0], center[1], center[2]); sun.position.set(center[0] + d.x * 45, center[1] + d.y * 45, center[2] + d.z * 45);
        const c = sun.shadow.camera; if (c.right !== size) { c.left = -size; c.right = size; c.top = size; c.bottom = -size; c.updateProjectionMatrix(); }
        skyL.target.position.set(center[0], center[1], center[2]);
        const c2 = skyL.shadow.camera, s2 = skySize || size; if (c2.right !== s2) { c2.left = -s2; c2.right = s2; c2.top = s2; c2.bottom = -s2; c2.updateProjectionMatrix(); }
        scene.fog.near = fogNear; scene.fog.far = fogFar; skyU.sunDir.value.copy(d);
      };

      // ------------------------------------------------------------ the sets: one group each, far apart; only the one on camera is shown
      const SETS = {};
      const addSet = (name, pos) => { const g = new THREE.Group(); g.position.set(pos[0], pos[1], pos[2]); scene.add(g); SETS[name] = { group: g, pos }; return g; };

      // ============================================================ GLOBE: a faceted planet in winter
      const GR = 10, GC = [0, 0, -700];
      const globeRoot = addSet('globe', GC), globe = new THREE.Group(); globeRoot.add(globe);
      const ll2v = (lat, lon, r = 1) => { const la = lat * D2R, lo = lon * D2R; return new THREE.Vector3(Math.cos(la) * Math.sin(lo) * r, Math.sin(la) * r, Math.cos(la) * Math.cos(lo) * r); };
      const v2ll = (v) => { const n = _p.copy(v).normalize(); return [Math.asin(K.clamp(n.y, -1, 1)) / D2R, Math.atan2(n.x, n.z) / D2R]; };
      // land mask: the Natural Earth coastline (public domain), drawn into an equirectangular canvas
      const MW = 2048, MH = 1024, mcv = document.createElement('canvas'); mcv.width = MW; mcv.height = MH;
      {
        const cx = mcv.getContext('2d'); cx.fillStyle = '#fff'; cx.beginPath();
        for (const ring of GEO_LAND.split('|')) {
          let X = 0, Yy = 0, first = true;
          for (const pt of ring.split(' ')) { const [dx, dy] = pt.split(',').map(Number); X += dx; Yy += dy; const px = (X / 10 + 180) / 360 * MW, py = (90 - Yy / 10) / 180 * MH; if (first) { cx.moveTo(px, py); first = false; } else cx.lineTo(px, py); }
          cx.closePath();
        }
        cx.fill('evenodd');
      }
      const landData = mcv.getContext('2d').getImageData(0, 0, MW, MH).data;
      const bcv = document.createElement('canvas'); bcv.width = MW; bcv.height = MH;
      { const bx = bcv.getContext('2d'); bx.filter = 'blur(7px)'; bx.drawImage(mcv, 0, 0); }
      const blurData = bcv.getContext('2d').getImageData(0, 0, MW, MH).data;
      const sample = (data, lat, lon) => { const x = Math.floor(((lon + 180) / 360 * MW) % MW + MW) % MW, y = K.clamp(Math.floor((90 - lat) / 180 * MH), 0, MH - 1); return data[(y * MW + x) * 4 + 3] / 255; };
      const isLand = (lat, lon) => sample(landData, lat, lon) > 0.5;
      const near = (lat, lon) => sample(blurData, lat, lon);
      // relief: hand-placed ranges [lat, lon, radius (deg), height (fraction of the radius)]
      const RANGES = [[61, 8.5, 3.2, 0.024], [63.6, 11.5, 2.6, 0.02], [66.5, 14.8, 2.8, 0.02], [68.8, 18.5, 2.6, 0.018], [46.4, 9.5, 2.6, 0.026], [42.7, 0.5, 1.6, 0.014],
        [39, -106, 6, 0.03], [47, -114, 6, 0.028], [55, -124, 5, 0.026], [61, -140, 5, 0.026], [37, -81, 4, 0.01], [72, -40, 9, 0.034], [76, -42, 7, 0.02], [32, 86, 9, 0.05], [38, 75, 5, 0.035],
        [-18, -68, 6, 0.04], [-32, -70, 4, 0.035], [60, 60, 3.5, 0.012], [42.5, 44, 2.2, 0.022], [32, -5, 3, 0.016], [-80, 0, 22, 0.04], [47, 103, 5, 0.018], [62, 132, 6, 0.014], [-5, 37, 4, 0.016]];
      const relief = (lat, lon) => { let h = 0; for (const [a, b, r, k] of RANGES) { let dl = lon - b; dl = ((dl + 540) % 360) - 180; const d = Math.hypot(lat - a, dl * Math.cos(lat * D2R)) / r; if (d < 2.2) h = Math.max(h, k * Math.exp(-d * d * 1.2)); } return h; };
      // the January snow line (latitude above which the land is usually snow-covered), by longitude
      const SNOWLINE = [[-180, 60], [-165, 60], [-150, 58], [-135, 58], [-127, 53], [-120, 47], [-110, 44], [-95, 43], [-85, 42], [-75, 42.5], [-65, 45.5], [-55, 48], [-40, 60], [-25, 70], [-10, 72], [0, 66], [5, 63], [8, 60.5], [12, 58.5], [15, 56], [18, 53.5], [22, 51.5], [30, 49.5], [40, 47.5], [60, 46.5], [90, 44.5], [120, 43.5], [140, 45], [150, 52], [170, 58], [180, 60]];
      const snowLat = (lon) => { for (let i = 1; i < SNOWLINE.length; i++) if (lon <= SNOWLINE[i][0]) { const [a, la] = SNOWLINE[i - 1], [b, lb] = SNOWLINE[i]; return K.lerp(la, lb, (lon - a) / (b - a)); } return 60; };
      const iceSea = (lat, lon) => lat > 80 || (lat > 72 && !(lon > -20 && lon < 58)) || lat > 77.5 || (lat > 51 && lat < 64.5 && lon > -95 && lon < -76) || (lat > 60 && lon > -72 && lon < -52) || (lat > 66 && lon > -38 && lon < -18)
        || (lat > 63.2 && lon > 17 && lon < 26) || (lat > 52 && lon > 136 && lon < 158) || (lat > 60 && (lon < -160 || lon > 170)) || lat < -64;
      const iceCap = (lat, lon) => lat < -62 || (lat > 59.5 && lon > -74 && lon < -11 && !(lat < 66.8 && lon > -25.5)) || lat > 79;
      const desert = (lat, lon) => (lat > 15 && lat < 31 && lon > -17 && lon < 58) || (lat > 15 && lat < 30 && lon > 40 && lon < 58) || (lat > -30 && lat < -19 && lon > 117 && lon < 142) || (lat > 27 && lat < 37 && lon > -117 && lon < -103) || (lat > 38 && lat < 46 && lon > 52 && lon < 66);
      // the sphere, cut into ~65k triangles; land, sea and sea ice are classified per triangle
      const ico = new THREE.IcosahedronGeometry(1, 72), ip = ico.attributes.position, nT = ip.count / 3;
      const kindOf = new Uint8Array(nT), vk = (i) => Math.round(ip.getX(i) * 4e4) + ',' + Math.round(ip.getY(i) * 4e4) + ',' + Math.round(ip.getZ(i) * 4e4);
      const touch = new Map();      // vertex -> bit 1 land, 2 sea, 4 ice
      for (let f = 0; f < nT; f++) {
        _a.fromBufferAttribute(ip, f * 3); _b.fromBufferAttribute(ip, f * 3 + 1); _c.fromBufferAttribute(ip, f * 3 + 2); _m.copy(_a).add(_b).add(_c);
        const [lat, lon] = v2ll(_m), k = isLand(lat, lon) ? 1 : iceSea(lat, lon) ? 4 : 2; kindOf[f] = k;
        for (let v = 0; v < 3; v++) { const key = vk(f * 3 + v); touch.set(key, (touch.get(key) || 0) | k); }
      }
      const vpos = (i) => {
        const fl = touch.get(vk(i)); _p.fromBufferAttribute(ip, i).normalize();
        if (fl === 1) { const [lat, lon] = v2ll(_p); return _p.clone().multiplyScalar(GR * (1.0045 + relief(lat, lon) + 0.0025 * N.fbm(lat * 0.2, lon * 0.2, 2, 2))); }
        return _p.clone().multiplyScalar(GR);
      };
      const landPos = [], seaPos = [], seaWave = [];
      for (let f = 0; f < nT; f++) for (let v = 0; v < 3; v++) {
        const p = vpos(f * 3 + v);
        if (kindOf[f] === 2) { seaPos.push(p.x, p.y, p.z); seaWave.push(touch.get(vk(f * 3 + v)) === 2 ? 1 : 0); } else landPos.push(p.x, p.y, p.z);
      }
      const geoOf = (arr) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(arr, 3)); return g; };
      const landGeo = facet(geoOf(landPos), (c) => {
        const [lat, lon] = v2ll(c), key = c.x * 13.1 + c.y * 7.3 + c.z * 3.7, rel = relief(lat, lon), j = K.hash(key, 4) - 0.5;
        if (!isLand(lat, lon)) return tone(K.hash(key, 2) < 0.5 ? PAL.ice : PAL.snowShade, key, 0.5);   // sea ice
        let name;
        if (iceCap(lat, lon)) name = K.hash(key, 3) < 0.7 ? 'snow' : 'snowShade';
        else if (rel > 0.017 + j * 0.006) name = rel > 0.026 ? 'snow' : 'rock';
        else if (desert(lat, lon)) name = K.hash(key, 5) < 0.75 ? 'sand' : 'ochre';
        else if (Math.abs(lat) < 11) name = 'forest';
        else if (lat > 66 || lat < -50) name = K.hash(key, 6) < 0.5 ? 'rock' : 'grass';
        else if (lat > 50) name = K.hash(key, 7) < 0.6 ? 'pine' : 'forest';
        else name = N.fbm(lat * 0.15, lon * 0.15, 3, 2) > 0 ? 'meadow' : 'grass';
        return tone(PAL[name], key, name === 'snow' ? 0.35 : 1);
      });
      perFacet(landGeo, 'aGeo', (c) => { const [lat, lon] = v2ll(c); return [lat, lon, isLand(lat, lon) ? (relief(lat, lon) > 0.02 ? 30 : lat - snowLat(lon)) : 40]; }, 3);
      const seaGeo = facet(geoOf(seaPos), (c) => {
        const [lat, lon] = v2ll(c), nb = near(lat, lon), key = c.x * 3.1 + c.z * 7.7 + c.y * 1.3;
        return tone(nb > 0.42 ? PAL.seaShallow : nb > 0.12 ? PAL.sea : PAL.seaDeep, key, 1.1);
      });
      seaGeo.setAttribute('aWave', new THREE.Float32BufferAttribute(seaWave, 1));
      const GU = {      // globe uniforms
        snowOn: { value: 1 }, snowGrow: { value: 90 }, cold: { value: new THREE.Vector3(10, 14, 0) }, chill: { value: 0 },
        hiDir: { value: ll2v(56, 10) }, hiAmt: { value: 0 }, hiRad: { value: 0.07 }, tropic: { value: 0 }, glowDir: { value: ll2v(50, -25) }, glowAmt: { value: 0 },
      };
      const landMat = faceted({
        uniforms: { uSnowOn: GU.snowOn, uSnowGrow: GU.snowGrow, uCold: GU.cold, uChill: GU.chill, uHiDir: GU.hiDir, uHiAmt: GU.hiAmt, uHiRad: GU.hiRad },
        head: 'attribute vec3 aGeo; uniform float uSnowOn, uSnowGrow, uChill, uHiAmt, uHiRad; uniform vec3 uCold, uHiDir;\n',
        tint: `float gl = aGeo.x, go = aGeo.y;
          float push = uCold.z * (1.0 - smoothstep(uCold.y * 0.6, uCold.y, abs(go - uCold.x)));
          float gh = fract(sin(dot(aCen.xz, vec2(12.9898, 78.233)) + aCen.y) * 43758.5453);
          float sd = aGeo.z + push + (gh - 0.5) * 2.5, gr = gl - (90.0 - uSnowGrow) + (gh - 0.5) * 3.0;
          float cov = step(0.0, sd) * step(0.0, gr) * uSnowOn;
          vColor.rgb = mix(vColor.rgb, mix(vec3(0.84, 0.89, 0.97), vec3(1.0, 0.99, 0.97), gh), cov);
          float ch = uChill * smoothstep(18.0, 32.0, go) * (1.0 - smoothstep(110.0, 140.0, go)) * smoothstep(42.0, 50.0, gl) * (1.0 - smoothstep(72.0, 76.0, gl));
          vColor.rgb = mix(vColor.rgb, vec3(0.55, 0.7, 0.95), ch * 0.55);
          float hc = dot(normalize(aCen), uHiDir), hi = uHiAmt * smoothstep(cos(uHiRad), cos(uHiRad * 0.55), hc);
          vColor.rgb = mix(vColor.rgb, vec3(0.98, 0.55, 0.35), hi * 0.75);\n`,
      });
      const seaMat = faceted({
        roughness: 0.3,
        uniforms: { uTropic: GU.tropic, uGlowDir: GU.glowDir, uGlowAmt: GU.glowAmt },
        head: 'attribute float aWave; uniform float uTropic, uGlowAmt; uniform vec3 uGlowDir;\n',
        body: `vec3 nd = normalize(transformed);
          float wv = sin(nd.x * 41.0 + uTime * 1.3) * cos(nd.y * 37.0 - uTime * 1.1) * 0.6 + sin((nd.x - nd.z) * 83.0 + uTime * 2.2) * 0.4;
          transformed += nd * wv * 0.03 * aWave;`,
        tint: `float sl = degrees(asin(clamp(normalize(aCen).y, -1.0, 1.0)));
          float tk = uTropic * (1.0 - smoothstep(10.0, 27.0, abs(sl)));
          vColor.rgb = mix(vColor.rgb, vec3(0.32, 0.8, 0.78), tk * 0.5) * (1.0 + tk * 0.12);
          float gc = dot(normalize(aCen), uGlowDir);
          float gph = fract(sin(dot(aCen, vec3(12.9898, 78.233, 37.719))) * 43758.5453) * 6.2832;
          float gk = uGlowAmt * smoothstep(0.93, 0.985, gc) * (0.75 + 0.25 * sin(uTime * 1.6 + gph));
          vColor.rgb = mix(vColor.rgb, vec3(1.0, 0.62, 0.42), gk * 0.42) * (1.0 + gk * 0.28);\n`,
      });
      const landMesh = mesh(landGeo, landMat), seaMesh = mesh(seaGeo, seaMat, { cast: false });
      globe.add(landMesh, seaMesh);
      // a dark core, so a crack between facets never shows the sky
      globe.add(new THREE.Mesh(new THREE.SphereGeometry(GR * 0.985, 48, 24), new THREE.MeshBasicMaterial({ color: '#163a48' })));

      // -------- ribbons on the sphere: currents, wind streamers, paths. A flat strip of facets that grows along its length
      // (uGrow 0..1) and carries chevrons that flow forward.
      function ribbon(pts, { r = 1.01, width = 0.3, segs = 160, colour = PAL.heat, flash = '#fff3d6', dash = 14, speed = 0.6, cols = 3, taper = 0.05, lift = 0 } = {}) {
        const curve = new THREE.CatmullRomCurve3(pts.map(([la, lo]) => ll2v(la, lo)), false, 'centripetal');
        const P = curve.getSpacedPoints(segs).map((p) => p.normalize());
        const pos = [], col = [], nor = [], cen = [], aS = [], aX = [], rows = [];
        for (let i = 0; i <= segs; i++) {
          const s = i / segs, p = P[i], tg = P[Math.min(segs, i + 1)].clone().sub(P[Math.max(0, i - 1)]).normalize(), side = new THREE.Vector3().crossVectors(p, tg).normalize();
          const w = width * smooth(0, taper, s) * (1 - smooth(1 - taper * 1.6, 1, s) * 0.85), rr = GR * (r + lift * Math.sin(s * Math.PI));
          const row = []; for (let k = 0; k <= cols; k++) { const x = (k / cols - 0.5) * 2, jit = k > 0 && k < cols ? (K.hash(i, k) - 0.5) * 0.25 : 0; row.push(p.clone().multiplyScalar(rr).addScaledVector(side, (x + jit / cols) * w / 2).addScaledVector(tg, jit * w * 0.3)); }
          rows.push({ row, s });
        }
        for (let i = 0; i < segs; i++) for (let k = 0; k < cols; k++) {
          const a = rows[i].row[k], b = rows[i].row[k + 1], c = rows[i + 1].row[k], d = rows[i + 1].row[k + 1], s = (rows[i].s + rows[i + 1].s) / 2, x = ((k + 0.5) / cols - 0.5) * 2;
          for (const tri of ((i + k) % 2 ? [[a, c, b], [b, c, d]] : [[a, c, d], [a, d, b]])) {
            _n.subVectors(tri[1], tri[0]).cross(_m.subVectors(tri[2], tri[0])); if (_n.dot(tri[0]) < 0) { tri.reverse(); _n.negate(); } _n.normalize();
            _m.copy(tri[0]).add(tri[1]).add(tri[2]).divideScalar(3); const kc = tone(colour, i * 3.1 + k * 7.3 + tri[0].x, 0.9);
            for (const v of tri) { pos.push(v.x, v.y, v.z); nor.push(_n.x, _n.y, _n.z); col.push(kc.r, kc.g, kc.b); cen.push(_m.x, _m.y, _m.z); aS.push(s); aX.push(x); }
          }
        }
        const g = new THREE.BufferGeometry();
        for (const [nm, arr, sz] of [['position', pos, 3], ['normal', nor, 3], ['color', col, 3], ['aCen', cen, 3], ['aS', aS, 1], ['aX', aX, 1]]) g.setAttribute(nm, new THREE.Float32BufferAttribute(arr, sz));
        const U = { uGrow: { value: 0 }, uBright: { value: 0 }, uFlash: { value: new THREE.Color(flash) }, uDash: { value: dash }, uSpeed: { value: speed } };
        const mat = faceted({
          roughness: 0.6, glow: 0.12, uniforms: U, double: true,
          head: 'attribute float aS, aX; uniform float uGrow, uBright, uDash, uSpeed; uniform vec3 uFlash;\n',
          body: 'float gv = clamp((uGrow * 1.02 - aS) / 0.02, 0.0, 1.0); transformed = mix(aCen, transformed, gv);',
          tint: `float ph = fract(aS * uDash - uTime * uSpeed - abs(aX) * 0.18);
            float chv = smoothstep(0.0, 0.06, ph) * (1.0 - smoothstep(0.2, 0.28, ph));
            vColor.rgb = mix(vColor.rgb, uFlash, chv * 0.6) * (1.0 + uBright * 0.6);\n`,
        });
        const m = mesh(g, mat, { cast: false }); m.frustumCulled = false;
        const lens = [0]; for (let i = 1; i <= segs; i++) lens.push(lens[i - 1] + P[i].distanceTo(P[i - 1]));
        const at = (u, out, rad) => { const x = K.clamp(u, 0, 1) * segs, i = Math.min(segs - 1, Math.floor(x)), f = x - i; return out.copy(P[i]).lerp(P[i + 1], f).normalize().multiplyScalar(rad || GR * r); };
        return { mesh: m, U, at, P };
      }
      const CUR = {
        equatorial: ribbon(PATHS.equatorial, { r: 1.007, width: 0.34, colour: PAL.heat, segs: 120 }),
        gulf: ribbon(PATHS.gulf, { r: 1.007, width: 0.42, colour: PAL.accent, segs: 120 }),
        nac: ribbon(PATHS.nac, { r: 1.007, width: 0.4, colour: PAL.heat, segs: 150 }),
        canary: ribbon(PATHS.canary, { r: 1.007, width: 0.3, colour: PAL.cold, flash: '#e8f6ff', segs: 100 }),
      };
      for (const k in CUR) globe.add(CUR[k].mesh);
      const travel = ribbon([[54.9, 9.8], [53.5, -4], [49, -18], [42, -32], [34, -45], [26.5, -57], [20, -66]], { r: 1.045, width: 0.16, colour: PAL.paper, flash: PAL.accent, dash: 22, speed: 0.9, lift: 0.04, cols: 2 });
      const thread = ribbon(PATHS.equatorial.slice(4).concat(PATHS.gulf.slice(1), PATHS.nac.slice(1, 8), [[58.2, -1.5], [56.6, 4.5], [55.4, 8.2], [54.95, 9.75]]), { r: 1.03, width: 0.14, colour: PAL.glow, flash: '#ffffff', dash: 30, speed: 1.2, cols: 2, lift: 0.01 });
      globe.add(travel.mesh, thread.mesh);
      // the wind: westerly streamers riding the mid-latitudes, and cold easterlies out of Russia
      const WEST = [42, 46.5, 50.5, 54, 57.5, 61, 48.5, 52.5].map((lat0, i) => {
        const pts = []; for (let lo = -78 + i * 3; lo <= 24 + (i % 3) * 4; lo += 9) pts.push([lat0 + 2.6 * Math.sin(lo * 0.055 + i * 1.7) + (lo > 0 ? (55 - lat0) * 0.25 * (lo / 24) : 0), lo]);
        return ribbon(pts, { r: 1.06 + (i % 4) * 0.006, width: 0.2, colour: PAL.paper, flash: PAL.accent, dash: 9, speed: 0.75, cols: 2, taper: 0.12 });
      });
      const EAST = [[[61, 72], [60, 55], [58.5, 40], [57, 25], [56, 13], [55.5, 6]], [[57, 68], [56.5, 52], [56, 38], [55.4, 24], [55, 12], [54.6, 4]], [[64, 62], [62, 48], [60, 34], [58, 22], [56.5, 12], [55.8, 5]], [[53.5, 60], [53.5, 46], [54, 32], [54.5, 20], [54.8, 10]]]
        .map((pts) => ribbon(pts, { r: 1.055, width: 0.22, colour: PAL.coldPale, flash: '#ffffff', dash: 8, speed: 0.8, cols: 2, taper: 0.12 }));
      for (const w of WEST.concat(EAST)) globe.add(w.mesh);
      // latitude rings: 55°N drawn from Sønderborg eastwards all the way round, and the equator
      const ringGeo = (lat, startLon, r) => { const pts = []; for (let i = 0; i <= 240; i++) pts.push(ll2v(lat, startLon + i * 1.5, GR * r)); return new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts, false), 480, 0.045, 5, false); };
      const ring55 = new THREE.Mesh(ringGeo(55, PLACES.sonderborg[1], 1.012), new THREE.MeshStandardMaterial({ color: PAL.accent, emissive: PAL.accent, emissiveIntensity: 0.45, roughness: 0.6 }));
      const equator = new THREE.Mesh(ringGeo(0, 0, 1.008), new THREE.MeshStandardMaterial({ color: PAL.paper, emissive: PAL.paper, emissiveIntensity: 0.25, roughness: 0.8 }));
      globe.add(ring55, equator);
      const drawRing = (m, f) => m.geometry.setDrawRange(0, Math.floor(K.clamp(f) * 480) * 5 * 6);
      // pins with a paper card on top
      function pin(lat, lon, lines, { h = 0.75, cardH = 0.95, colour = PAL.accent } = {}) {
        const dir = ll2v(lat, lon), g = new THREE.Group(), pg = new THREE.CylinderGeometry(0.035, 0.035, h, 5); pg.translate(0, h / 2, 0);
        g.add(mesh(facet(pg, () => new THREE.Color(PAL.ink)), faceted({ roughness: 0.6 })));
        const head = mesh(facet(new THREE.IcosahedronGeometry(0.13, 0), (c, n, i) => tone(colour, i, 0.7)), faceted({ roughness: 0.5, glow: 0.2 })); head.position.y = h + 0.06; g.add(head);
        g.position.copy(dir).multiplyScalar(GR * 1.004); g.quaternion.setFromUnitVectors(Y, dir); globe.add(g);
        const c = card(lines, { height: cardH }); c.group.position.copy(dir).multiplyScalar(GR * 1.004 + h + 0.22); globe.add(c.group); BILL.push(c.group);
        const pop = (t, t0, t1 = Infinity) => { const a = K.spring(t - t0, 2.5, 0.4), out = t1 === Infinity ? 0 : K.seg(t, t1, t1 + 0.3); g.visible = t > t0 && out < 1; g.scale.set(1, Math.max(0.001, a * (1 - out)), 1); };
        return { group: g, card: c, pop, dir };
      }
      const PIN = {
        sonderborg: pin(...PLACES.sonderborg, [{ text: 'SØNDERBORG', size: 120 }]),
        moscow: pin(...PLACES.moscow, [{ text: 'MOSCOW', size: 120 }]),
        canada: pin(...PLACES.thompson, [{ text: 'THOMPSON, CANADA', size: 120 }]),
        traveller: pin(45, 16, [{ text: '+8 °C', size: 120, color: PAL.accent }], { colour: PAL.cold }),
      };
      const lat55 = card([{ text: '55°N', size: 130, color: PAL.accent }], { height: 1.0 }); lat55.group.position.copy(ll2v(55, -22, GR * 1.06)); globe.add(lat55.group); BILL.push(lat55.group);
      const lblGulf = card([{ text: 'GULF STREAM', size: 120 }], { height: 1.05 }); lblGulf.group.position.copy(ll2v(33.5, -70.5, GR * 1.05)); globe.add(lblGulf.group); BILL.push(lblGulf.group);
      const lblNac = card([{ text: 'NORTH ATLANTIC CURRENT', size: 120 }], { height: 1.05 }); lblNac.group.position.copy(ll2v(53.5, -31, GR * 1.06)); globe.add(lblNac.group); BILL.push(lblNac.group);
      const lblWest = card([{ text: 'WESTERLIES', size: 120 }], { height: 1.05 }); lblWest.group.position.copy(ll2v(46, -40, GR * 1.1)); globe.add(lblWest.group); BILL.push(lblWest.group);
      const SUMC = SUMMARY.map(([num, word], i) => { const c = card([{ num, text: word, size: 120 }], { height: 1.0 }); c.group.position.copy(ll2v(...[[38, -62], [50.5, -30], [57.4, 18.5], [55.6, 1.0]][i], GR * 1.08)); globe.add(c.group); BILL.push(c.group); return c; });
      const tempCard = (lat, lon, h = 1.05) => { const c = card([{ text: '0 °C', size: 120 }], { height: h }); c.group.position.copy(ll2v(lat, lon, GR * 1.004 + 2.15)); globe.add(c.group); BILL.push(c.group); return c; };
      const T_SON = tempCard(...PLACES.sonderborg), T_MOS = tempCard(...PLACES.moscow), T_CAN = tempCard(...PLACES.thompson);
      // cut-gem droplets: heat carried by the current, heat rising into the air, heat leaving the land, sunlight arriving
      const gemMat = new THREE.MeshStandardMaterial({ color: '#ffd2a0', emissive: '#ffb066', emissiveIntensity: 0.9, flatShading: true, roughness: 0.4 });
      const coldGemMat = new THREE.MeshStandardMaterial({ color: '#e6f3ff', emissive: '#bfe2ff', emissiveIntensity: 0.6, flatShading: true, roughness: 0.4 });
      const gems = (n, w, h, mat) => { const m = new THREE.InstancedMesh(dropGeo(w, h), mat, n); m.frustumCulled = false; m.castShadow = false; return m; };
      const flowGems = gems(150, 0.07, 0.1, gemMat), riseGems = gems(90, 0.06, 0.09, gemMat), landGems = gems(80, 0.06, 0.09, gemMat), sunGems = gems(40, 0.09, 0.14, gemMat), canGems = gems(40, 0.06, 0.09, coldGemMat);
      globe.add(flowGems, riseGems, landGems, canGems); globeRoot.add(sunGems);
      // small clouds riding the westerlies
      const gCloud = new THREE.InstancedMesh(cloudGeo(PUFFS[2], 21), faceted({ glow: 0.22 }), 14); gCloud.frustumCulled = false; gCloud.castShadow = true; globe.add(gCloud);
      // the sun for "solar energy"
      const sunBall = new THREE.Mesh(new THREE.IcosahedronGeometry(1.6, 1), new THREE.MeshStandardMaterial({ color: '#ffd9a0', emissive: '#ffb45c', emissiveIntensity: 2.4, flatShading: true, roughness: 0.6 }));
      sunBall.position.set(-17, 7, 5); globeRoot.add(sunBall);
      const _o3 = new THREE.Object3D();
      const placeOn = (im, i, p, s, spin = 0) => { _o3.position.copy(p); _o3.quaternion.setFromUnitVectors(Y, _d.copy(p).normalize()); if (spin) _o3.rotateY(spin); _o3.scale.setScalar(Math.max(1e-4, s)); _o3.updateMatrix(); im.setMatrixAt(i, _o3.matrix); };
