
      // ============================================================ the shots: one continuous crane move per set, the cloud bank between sets
      // Each shot lists camera keys [time, position, aim] in its set's own coordinates; on the globe the keys are
      // [time, [lat, lon, distance, height, aim height]] and the planet turns that place towards the lens.
      const C = CUTS;
      const SHOTS = [
        { set: 'village', keys: [[0, [0.6, 2.6, 5.6], [-3.0, 0.5, -0.8]], [W('imagine', 'rooftops'), [-0.4, 1.9, 4.0], [-2.8, 0.5, -0.6]], [W('imagine', 'frozen'), [1.2, 2.4, 4.9], [2.4, 0.0, -1.8]], [W('imagine', 'white'), [2.6, 3.6, 6.8], [0.8, 0.9, -4.5]], [W('imagine', 'buried'), [-1.0, 2.2, 3.4], [-3.8, 0.4, -0.3]], [C[0] + 0.6, [-2.2, 1.7, 2.7], [-4.6, 0.3, -0.2]]] },
        { set: 'globe', keys: [[C[0] - 0.6, [50, 15, 34, 4, 0]], [B.north.b, [56, 14, 30, 4, 0.5]], [W('meet', 'danish'), [55, 10, 25, 3, 0.4]], [W('meet', 'sønderborg'), [55, 10, 21, 2.5, 0.6]], [C[1] + 0.6, [55, 10, 21.0, 2.4, 1.0]]] },
        { set: 'town', keys: [[C[1] - 0.6, [-7.5, 7.5, 17.5], [2.0, 0.3, -1.0]], [W('reality', 'rain'), [-4.6, 4.6, 12.5], [2.0, 0.5, -1.6]], [B.reality.b, [-2.0, 2.4, 6.6], [1.9, 0.6, -2.4]], [W('brief', 'disappears'), [-1.2, 1.9, 4.4], [1.8, 0.65, -2.6]], [B.why.b, [-2.6, 4.2, 7.8], [1.8, 1.2, -3.2]], [C[2] + 0.6, [-3.0, 8.5, 12.0], [1.0, 4.4, -6.0]]] },
        { set: 'globe', keys: [[C[2] - 0.6, [53, 10, 24, 2.5, 0.5]], [W('lat55', 'fifty'), [55, 16, 25, 3, 0.5]], [W('moscow', 'moscow'), [57, 24, 25, 3.5, 0.5]], [W('canada', 'canada'), [70, -34, 34, 6, 1.0]], [B.canada.b, [72, -36, 35, 6.5, 1.0]],
          [W('mild', 'sønderborg'), [62, 2, 31, 5, 0.8]], [B.mild.b, [64, -4, 32, 5, 0.8]], [B.surprise.b, [72, -28, 34, 6, 1]], [B.notLat.b, [71, -24, 33, 6, 1]], [W('travel', 'thousands'), [52, 0, 28, 3, 0.5]], [W('travel', 'tropics'), [24, -58, 27, 2, 0.3]],
          [W('gulf', 'gulf stream'), [31, -70, 25, 2.5, 0.5]], [W('nac', 'north atlantic current'), [45, -42, 29, 3, 0.6]], [B.nac.b, [48, -30, 31, 3.5, 0.6]], [B.pump.b, [36, -40, 38, 4, 0.5]], [W('solar', 'redistribute'), [22, -42, 31, 3, 0.5]], [B.solar.b, [36, -38, 30, 3, 0.5]],
          [W('toAir', 'transfers'), [50, -30, 21, 2.5, 1.2]], [B.toAir.b, [51, -26, 21, 2.5, 1.3]], [B.milderAir.b, [52, -22, 25, 3, 1.0]], [B.onlyPart.b, [48, -26, 30, 3.5, 0.8]], [W('westerlies', 'westerly'), [49, -30, 32, 4, 1.0]], [B.across.b, [54, -2, 29, 3.5, 1.0]], [B.moist.b - 1.2, [55, 6, 23, 3, 1.0]], [C[3] + 0.6, [55, 10, 19.5, 2.4, 1.2]]] },
        { set: 'town', keys: [[C[3] - 0.6, [-9.5, 3.6, 5.0], [2.0, 1.2, -2.5]], [W('arrive', 'strong'), [-8.0, 3.0, 6.5], [2.0, 0.9, -2.0]], [C[4] + 0.6, [-6.0, 2.6, 8.0], [2.2, 0.7, -1.5]]] },
        { set: 'globe', keys: [[C[4] - 0.6, [54, 40, 32, 3.5, 0.5]], [W('eastAir', 'colder'), [56, 45, 31, 4, 0.6]], [W('landLoss', 'lose'), [55, 38, 29, 4, 0.8]], [W('easterly', 'easterly'), [56, 26, 27, 3.5, 0.8]], [W('easterly', 'below'), [55, 14, 23, 3, 0.9]], [C[5] + 0.6, [55, 10, 19.5, 2.4, 1.2]]] },
        { set: 'town', keys: [[C[5] - 0.6, [9.0, 4.0, -8.5], [1.8, 0.5, 0.0]], [W('heavySnow', 'even'), [9.5, 4.5, -6.0], [1.8, 0.5, 0.5]], [B.special.b, [11, 8, -2], [1.2, 0.2, 0.5]], [W('coast', 'waterways'), [12, 13.5, 19], [1.5, 0.0, -1.0]], [B.coast.b, [9.5, 14, 21], [2.5, 0, 0]], [C[6] + 0.6, [6.5, 11.5, 19], [2.5, 0.3, 0.5]]] },
        { set: 'heat', keys: [[C[6] - 0.6, [0.4, 3.6, 11.6], [-0.2, 2.45, -0.6]], [B.energy.b, [0.2, 3.4, 10.8], [-0.2, 2.4, -0.6]], [C[7] + 0.6, [-0.3, 3.3, 10.4], [-0.2, 2.35, -0.6]]] },
        { set: 'town', keys: [[C[7] - 0.6, [-3.5, 6.5, 14], [2.0, 0.0, 1.0]], [W('release', 'releases'), [-1.0, 5.5, 13], [2.0, 0.8, 0.5]], [W('coastal', 'inland'), [-3.4, 10.0, 27], [-3.4, 1.4, -1.0]], [C[8] + 0.6, [-3.6, 10.2, 27.5], [-3.4, 1.5, -1.0]]] },
        { set: 'twin', keys: [[C[8] - 0.6, [0, 9.4, 20], [0, 0.6, 0]], [W('swing', 'continental city'), [0, 8.4, 19], [0, 1.2, 0]], [B.terms.b, [0, 8.0, 18.6], [0, 1.2, 0]], [C[9] + 0.6, [5.4, 3.7, 8.8], [6.0, 0.9, 0]]] },
        { set: 'town', keys: [[C[9] - 0.6, [-6.5, 3.2, 12.0], [1.5, 2.4, -1.2]], [B.precip.b, [-6.2, 4.6, 13.0], [1.5, 4.4, -1.2]], [W('form', 'well below'), [-6.0, 8.4, 13.6], [1.5, 7.9, -1.2]], [B.fall.b, [-6.0, 6.4, 13.6], [1.5, 5.6, -1.2]], [W('melt', 'turning'), [-5.8, 3.8, 13.2], [1.5, 3.0, -1.2]], [C[10] + 0.6, [-5.8, 3.6, 13.0], [1.5, 2.8, -1.2]]] },
        { set: 'chart', keys: [[C[10] - 0.6, [0.7, 3.9, 11.0], [0, 1.5, 0.4]], [B.dmi.b, [0.3, 3.6, 10.4], [0, 1.4, 0.8]], [W('degrees', 'snowfall'), [0, 3.4, 10.0], [0, 1.25, 1.2]], [C[11] + 0.6, [0, 3.3, 9.8], [0, 1.2, 1.3]]] },
        { set: 'town', keys: [[C[11] - 0.6, [8.0, 3.0, 8.0], [3.0, 0.6, 0.5]], [C[12] + 0.6, [7.0, 2.6, 7.0], [3.0, 0.7, 0.3]]] },
        { set: 'profile', keys: [[C[12] - 0.6, [7.5, 2.0, 6.5], [5.0, 0.5, 0]], [W('mountains', 'mountainous'), [6.0, 2.8, 9.0], [3.5, 1.0, 0]], [W('mountains', 'temperatures'), [-1.5, 5.0, 19.5], [-1.5, 2.0, 0]], [C[13] + 0.6, [-1.7, 5.2, 20.5], [-1.5, 2.1, 0]]] },
        { set: 'town', keys: [[C[13] - 0.6, [10.8, 3.4, 9.6], [5.0, 2.3, 1.2]], [B.ccRise.b, [10.0, 3.6, 10.6], [4.6, 2.1, 1.0]], [B.snowToRain.b, [7.5, 4.4, 12.8], [2.8, 1.5, -0.6]], [W('seaEffect', 'cold'), [5.0, 5.5, 17.5], [6.0, 2.0, 3.0]], [B.seaEffect.b, [4.0, 6.0, 18.5], [6.0, 2.4, 3.0]], [C[14] + 0.6, [0.5, 4.2, 12.5], [2.4, 1.4, -0.8]]] },
        { set: 'globe', keys: [[C[14] - 0.6, [44, -26, 35, 4, 0.6]], [B.sum2.b, [47, -22, 33, 4, 0.8]], [W('sum3', 'seawater'), [55, 6, 23, 3, 1.0]], [C[15] + 0.6, [55.5, 8, 21, 3, 1.0]]] },
        { set: 'town', keys: [[C[15] - 0.6, [-1.62, 1.0, -3.65], [1.8, 0.8, -3.0]], [W('window', 'much larger'), [-1.58, 1.08, -3.6], [1.8, 0.85, -3.0]], [C[16] + 0.6, [-3.5, 6.5, 2.0], [1.5, 4.5, -5.0]]] },
        { set: 'globe', keys: [[C[16] - 0.6, [42, -30, 37, 4, 0.6]], [B.combined.b, [44, -28, 35, 4, 0.6]], [B.fascinating.b, [45, -26, 33, 4, 0.6]], [W('connected', 'unfolding'), [42, -32, 33, 4, 0.6]], [B.connected.b, [50, -12, 31, 4, 0.8]], [B.planet.b, [38, -24, 44, 5, 0.6]], [B.system.b, [44, -12, 40, 4.5, 0.6]], [B.example.b, [52, 2, 30.5, 3, 0.4]], [END, [52.5, 4, 30, 3, 0.4]]] },
      ];
      SHOTS.forEach((s, i) => {
        s.a = i ? C[i - 1] : 0; s.b = i < C.length ? C[i] : END;
        if (s.set === 'globe') s.turn = K.path(s.keys.map(([t, v]) => [t, v]));
        else { s.pos = K.path(s.keys.map(([t, p]) => [t, p])); s.aim = K.path(s.keys.map(([t, , a]) => [t, a])); }
      });
      SHOTS.forEach((s, i) => { for (let k = 1; k < s.keys.length; k++) if (!(s.keys[k][0] > s.keys[k - 1][0])) console.warn('shot ' + i + ' (' + s.set + ') key ' + k + ' out of order: ' + s.keys[k - 1][0].toFixed(2) + ' -> ' + s.keys[k][0].toFixed(2)); });
      const shotAt = (t) => { for (const s of SHOTS) if (t < s.b) return s; return SHOTS[SHOTS.length - 1]; };
      const SET_LIGHT = {
        village: { dir: [-0.85, 0.32, 0.42], c: [-1, 0, -1], size: 14, fog: [12, 55] },
        globe: { dir: [-0.5, 0.58, 0.64], c: [0, 0, 0], size: 12.5, fog: [60, 170] },
        town: { dir: [-0.78, 0.42, 0.3], c: [1, 0, 0], size: 19, fog: [16, 78] },
        heat: { dir: [-0.6, 0.55, 0.55], c: [0, 1, 0], size: 9, fog: [16, 60] },
        twin: { dir: [-0.7, 0.5, 0.45], c: [0, 0, 0], size: 13, fog: [16, 62] },
        chart: { dir: [-0.7, 0.5, 0.5], c: [0, 1, 1], size: 9, fog: [16, 60] },
        profile: { dir: [-0.75, 0.45, 0.48], c: [-1, 1, 0], size: 13, fog: [18, 70] },
      };

      // ============================================================ tracks for the town's weather and the props
      const tk = (keys) => K.track(keys.filter((k) => k != null));
      const COVER = tk([[C[1], 0.25], [W('reality', 'cloudy') - 2, 1], [C[2], 0.9], [C[3], 0.05], [W('arrive', 'clouds') + 0.6, 1], [C[4], 1], [C[5], 1], [W('heavySnow', 'even'), 1], [B.special.b, 0], [C[6], 0], [C[7], 0.15], [C[8], 0.15], [C[9], 0], [C[11], 0.5], [C[12], 0.5], [C[13], 0.55], [B.notGone.a, 0.6], [B.notGone.b, 0.9], [W('seaEffect', 'cold'), 0.3], [C[14], 0.3], [C[15], 1]]);
      const TSNOW = tk([[B.brief.a, 0], [W('brief', 'snow'), 0], [W('brief', 'but'), 0.85, 'out'], [W('brief', 'disappears') + 0.3, 0.85], [B.brief.b + 0.3, 0], [C[5], 0], [C[5] + 0.3, 0.1], [W('heavySnow', 'heavy') + 1.4, 1, 'out'], [W('heavySnow', 'even'), 1], [B.special.a + 1.0, 0],
        [C[11] - 0.1, 0], [C[11], 1], [W('settle', 'melt'), 0.95], [B.settle.b, 0, 'linear'], [C[13] - 0.1, 0], [C[13], 0.5], [W('ccRise', 'close'), 0.5], [W('ccRise', 'warming'), 0], [W('seaEffect', 'snow'), 0], [B.seaSnow.b, 0.9], [C[15] - 0.1, 0.9], [C[15], 0]]);
      const THEAT = tk([[W('protect', 'additional'), 0], [W('protect', 'extreme'), 0.6], [C[6], 0.6], [C[6] + 0.1, 0], [W('store', 'absorbs') - 1, 0], [B.store.b, 0.85], [W('release', 'gradually'), 0.85], [B.release.b, 0.55], [C[8], 0.45], [C[8] + 0.1, 0], [W('seaSnow', 'warm') - 0.4, 0], [W('seaSnow', 'warm') + 1, 0.6], [C[14], 0.6], [C[14] + 0.1, 0]]);
      const TCHILL = tk([[W('release', 'land') - 0.3, 0], [W('release', 'cool') + 1.2, 1], [C[8], 1], [C[8] + 0.1, 0]]);
      const WIND = tk([[C[1], 0.1], [W('reality', 'wind') - 0.3, 0.1], [W('reality', 'wind') + 0.6, 0.75], [B.why.a, 0.4], [C[3], 0.2], [W('arrive', 'strong') - 0.2, 0.2], [W('arrive', 'strong') + 0.6, 1], [C[4], 1], [C[5], 0.5], [B.special.a, 0.1], [C[15], 0.3]]);
      // the light snow / rain of each town scene
      function weather(t, set) {
        const w = { c: [1.5, -1], rx: 12, rz: 10, top: 7.5, bottom: -0.1, rain: 0, snow: 0, melt: 99, wind: 0.1 };
        if (set === 'village') return Object.assign(w, { c: [-1.5, -0.5], rx: 8, rz: 6, top: 6, snow: 0.33, melt: -9, wind: 0.05 });
        if (set === 'chart' || set === 'heat' || set === 'profile') return w;
        if (set === 'twin') return Object.assign(w, { c: [-6, 0], rx: 5, rz: 4, top: 5, snow: seg(t, W('swing', 'extreme'), W('swing', 'extreme') + 1) * 0.35 * (1 - seg(t, B.latter.a, B.latter.a + 1)), melt: -9 });
        w.wind = WIND(t);
        if (t < C[2]) {
          w.rain = seg(t, W('reality', 'rain') - 0.2, W('reality', 'rain') + 1.2) * (1 - seg(t, W('brief', 'snow') - 0.4, W('brief', 'snow'))) * 0.85 + seg(t, W('brief', 'disappears'), B.brief.b) * 0.35;
          w.snow = seg(t, W('brief', 'snow') - 0.3, W('brief', 'snow') + 0.3) * (1 - seg(t, W('brief', 'disappears') - 0.3, W('brief', 'disappears') + 0.5)) * 0.8;
          if (w.snow > 0.01) w.melt = -9;
        } else if (t < C[4]) { w.rain = seg(t, W('arrive', 'rainfall') - 1.2, W('arrive', 'rainfall')); }
        else if (t < C[6]) { w.snow = seg(t, C[5], C[5] + 0.8) * (1 - seg(t, W('heavySnow', 'even'), W('heavySnow', 'mild'))); w.melt = -9; w.wind = 0.3; }
        else if (t > C[9] && t < C[10] && t < B.form.a + 0.6) { w.rain = 0.6 * seg(t, B.precip.a - 0.3, B.precip.a + 0.8) * (1 - seg(t, B.form.a - 0.3, B.form.a + 0.6)); }
        else if (t > C[9] && t < C[10]) { const k = seg(t, W('melt', 'melt'), W('melt', 'melt') + 1); return Object.assign(w, { c: [1.5, -1.2], rx: 2.0, rz: 2.0, top: 9.9, bottom: 0.4, rain: 0.35 * k, snow: 0.35 * k, melt: 6.2, wind: 0 }); }
        else if (t > C[13] && t < C[14]) {
          const sn = (1 - seg(t, B.notGone.a, B.notGone.a + 1.5)) * 0.5 + seg(t, W('seaEffect', 'snow') - 0.8, W('seaEffect', 'snow') + 0.8) * 0.95;
          w.snow = sn; w.rain = (1 - seg(t, B.notGone.a, B.notGone.a + 1.5)) * 0.5;
          w.melt = K.lerp(-9, 3.2, seg(t, W('snowToRain', 'instead') - 0.6, W('snowToRain', 'rain') + 0.4)) * (1 - seg(t, B.notGone.a, B.notGone.a + 0.5)) + -9 * seg(t, B.notGone.a, B.notGone.a + 0.5);
          if (t < W('snowToRain', 'instead') - 0.6) w.rain = 0;
          w.wind = 0.3 + 0.4 * seg(t, B.seaEffect.a, B.seaEffect.a + 2);
        } else if (t > C[15] && t < C[16]) { w.rain = 0.9; w.wind = 0.2; w.c = [0.9, -3.2]; w.rx = 0.75; w.rz = 3.0; w.top = 3.2; w.ds = 0.5; }
        return w;
      }
      // coast / inland thermometer readings
      const thermoT = (t) => {
        if (t > C[7] && t < C[8]) {
          const ph = Math.max(0, t - B.damp.a) * 2.2, sw = seg(t, B.damp.a, B.damp.a + 1.2);
          return { show: [W('coastal', 'coastal'), W('coastal', 'inland')], coast: 2 + 0.7 * Math.sin(ph) * sw, inland: -3 - 4.2 * (0.5 - 0.5 * Math.cos(ph)) * sw, scale: 1.6, dp: 0 };
        }
        if (t > C[11] && t < C[12]) return { show: [W('settle', 'mild'), Infinity], coast: 3, scale: 1.7, dp: 0 };
        if (t > C[13] && t < C[14]) {
          const v = K.lerp(-0.5, 1.5, seg(t, W('ccRise', 'rise'), W('ccRise', 'warming') + 0.6, E.inOut)) - 4.5 * seg(t, B.notGone.a, B.seaEffect.a + 2, E.inOut);
          return { show: [B.cc.a + 0.4, Infinity], coast: v, scale: 1.8, dp: 1 };
        }
        return null;
      };

      // ============================================================ update(t): the whole frame for time t
      const tmpV = new THREE.Vector3();
      function update(t) {
        clock.value = t;
        const shot = shotAt(t), set = shot.set, L = lookAt(t), SL = SET_LIGHT[set], O = SETS[set].pos;
        for (const k in SETS) SETS[k].group.visible = k === set;
        // light and air for this set
        sun.shadow.normalBias = set === 'globe' ? 0.09 : 0.03; skyL.shadow.normalBias = set === 'globe' ? 0.12 : 0.03;
        setLight([O[0] + SL.c[0], O[1] + SL.c[1], O[2] + SL.c[2]], tmpV.set(...SL.dir), SL.size, SL.fog[0], SL.fog[1], SL.size);
        sun.color.copy(L.sun); sun.intensity = L.sunP; skyL.intensity = 0.9 * L.sky; scene.environmentIntensity = L.env;
        skyU.top.value.copy(L.top); skyU.pale.value.copy(L.pale); skyU.haze.value.copy(L.haze); skyU.sunK.value = K.clamp(L.sunP / 3.5, 0.15, 1.2);
        scene.fog.color.copy(L.haze); scene.background.copy(L.haze); TU.wave.value = L.wave;

        // ---- camera
        let camP, aimP, ap = 0.065;
        if (set === 'globe') {
          const [la, lo, d, cy, ay] = shot.turn(t);
          globe.rotation.set(la * D2R, -lo * D2R, 0);
          camP = [O[0], O[1] + cy, O[2] + d]; aimP = [O[0], O[1] + ay, O[2]]; ap = 0.11;
          K.look(camera, camP, aimP); K.focus(camera, Math.hypot(cy - ay * 0.5, d - GR), ap);
        } else {
          const p = shot.pos(t), a = shot.aim(t);
          camP = [O[0] + p[0], O[1] + p[1], O[2] + p[2]]; aimP = [O[0] + a[0], O[1] + a[1], O[2] + a[2]];
          const dist = Math.hypot(p[0] - a[0], p[1] - a[1], p[2] - a[2]);
          K.look(camera, camP, aimP); K.focus(camera, aimP, dist > 18 ? 0.05 : 0.065);
        }
        sky.position.copy(camera.position);

        // ---- weather everywhere
        const w = weather(t, set);
        pour(t, w, O);
        for (let i = 0; i < NG; i++) { const h1 = K.hash(i, 21), on = h1 < w.wind && (set === 'town' || set === 'village'); const x = -16 + (((t * 9 * (0.8 + 0.4 * K.hash(i, 22)) + i * 3.1) % 32) + 32) % 32; K.place(gustIM, i, [O[0] + x, O[1] + 0.7 + 3.0 * K.hash(i, 23), O[2] - 9 + 17 * K.hash(i, 24)], [0, 0.05, 0], on ? [0.8 + 0.6 * K.hash(i, 25), 1, 1] : 0); }
        gustIM.instanceMatrix.needsUpdate = true;

        if (set === 'village') updateVillage(t);
        if (set === 'globe') updateGlobe(t);
        if (set === 'town') updateTown(t, w);
        if (set === 'heat') updateHeat(t);
        if (set === 'twin') updateTwin(t);
        if (set === 'chart') updateChart(t);
        if (set === 'profile') updateProfile(t);

        // ---- the cloud bank between sets
        let wk = null; for (const c of C) if (Math.abs(t - c) < WIPE) wk = c;
        wall.visible = wk != null;
        if (wk != null) {
          const u = (t - wk) / WIPE, dir = C.indexOf(wk) % 2 ? 1 : -1;
          camera.updateMatrixWorld();
          wall.position.copy(camera.position); wall.quaternion.copy(camera.quaternion);
          wall.translateZ(-3.0); wall.translateX(-u * 5.2 * dir); wall.translateY(u * 0.4);
          wall.children.forEach((m, i) => { m.rotation.z = i + t * 0.15; });
        }
        // ---- the window, for "look outside your window"
        const wf = t > C[15] - WIPE && t < C[16];
        winFrame.visible = wf;
        if (wf) {
          winFrame.position.copy(camera.position); winFrame.quaternion.copy(camera.quaternion);
          const thru = seg(t, W('window', 'much larger') - 0.3, W('window', 'much larger') + 0.9, E.in); winFrame.visible = thru < 0.99;
          winFrame.translateZ(-1.0); winFrame.scale.setScalar(0.185 * (1 + 4 * thru));
        }
        // ---- cards turn to the lens
        for (const g of BILL) { if (!g.visible || !g.parent) continue; g.parent.getWorldQuaternion(_q); _q.invert(); g.quaternion.multiplyQuaternions(_q, camera.quaternion); g.getWorldPosition(_p); g.children[0].scale.setScalar(Math.max(1, _p.distanceTo(camera.position) / 15)); }
        for (const f of FLAGS) { if (!f.visible) continue; f.getWorldPosition(_p); f.scale.setScalar(f.userData.base * Math.max(1, _p.distanceTo(camera.position) / 11)); }
      }

      // ------------------------------------------------------------ VILLAGE
      function updateVillage(t) {
        const g = seg(t, W('imagine', 'buried') - 0.4, W('imagine', 'buried') + 1.8, E.out);
        VU.driftAt.forEach(([x, z, s], i) => K.place(VU.drifts, i, [x, vHeight(x, z) - 0.06, z], [0, i, 0], [s * (0.55 + 0.6 * g), s * (0.25 + 0.5 * g), s * (0.5 + 0.45 * g)]));
        VU.drifts.instanceMatrix.needsUpdate = true;
      }

      // ------------------------------------------------------------ GLOBE
      const flowPaths = [CUR.equatorial, CUR.gulf, CUR.nac];
      const growOf = { equatorial: [W('travel', 'warm waters'), B.travel.b + 0.3], gulf: [W('gulf', 'begins'), W('gulf', 'gulf stream') + 0.4], nac: [W('nac', 'extension'), W('nac', 'transports') + 0.6], canary: [W('pump', 'circulation'), W('pump', 'circulation') + 2.4] };
      const landPts = []; { const r = K.rng(55); while (landPts.length < 80) { const la = r.range(48, 64), lo = r.range(32, 95); if (isLand(la, lo)) landPts.push([la, lo, r()]); } }
      const tropPts = Array.from({ length: 40 }, (_, i) => [K.lerp(-6, 20, K.hash(i, 31)), K.lerp(-55, -20, K.hash(i, 32))]);
      function updateGlobe(t) {
        // snow on the continents: spreads from the pole as we "travel north"
        GU.snowGrow.value = K.lerp(0, 60, seg(t, B.north.a - 0.2, B.north.b, E.inOut));
        GU.chill.value = seg(t, W('eastAir', 'colder') - 1, W('eastAir', 'colder') + 1.5) * (1 - seg(t, C[5], C[5] + 0.2));
        GU.cold.value.set(14, 16, 7.5 * seg(t, W('easterly', 'below') - 0.6, W('easterly', 'below') + 1.6, E.inOut) * (1 - seg(t, C[5], C[5] + 0.2)));
        const pulse = (a, len = 2.2) => seg(t, a - 0.2, a + 0.3) * (1 - 0.65 * seg(t, a + 0.6, a + len));
        GU.hiAmt.value = Math.max(t < C[2] ? pulse(W('meet', 'danish'), 3) : 0, t < C[3] ? pulse(W('mild', 'sønderborg')) : 0, t > C[14] && t < C[15] ? pulse(W('sum3', 'elevation')) : 0, t > C[16] ? pulse(W('combined', 'geography')) + pulse(W('example', 'sønderborg'), 9) : 0);
        GU.tropic.value = seg(t, W('travel', 'warm waters') - 0.4, W('travel', 'warm waters') + 1.2) * 0.75 + 0.25 * seg(t, W('solar', 'warms'), W('solar', 'warms') + 1.5) * (1 - seg(t, B.toAir.a, B.toAir.a + 2));
        GU.glowAmt.value = seg(t, W('milderAir', 'milder') - 0.8, W('milderAir', 'milder') + 0.8) * (1 - seg(t, B.onlyPart.a, B.wind.a)) + (t > C[16] ? pulse(W('combined', 'water'), 3) * 0.7 : 0);
        // pins and cards
        PIN.sonderborg.pop(t, W('meet', 'sønderborg'));
        PIN.moscow.pop(t, W('moscow', 'moscow'), B.travel.a + 0.2); PIN.canada.pop(t, W('canada', 'canada') + 0.4, B.travel.a + 0.2);
        { const sw = [[W('meet', 'sønderborg') + 0.15, C[1] + 1], [C[2] - 1, B.moscow.a], [W('mild', 'sønderborg'), B.travel.a + 0.2], [C[4] - 1, C[5] + 1], [W('sum3', 'seawater'), C[15] + 1], [W('example', 'sønderborg') - 0.2, Infinity]];
          const win = sw.find(([, b]) => t < b + 0.4); if (win) PIN.sonderborg.card.pop(t, win[0], win[1]); else PIN.sonderborg.card.group.visible = false; } PIN.moscow.card.pop(t, W('moscow', 'moscow') + 0.15, B.travel.a + 0.2); PIN.canada.card.pop(t, W('canada', 'canada') + 0.5, B.travel.a + 0.2);
        const BLUE = '#2d6fb0', two = (name, v, col) => [{ text: name, size: 120 }, { text: v, size: 132, color: col }];
        PIN.moscow.card.set(t > W('moscow', 'cold') ? two('MOSCOW', NUM.moscowJan, BLUE) : [{ text: 'MOSCOW', size: 120 }]);
        PIN.canada.card.set(t > W('canada', 'below') ? two('THOMPSON, CANADA', NUM.thompsonJan, BLUE) : [{ text: 'THOMPSON, CANADA', size: 120 }]);
        let son = [{ text: 'SØNDERBORG', size: 120 }];
        if (t > W('mild', 'above') && t < B.travel.a + 0.2) son = two('SØNDERBORG', NUM.sonderborgJan, PAL.accent);
        if (t > W('easterly', 'temperatures') - 0.2 && t < C[5] + 1) { const v = Math.round(K.lerp(1, -4, seg(t, W('easterly', 'below') - 0.3, W('easterly', 'below') + 1.4))); son = two('SØNDERBORG', degTxt(v), v < 0 ? BLUE : PAL.accent); }
        PIN.sonderborg.card.set(son);
        T_MOS.pop(t, 1e9); T_CAN.pop(t, 1e9); T_SON.pop(t, 1e9);
        // the traveller climbing north
        const tu = seg(t, B.north.a, B.north.b - 0.5, E.inOut), tla = K.lerp(44, 68, tu), tlo = K.lerp(22, 20, tu);
        PIN.traveller.group.position.copy(ll2v(tla, tlo, GR * 1.004)); PIN.traveller.group.quaternion.setFromUnitVectors(Y, ll2v(tla, tlo));
        PIN.traveller.pop(t, B.north.a - 0.1, B.north.b + 0.4); PIN.traveller.card.pop(t, 1e9);
        lat55.pop(t, W('lat55', 'fifty'), B.travel.a + 0.2);
        lblGulf.pop(t, W('gulf', 'gulf stream'), B.onlyPart.a); lblNac.pop(t, W('nac', 'north atlantic current'), B.onlyPart.a); lblWest.pop(t, W('westerlies', 'westerly'), B.moist.a);
        SUMC.forEach((c, i) => c.pop(t, [W('sum1', 'ocean'), W('sum2', 'prevailing'), W('sum3', 'seawater'), W('sum3', 'elevation')][i], C[15]));
        // the 55°N ring
        const fr = t < W('moscow', 'moscow') ? K.lerp(0, 0.077, seg(t, W('lat55', 'fifty'), W('moscow', 'moscow'))) : t < W('canada', 'canada') + 0.4 ? K.lerp(0.077, 0.70, seg(t, W('moscow', 'moscow') + 0.5, W('canada', 'canada') + 0.4, E.inOut)) : K.lerp(0.70, 1, seg(t, W('canada', 'canada') + 0.6, B.canada.b));
        ring55.visible = t > W('lat55', 'fifty') && t < B.travel.a + 0.3; drawRing(ring55, fr);
        ring55.material.emissiveIntensity = 0.45 + 0.8 * Math.max(0, Math.sin((t - B.notLat.a) * 5)) * seg(t, B.notLat.a, B.notLat.a + 0.3) * (1 - seg(t, B.notLat.b - 0.4, B.notLat.b));
        equator.visible = t > W('lat55', 'equator') && t < B.travel.a + 0.3; drawRing(equator, seg(t, W('lat55', 'equator'), W('lat55', 'equator') + 1.5));
        // ribbons
        for (const k in CUR) { const [a, b] = growOf[k]; CUR[k].U.uGrow.value = seg(t, a, b, E.inOut); }
        const bright = (a, len = 2.5) => seg(t, a - 0.2, a + 0.4) * (1 - seg(t, a + len, a + len + 1));
        const curB = Math.max(bright(W('pump', 'heat transport'), 3), bright(W('sum1', 'ocean'), 2.5), t > C[16] ? bright(W('combined', 'ocean'), 2.2) : 0) - 0.5 * seg(t, B.onlyPart.a, B.onlyPart.a + 1) * (1 - seg(t, B.westerlies.b, B.westerlies.b + 2));
        for (const k in CUR) CUR[k].U.uBright.value = curB;
        travel.mesh.visible = t > B.travel.a && t < B.gulf.b; travel.U.uGrow.value = seg(t, W('travel', 'thousands') - 0.4, W('travel', 'tropics') + 0.4, E.inOut);
        const wg = t < C[3] + 1 ? seg(t, W('wind', 'wind') - 0.2, W('westerlies', 'westerly') + 1.2) : t < C[15] + 1 ? seg(t, W('sum2', 'prevailing') - 0.5, W('sum2', 'prevailing') + 1.2) : seg(t, W('combined', 'atmospheric') - 0.5, W('combined', 'atmospheric') + 1.0) * (1 - seg(t, B.fascinating.a - 0.5, B.fascinating.a + 0.6));
        const westVis = t < C[3] + 1 || (t > C[14] && t < C[15] + 1) || (t > C[16] && t < B.fascinating.a + 0.7);
        const westB = Math.max(bright(W('sum2', 'prevailing'), 2.5), t > C[16] ? bright(W('combined', 'atmospheric'), 2.2) : 0, bright(W('westerlies', 'westerly'), 2));
        WEST.forEach((r, i) => { r.mesh.visible = westVis && wg > 0.01; r.U.uGrow.value = K.clamp(wg * 1.6 - i * 0.08); r.U.uBright.value = westB; });
        EAST.forEach((r, i) => { r.mesh.visible = t > C[4] && t < C[5] + 1; r.U.uGrow.value = seg(t, W('easterly', 'easterly') - 0.3 + i * 0.25, W('easterly', 'easterly') + 2.2 + i * 0.25, E.inOut); });
        thread.mesh.visible = t > C[16]; thread.U.uGrow.value = seg(t, W('connected', 'connected'), W('connected', 'away') + 0.3, E.inOut); thread.U.uBright.value = 0.6 * seg(t, W('example', 'sønderborg'), W('example', 'sønderborg') + 1);
        // heat gems riding the current (equatorial -> Gulf Stream -> North Atlantic Current)
        const flowOn = seg(t, W('nac', 'transports') - 0.5, W('nac', 'transports') + 1) * (1 - 0.6 * seg(t, B.onlyPart.a, B.onlyPart.b)) + (t > C[14] ? 0.4 : 0);
        for (let i = 0; i < 150; i++) {
          const u = (K.hash(i, 41) + t * 0.035 * (0.8 + 0.4 * K.hash(i, 42))) % 1, pi = Math.min(2, Math.floor(u * 3)), lu = u * 3 - pi, path = flowPaths[pi];
          const vis = K.hash(i, 43) < flowOn && lu < path.U.uGrow.value;
          path.at(lu, _p, GR * (1.018 + 0.006 * Math.sin(t * 3 + i))); _p.addScaledVector(_d.set(K.hash(i, 44) - 0.5, K.hash(i, 45) - 0.5, K.hash(i, 46) - 0.5), 0.18);
          placeOn(flowGems, i, _p, vis ? 1 : 0, t * 2 + i);
        }
        flowGems.instanceMatrix.needsUpdate = true;
        for (let i = 0; i < 40; i++) { const u = (K.hash(i, 51) + t * 0.05) % 1, vis = K.hash(i, 52) < CUR.canary.U.uGrow.value * flowOn && u < CUR.canary.U.uGrow.value; CUR.canary.at(u, _p, GR * 1.018); placeOn(canGems, i, _p, vis ? 0.9 : 0, t + i); }
        canGems.instanceMatrix.needsUpdate = true;
        // heat rising off the current into the air
        const riseOn = seg(t, W('toAir', 'transfers') - 0.6, W('toAir', 'transfers') + 1) * (1 - seg(t, B.onlyPart.a, B.onlyPart.b)) + (t > C[3] - 8 && t < C[3] ? 0.6 * seg(t, W('moist', 'moisture') - 0.5, W('moist', 'moisture') + 1) : 0);
        for (let i = 0; i < 90; i++) {
          const ph = (K.hash(i, 61) + t * 0.33) % 1, u = 0.15 + 0.75 * K.hash(i, 62), base = t > C[3] - 8 ? WEST[i % 5] : CUR.nac;
          base.at(t > C[3] - 8 ? u * 0.85 : u, _p, GR * (1.012 + ph * 0.07)); const vis = K.hash(i, 63) < riseOn;
          placeOn(riseGems, i, _p, vis ? Math.sin(ph * Math.PI) * 1.1 : 0, i);
        }
        riseGems.instanceMatrix.needsUpdate = true;
        // heat escaping the continent, fast
        const lossOn = seg(t, W('landLoss', 'lose') - 0.6, W('landLoss', 'lose') + 0.8) * (1 - seg(t, B.easterly.a + 2, B.easterly.a + 4));
        landPts.forEach(([la, lo, ph0], i) => { const ph = (ph0 + t * 0.7) % 1; _p.copy(ll2v(la, lo, GR * (1.02 + ph * 0.16))); placeOn(landGems, i, _p, K.hash(i, 71) < lossOn ? (1 - ph) * 1.1 : 0, i); });
        landGems.instanceMatrix.needsUpdate = true;
        // sunlight arriving in the tropics
        const sunOn = seg(t, W('solar', 'solar') - 0.3, W('solar', 'solar') + 0.6) * (1 - seg(t, B.solar.b - 1, B.solar.b + 0.5));
        sunBall.visible = sunOn > 0.01 || (t > W('travel', 'warm waters') && t < B.gulf.a + 1); sunBall.rotation.set(t * 0.2, t * 0.3, 0);
        sunBall.scale.setScalar(Math.max(0.001, K.spring(t - W('solar', 'solar') + 0.6, 1.8, 0.5) * (1 - seg(t, B.solar.b, B.solar.b + 0.6)) + (t < B.gulf.a + 1 && t > W('travel', 'warm waters') ? 0.7 * seg(t, W('travel', 'warm waters'), W('travel', 'warm waters') + 1) * (1 - seg(t, B.gulf.a, B.gulf.a + 1)) : 0)));
        globe.updateMatrixWorld();
        tropPts.forEach(([la, lo], i) => {
          const ph = (K.hash(i, 81) + t * 0.55) % 1, dst = globe.localToWorld(ll2v(la, lo, GR * 1.01)).sub(globeRoot.position);
          _p.copy(sunBall.position).lerp(dst, ph); K.place(sunGems, i, [_p.x, _p.y, _p.z], [t + i, i, 0], K.hash(i, 82) < sunOn ? 1 : 0);
        });
        sunGems.instanceMatrix.needsUpdate = true;
        // little clouds blowing to Denmark on the westerlies
        const cOn = t > C[3] - 8 && t < C[3] ? seg(t, W('moist', 'moisture') - 0.5, W('moist', 'moisture') + 1) : t > C[14] ? 0.6 : 0;
        for (let i = 0; i < 14; i++) { const r = WEST[i % 8], u = (K.hash(i, 91) + t * 0.045) % 1; r.at(u, _p, GR * 1.075); placeOn(gCloud, i, _p, K.hash(i, 92) < cOn ? 0.28 * Math.sin(Math.min(1, u * 1.2) * Math.PI) : 0, i); }
        gCloud.instanceMatrix.needsUpdate = true;
      }

      // ------------------------------------------------------------ TOWN
      const flagWin = (t, f, wins) => { for (const [a, b] of wins) if (t > a - 0.05 && t < b + 0.5) { f.pop(t, a, b); return; } f.group.visible = false; };
      function updateTown(t, w) {
        TU.snow.value = TSNOW(t); TU.heat.value = THEAT(t); TU.chill.value = TCHILL(t);
        TU.flash.value.set(1.5, 2.0, t > B.coast.a - 1 && t < C[6] ? 1 : 0, W('coast', 'coast'));
        const cover = COVER(t), grey = K.clamp(cover * 0.8 + (t > B.notGone.a && t < C[14] ? 0.3 : 0));
        deckMat.color.copy(WHITE).lerp(STORM, grey);
        DECK.forEach((d, i) => { d.m.visible = cover > 0.02; d.m.position.set(d.x - (1 - cover) * 38 + 0.12 * Math.sin(t * 0.2 + d.ph) + w.wind * 0.3 * Math.sin(t * 0.5 + i), d.y - cover * 0.6, d.z); });
        SHOWER.forEach((m) => { m.visible = t > B.notGone.b && t < C[14]; });
        COL.visible = t > C[9] - WIPE && t < C[10] + 0.5;
        if (COL.visible) {
          colU.cold.visible = t > W('form', 'high'); colU.cold.scale.set(1, Math.max(0.001, K.spring(t - W('form', 'high'), 1.6, 0.6)), 1);
          colU.zero.visible = t > W('fall', 'layers') - 0.4; colU.zero.scale.set(Math.max(0.001, seg(t, W('fall', 'layers') - 0.4, W('fall', 'layers') + 0.3, E.out)), 1, Math.max(0.001, seg(t, W('fall', 'layers') - 0.4, W('fall', 'layers') + 0.3, E.out)));
          colU.warm.visible = t > W('fall', 'warmer'); colU.warm.scale.set(1, Math.max(0.001, K.spring(t - W('fall', 'warmer'), 1.6, 0.6)), 1);
          colU.cards[0].pop(t, W('form', 'well below')); colU.cards[1].pop(t, W('fall', 'layers')); colU.cards[2].pop(t, W('fall', 'warmer') + 0.2);
          const t0 = W('form', 'snowflakes'), tA = B.fall.a, tB = W('fall', 'warmer') - 0.6, tM = W('melt', 'melt'), tD = W('melt', 'turning'), tE = tD + 1.8;
          let fy = 9.6; if (t > tA) fy = K.lerp(9.6, 6.2, seg(t, tA, tB, E.inOut)); if (t > tB) fy = K.lerp(6.2, 4.2, seg(t, tB, tD)); if (t > tD) fy = K.lerp(4.2, 0.6, seg(t, tD, tE, E.in));
          const fs = K.spring(t - t0, 1.6, 0.5) * (1 - 0.75 * seg(t, tB, tM + 0.6)) * (1 - seg(t, tD - 0.5, tD + 0.2));
          colU.flake.visible = t > t0 && fs > 0.01; colU.flake.position.set(0, fy, 0); colU.flake.rotation.set(0.5 * Math.sin(t * 0.9), t * 0.6, 0.3 * Math.sin(t * 0.7)); colU.flake.scale.setScalar(Math.max(0.001, fs));
          const ds = seg(t, tM + 0.3, tD + 0.1, E.out) * (1 - seg(t, tE - 0.1, tE + 0.1));
          colU.drop.visible = ds > 0.01; colU.drop.position.set(0, fy - 0.05, 0); colU.drop.scale.setScalar(Math.max(0.001, ds));
          colU.cloud.visible = t > B.form.a;
        }
        // flags
        flagWin(t, TF.sonderborg, [[C[1] + 0.6, B.reality.b], [B.coast.a, C[6] - 0.5]]);
        flagWin(t, TF.castle, [[C[1] + 1.4, W('reality', 'wind')]]);
        flagWin(t, TF.alssund, [[W('coast', 'waterways'), C[6] - 0.5]]); flagWin(t, TF.als, [[W('coast', 'islands'), C[6] - 0.5]]); flagWin(t, TF.baltic, [[W('coast', 'baltic'), C[6] - 0.5]]);
        // thermometers
        const th = thermoT(t);
        thCoast.group.visible = !!th && t > th.show[0]; thInland.group.visible = !!th && th.inland != null && t > th.show[1];
        if (th) {
          const pc = K.spring(t - th.show[0], 2.4, 0.45), pi = K.spring(t - th.show[1], 2.4, 0.45);
          thCoast.group.scale.set(th.scale, th.scale * Math.max(0.001, pc), th.scale); thCoast.set(th.coast, th.dp);
          if (th.inland != null) { thInland.group.scale.set(th.scale, th.scale * Math.max(0.001, pi), th.scale); thInland.set(th.inland, th.dp); }
        }
        thInland.group.position.set(-13, tHeight(-13, -2.5), -2.5);
        // trees bend in the wind, the mill turns, boats ride the swell
        for (const k in treeInst) { plants[k].forEach((q, i) => { const lean = w.wind * 0.1 * (0.6 + 0.4 * Math.sin(t * 2.6 + q.ph)); K.place(treeInst[k], i, [q.x, q.y, q.z], [lean * 0.3, q.rot, -lean], q.s); }); treeInst[k].instanceMatrix.needsUpdate = true; }
        millSails.rotation.z = -t * (0.5 + w.wind * 1.5);
        const wv = (x, z) => 0.075 * TU.wave.value * (Math.sin(x * 1.25 + t * 1.35) * Math.cos(z * 1.05 - t * 1.1) * 0.6 + Math.sin(x * 2.7 - z * 2.2 + t * 2.3) * 0.4);
        BOATS.forEach((b, i) => { const a = t * b.v * 0.12 + i, x = b.v ? b.x + 2.2 * Math.cos(a) : b.x, z = b.v ? b.z + 1.2 * Math.sin(a) : b.z, ry = b.v ? -a - Math.PI / 2 : b.ry; b.m.position.set(x, wv(x, z) + 0.02, z); b.m.rotation.set(0.08 * Math.sin(t * 1.3 + i), ry, (wv(x + 0.3, z) - wv(x - 0.3, z)) * 1.2); });
        // heat gems: sinking into the sea (summer) or lifting out of it (winter, and as moisture for sea-effect snow)
        const down = seg(t, W('store', 'absorbs') - 1.2, W('store', 'absorbs')) * (1 - seg(t, B.store.b, B.store.b + 0.6));
        const up = Math.max(seg(t, W('protect', 'additional') - 0.6, W('protect', 'additional') + 0.6) * (1 - seg(t, C[6] - 0.3, C[6])), seg(t, W('release', 'releases') - 0.6, W('release', 'releases') + 0.8) * (1 - seg(t, B.coastal.a + 1, B.coastal.a + 3)), seg(t, W('seaEffect', 'moisture') - 1, W('seaEffect', 'moisture') + 0.6) * (1 - seg(t, C[14] - 0.5, C[14])));
        seaPts.forEach(([x, z, h1, h2], i) => {
          const ph = (h1 + t * 0.32) % 1; let y = 0, s = 0;
          if (h2 < down) { y = 4.5 * (1 - ph); s = Math.sin(ph * Math.PI) * 1.1; } else if (h2 < up) { y = 0.05 + ph * 3.4; s = Math.sin(ph * Math.PI) * 1.1; }
          K.place(townGems, i, [x + 0.3 * Math.sin(ph * 6 + i), y, z], [0, ph * 5 + i, 0], s);
        });
        townGems.instanceMatrix.needsUpdate = true;
        // cold air over the bay, mild westerly gusts in the rain scene
        COLDT.forEach((c, i) => { c.mesh.visible = t > B.seaEffect.a - 1 && t < C[14]; c.U.uGrow.value = seg(t, W('seaEffect', 'cold') - 0.3 + i * 0.3, W('seaEffect', 'cold') + 1.8 + i * 0.3, E.inOut); });
        WESTT.forEach((c, i) => { c.mesh.visible = t > C[3] && t < C[4]; c.U.uGrow.value = seg(t, W('arrive', 'reaches') + i * 0.4, W('arrive', 'strong') + i * 0.4, E.inOut); });
      }

      // ------------------------------------------------------------ LAB: heat
      function updateHeat(t) {
        LF.land.pop(t, B.shc.a + 0.4); LF.water.pop(t, B.shc.a + 0.8); LF.shc.pop(t, W('shc', 'specific'));
        const tE = W('energy', 'energy'), tS = W('slow', 'summer'), tW = W('slow', 'winter');
        const landV = K.lerp(10, 24, seg(t, tE, B.energy.b, E.out)) + 5 * seg(t, tS, tS + 0.8, E.out) - 33 * seg(t, tW, tW + 0.9, E.inOut);
        const waterV = K.lerp(10, 12.5, seg(t, tE, B.energy.b, E.out)) + 2.5 * seg(t, tS, tS + 1.2, E.out) - 4 * seg(t, tW, tW + 1.2, E.inOut);
        thLand.set(landV); thWater.set(waterV);
        const sp = (a) => Math.max(0.001, K.spring(t - a, 2.4, 0.45));
        thLand.group.scale.set(1, sp(B.energy.a - 0.6), 1); thWater.group.scale.set(1, sp(B.energy.a - 0.4), 1);
        thLand.group.visible = t > B.energy.a - 0.6; thWater.group.visible = t > B.energy.a - 0.4;
        const win = seg(t, tW, tW + 0.9, E.inOut);
        labSun.position.y = 4.3 - 0.9 * win; labSun.material.emissiveIntensity = 2.2 * (1 - 0.55 * win) * (1 + 0.25 * seg(t, tS, tS + 0.5) * (1 - win)); labSun.rotation.set(t * 0.3, t * 0.2, 0);
        const on = seg(t, tE - 0.4, tE + 0.4) * (1 - seg(t, B.energy.b + 0.3, B.energy.b + 0.9));
        for (let i = 0; i < 40; i++) {
          const ph = (K.hash(i, 3) + t * 0.6) % 1, side = i % 2 ? BLK.water : BLK.land, tx = side[0] + (K.hash(i, 4) - 0.5) * 1.4, tz = side[2] + (K.hash(i, 5) - 0.5) * 1.4;
          K.place(labGems, i, [K.lerp(labSun.position.x, tx, ph), K.lerp(labSun.position.y, 2.45, ph), K.lerp(labSun.position.z, tz, ph)], [t * 2 + i, i, 0], K.hash(i, 6) < on ? 1.2 * (1 - ph * 0.4) : 0);
        }
        labGems.instanceMatrix.needsUpdate = true;
      }
      // ------------------------------------------------------------ LAB: twin towns
      function updateTwin(t) {
        TWU.towns.forEach((m, i) => { const a = K.spring(t - W('twins', 'two') - i * 0.15, 2.2, 0.45); m.visible = a > 0.001; m.scale.set(1, Math.max(0.001, a), 1); });
        const lg = seg(t, W('twins', 'latitude') - 0.2, W('twins', 'latitude') + 0.8, E.out); TWU.line.visible = lg > 0; TWU.line.scale.set(Math.max(0.001, lg), 1, 1);
        TWU.lat.pop(t, W('twins', 'latitude') + 0.3);
        const ph = Math.max(0, t - B.swing.a - 0.5) * 2.0, cold = seg(t, W('swing', 'extreme') - 0.5, W('swing', 'extreme') + 1.5, E.inOut);
        TWU.th[0].set(K.lerp(1, -9, cold) - 4 * Math.sin(ph) * cold); TWU.th[1].set(2 + 0.8 * Math.sin(ph) * seg(t, W('swing', 'smaller'), W('swing', 'smaller') + 1));
        TWU.th.forEach((th, i) => { const a = K.spring(t - (i ? W('swing', 'coastal') : W('swing', 'continental')), 2.4, 0.45); th.group.visible = a > 0.001; th.group.scale.set(1, Math.max(0.001, a), 1); });
        TWU.flags.cont.pop(t, W('terms', 'continental')); TWU.flags.mar.pop(t, W('terms', 'maritime')); TWU.flags.son.pop(t, W('latter', 'sønderborg'));
      }
      // ------------------------------------------------------------ LAB: chart
      function updateChart(t) {
        CH.src.pop(t, W('dmi', 'danish'));
        const pg = seg(t, W('dmi', 'average') - 0.3, W('dmi', 'average') + 0.6, E.out); CH.plane.visible = pg > 0; CH.plane.scale.set(Math.max(0.001, pg), 1, Math.max(0.001, pg));
        CH.zero.pop(t, W('dmi', 'average') + 0.3);
        CH.bars.forEach((b, i) => {
          const tb = W('dmi', ['december', 'january', 'february'][i]), a = K.spring(t - tb, 1.9, 0.55);
          b.m.visible = t > tb; b.m.scale.set(1, Math.max(0.001, a * b.h), 1); b.lab.pop(t, tb); b.val.pop(t, tb + 0.35); b.val.group.position.set(b.x, 0.4 + a * b.h + 0.12, -0.4);
        });
        const tz = ['snowfall', 'sleet', 'rain'].map((wd) => W('degrees', wd));
        CH.zones.forEach((z, i) => { const a = K.spring(t - tz[i], 2.2, 0.45); z.m.visible = t > tz[i]; z.m.scale.set(1, Math.max(0.001, a), 1); z.f.pop(t, tz[i] + 0.1); });
        for (let i = 0; i < 90; i++) {
          const zi = i % 3, on = t > tz[zi] + 0.2, x = CH.zones[zi].x + (K.hash(i, 1) - 0.5) * 1.6, z = 2.6 + (K.hash(i, 2) - 0.5) * 0.6;
          const flakeK = zi === 0 || (zi === 1 && i % 2 === 0), sp = flakeK ? 0.55 : 2.2, ph = (K.hash(i, 3) + t * sp / 2.4) % 1, y = 2.9 - ph * 2.4;
          K.place(CH.flakes, i, [x + (flakeK ? 0.1 * Math.sin(t * 2 + i) : 0), y, z], [t + i, i, 0], on && flakeK ? 1 : 0);
          K.place(CH.drops, i, [x, y, z], null, on && !flakeK ? 1 : 0);
        }
        CH.flakes.instanceMatrix.needsUpdate = true; CH.drops.instanceMatrix.needsUpdate = true;
      }
      // ------------------------------------------------------------ LAB: profile
      function updateProfile(t) {
        PR.snow.value = 0;
        PR.flags.son.pop(t, W('low', 'low')); PR.flags.scand.pop(t, W('mountains', 'norway'));
        const tr = W('mountains', 'temperatures');
        const rg = seg(t, tr - 0.6, tr + 0.4, E.out); PR.ruler.visible = rg > 0; PR.ruler.scale.set(1, Math.max(0.001, rg), 1);
        PR.ticks.forEach((c, i) => c.pop(t, tr + i * 0.45));
      }

      // labels on the globe are never hidden behind its limb
      for (const g of BILL) { let p = g.parent; while (p && p !== globeRoot) p = p.parent; if (p) g.traverse((o) => { if (o.isMesh) { o.material.depthTest = false; o.renderOrder = 10; } }); }
      return { update };
    },
