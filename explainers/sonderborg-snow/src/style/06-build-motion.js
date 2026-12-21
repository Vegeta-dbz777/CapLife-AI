
      // ============================================================ things that move across sets
      // precipitation: one pool of rain streaks and one of flakes, poured over whichever set is on camera.
      // Flakes above `melt` stay flakes; below it they are drops (that is how snow turns to rain on the way down).
      const NP = 900, rainMat = new THREE.MeshStandardMaterial({ color: '#e3f4ff', emissive: '#bfe2f5', emissiveIntensity: 0.45, flatShading: true, roughness: 0.3 });
      const flakeMat = new THREE.MeshStandardMaterial({ color: '#ffffff', emissive: '#e8f1ff', emissiveIntensity: 0.4, flatShading: true, roughness: 0.6 });
      const rainIM = new THREE.InstancedMesh(dropGeo(0.016, 0.13), rainMat, NP), snowIM = new THREE.InstancedMesh(dropGeo(0.045, 0.045), flakeMat, NP);
      for (const m of [rainIM, snowIM]) { m.frustumCulled = false; m.castShadow = false; scene.add(m); }
      const PQ = Array.from({ length: NP }, (_, i) => ({ x: K.hash(i, 1) * 2 - 1, z: K.hash(i, 2) * 2 - 1, ph: K.hash(i, 3), on: K.hash(i, 4), sp: 0.8 + 0.4 * K.hash(i, 5), sw: K.hash(i, 6) * 6.28 }));
      function pour(t, w, origin) {
        const H = w.top - w.bottom;
        PQ.forEach((q, i) => {
          const x0 = origin[0] + w.c[0] + q.x * w.rx, z0 = origin[2] + w.c[1] + q.z * w.rz;
          // rain
          let y = w.top - (((t * 7.5 * q.sp + q.ph * H) % H) + H) % H, show = q.on < w.rain && y < w.melt;
          K.place(rainIM, i, [x0 + w.wind * (w.top - y) * 0.25, origin[1] + y, z0], [0, 0, -w.wind * 0.25], show ? w.ds || 1 : 0);
          // snow
          y = w.top - (((t * 0.95 * q.sp + q.ph * H) % H) + H) % H; show = q.on < w.snow && y > w.melt - 0.2;
          const sx = x0 + 0.28 * Math.sin(t * 1.3 + q.sw) + w.wind * (w.top - y) * 0.6;
          K.place(snowIM, i, [sx, origin[1] + y, z0 + 0.2 * Math.cos(t * 1.1 + q.sw)], [t * 2 + q.sw, t * 1.5, 0], show ? 1 + 0.5 * q.sp : 0);
        });
        rainIM.instanceMatrix.needsUpdate = true; snowIM.instanceMatrix.needsUpdate = true;
      }
      // gusts: thin pale streaks racing across when the wind is up
      const NG = 36, gustIM = new THREE.InstancedMesh(facet(new THREE.BoxGeometry(1.4, 0.025, 0.05), () => new THREE.Color('#ffffff')), new THREE.MeshStandardMaterial({ color: '#ffffff', emissive: '#ffffff', emissiveIntensity: 0.3, transparent: true, opacity: 0.75 }), NG);
      gustIM.frustumCulled = false; gustIM.castShadow = false; scene.add(gustIM);
      // heat in the town's sea: gems that sink in (storing) or lift out (releasing)
      const seaPts = []; { const r = K.rng(91); while (seaPts.length < 140) { const x = r.range(-12, 16), z = r.range(-8, 14); if (tHeight(x, z) < -0.2 && Math.hypot(x - 1.5, z - 2) < 14) seaPts.push([x, z, r(), r()]); } }
      const townGems = new THREE.InstancedMesh(dropGeo(0.06, 0.1), gemMat, seaPts.length); townGems.frustumCulled = false; townGems.castShadow = false; town.add(townGems);
      // cold air over the bay: icy streamers flowing in from the east
      function streamer(pts, { width = 0.35, colour = PAL.coldPale, flash = '#ffffff', segs = 90, dash = 7, speed = 0.9 } = {}) {
        const curve = new THREE.CatmullRomCurve3(pts.map(V3), false, 'centripetal'), P = curve.getSpacedPoints(segs);
        const pos = [], col = [], nor = [], cen = [], aS = [], aX = [];
        for (let i = 0; i < segs; i++) {
          const a = P[i], b = P[i + 1], tg = b.clone().sub(a).normalize(), side = new THREE.Vector3().crossVectors(Y, tg).normalize();
          const s0 = i / segs, s1 = (i + 1) / segs, w0 = width * smooth(0, 0.1, s0) * (1 - 0.8 * smooth(0.85, 1, s0)), w1 = width * smooth(0, 0.1, s1) * (1 - 0.8 * smooth(0.85, 1, s1));
          const q = [a.clone().addScaledVector(side, -w0 / 2), a.clone().addScaledVector(side, w0 / 2), b.clone().addScaledVector(side, -w1 / 2), b.clone().addScaledVector(side, w1 / 2)];
          for (const tri of [[q[0], q[2], q[1]], [q[1], q[2], q[3]]]) {
            _n.subVectors(tri[1], tri[0]).cross(_m.subVectors(tri[2], tri[0])); if (_n.y < 0) { tri.reverse(); _n.negate(); } _n.normalize(); _m.copy(tri[0]).add(tri[1]).add(tri[2]).divideScalar(3);
            const kc = tone(colour, i * 3.3 + tri[0].x, 0.8);
            for (const v of tri) { pos.push(v.x, v.y, v.z); nor.push(_n.x, _n.y, _n.z); col.push(kc.r, kc.g, kc.b); cen.push(_m.x, _m.y, _m.z); aS.push((s0 + s1) / 2); aX.push(0); }
          }
        }
        const g = new THREE.BufferGeometry();
        for (const [nm, arr, sz] of [['position', pos, 3], ['normal', nor, 3], ['color', col, 3], ['aCen', cen, 3], ['aS', aS, 1], ['aX', aX, 1]]) g.setAttribute(nm, new THREE.Float32BufferAttribute(arr, sz));
        const U = { uGrow: { value: 0 }, uBright: { value: 0 }, uFlash: { value: new THREE.Color(flash) }, uDash: { value: dash }, uSpeed: { value: speed } };
        const mat = faceted({ roughness: 0.6, glow: 0.15, uniforms: U, double: true, head: 'attribute float aS, aX; uniform float uGrow, uBright, uDash, uSpeed; uniform vec3 uFlash;\n',
          body: 'float gv = clamp((uGrow * 1.02 - aS) / 0.03, 0.0, 1.0); transformed = mix(aCen, transformed, gv);',
          tint: 'float ph = fract(aS * uDash - uTime * uSpeed); float chv = smoothstep(0.0, 0.06, ph) * (1.0 - smoothstep(0.2, 0.28, ph)); vColor.rgb = mix(vColor.rgb, uFlash, chv * 0.6) * (1.0 + uBright * 0.6);\n' });
        const m = mesh(g, mat, { cast: false }); m.frustumCulled = false; return { mesh: m, U };
      }
      const COLDT = [[[24, 2.4, 6], [16, 1.9, 5.5], [9, 1.5, 6.2], [3, 1.6, 5], [-2, 1.9, 2]], [[24, 3.0, 2], [16, 2.5, 2.8], [10, 2.1, 3.2], [4, 2.2, 1.5], [-1, 2.6, -1]], [[23, 1.8, 10], [15, 1.5, 9], [8, 1.2, 9], [2, 1.3, 7.6], [-3, 1.7, 5]]].map((p) => streamer(p));
      for (const c of COLDT) town.add(c.mesh);
      // westerly gusts into the town: warm-white streamers from the west
      const WESTT = [[[-24, 2.6, -2], [-14, 2.2, -1], [-6, 2.0, -1.5], [2, 2.4, -2], [9, 2.8, -1]], [[-24, 3.4, 3], [-15, 3.0, 2.5], [-6, 2.8, 2], [3, 3.1, 1], [10, 3.5, 1.5]]].map((p) => streamer(p, { colour: PAL.paper, flash: PAL.accent }));
      for (const c of WESTT) town.add(c.mesh);
      // the column of air above the town: cold on top, warm below, the 0 °C line between them
      const COL = new THREE.Group(); COL.position.set(1.5, 0, -1.2); town.add(COL);
      const colU = {};
      {
        const slabG = (h, col, seed) => { const g = new THREE.BoxGeometry(4.4, h, 4.4, 3, 3, 3); jitter(g, 0.03, seed); g.translate(0, h / 2, 0); return facet(g, (c, n, i) => tone(col, i + seed, 0.6)); };
        colU.cold = mesh(slabG(4.0, PAL.coldPale, 3), faceted({ opacity: 0.32, roughness: 0.4, glow: 0.2 }), { cast: false }); colU.cold.position.y = 6.2;
        colU.warm = mesh(slabG(5.8, PAL.glow, 5), faceted({ opacity: 0.22, roughness: 0.4, glow: 0.2 }), { cast: false }); colU.warm.position.y = 0.4;
        const pl = new THREE.BoxGeometry(4.6, 0.06, 4.6, 4, 1, 4); jitter(pl, 0.01, 2);
        colU.zero = mesh(facet(pl, (c, n, i) => tone(PAL.cold, i, 0.6)), faceted({ opacity: 0.7, glow: 0.3 }), { cast: false }); colU.zero.position.y = 6.2;
        colU.cards = [['−8 °C', 8.6, '#2d6fb0'], ['0 °C', 6.35, '#2d6fb0'], ['+3 °C', 3.0, PAL.accent]].map(([txt, y, c]) => { const k = card([{ text: txt, size: 120, color: c }], { height: 0.62 }); k.group.position.set(2.75, y, 0.6); COL.add(k.group); BILL.push(k.group); return k; });
        colU.cloud = mesh(unfold(cloudGeo(PUFFS[1], 61), { from: [0, 0, 0], start: B.form.a + 0.2, duration: 1.6 }), faceted({ unfold: true, fold: 0.42, glow: 0.22 })); colU.cloud.scale.setScalar(1.5); colU.cloud.position.y = 10.25;
        colU.flake = mesh(flakeGeo(0.55), faceted({ roughness: 0.5, glow: 0.35, double: true }), { cast: false });
        colU.drop = mesh(dropGeo(0.17, 0.27, '#9fd6ea'), faceted({ roughness: 0.15, glow: 0.2 }), { cast: false });
        COL.add(colU.cold, colU.warm, colU.zero, colU.cloud, colU.flake, colU.drop);
        colU.small = Array.from({ length: 40 }, (_, i) => ({ x: (K.hash(i, 1) - 0.5) * 3.8, z: (K.hash(i, 2) - 0.5) * 3.8, ph: K.hash(i, 3) }));
      }

      // ---- the scene change: a bank of cloud drifts across the lens and the next set is behind it
      const wall = new THREE.Group(); scene.add(wall);
      {
        const wm = faceted({ glow: 0.32 }), r = K.rng(404);
        for (let i = 0; i < 22; i++) { const m = mesh(cloudGeo(PUFFS[i % 3], 500 + i), wm, { cast: false, receive: false }); m.position.set(r.range(-2.6, 2.6), r.range(-1.3, 1.3), r.range(-0.6, 0.6)); m.scale.setScalar(r.range(0.75, 1.15)); m.rotation.set(Math.PI / 2 + r.range(-0.3, 0.3), r.range(-0.4, 0.4), r.range(0, 6)); wall.add(m); }
      }
      const WIPE = 0.65;
