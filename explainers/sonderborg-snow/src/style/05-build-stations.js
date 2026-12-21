
      // ============================================================ VILLAGE: what winter in the north is imagined to be
      const village = addSet('village', [700, 0, 0]);
      const VU = { snow: { value: 1 }, drift: { value: 0 } };
      const lake = [2.6, -2.2, 3.1];
      const vHeight = (x, z) => { const dl = Math.hypot(x - lake[0], (z - lake[1]) * 1.25) / lake[2]; let h = 0.25 + 0.55 * N.fbm(x * 0.12, z * 0.12, 4, 3) + 1.6 * smooth(6, 16, -z) + 0.6 * smooth(4, 12, Math.abs(x + 1)); if (dl < 1.25) h = K.lerp(-0.18, h, smooth(0.85, 1.25, dl)); return h; };
      {
        const pts = scatter([-40, -40, 40, 24], (x, z) => 0.55 * (1 + Math.max(Math.abs(x) - 9, -9 - z, z - 7, 0) * 0.22), 9);
        const g = facet(surface(pts, vHeight), (c, n) => { const key = c.x * 9.1 + c.z * 3.7 + c.y; return tone(n.y < 0.72 ? (K.hash(key, 2) < 0.5 ? PAL.rock : PAL.snowShade) : c.y < -0.1 ? PAL.bed : PAL.meadow, key, 1); });
        village.add(mesh(g, faceted({ snow: VU.snow })));
        const ip = scatter([lake[0] - 4, lake[1] - 4, lake[0] + 4, lake[1] + 4], () => 0.6, 12, 2).filter(([x, z]) => Math.hypot(x - lake[0], (z - lake[1]) * 1.25) < lake[2] * 1.02);
        const ig = facet(surface(ip, () => -0.04), (c) => tone(K.hash(c.x, c.z) < 0.5 ? PAL.ice : PAL.iceDeep, c.x * 7 + c.z * 3, 1.2));
        village.add(mesh(ig, faceted({ roughness: 0.22 }), { cast: false }));
        const vh = [], r = K.rng(5);
        const street = (x) => -0.2 + 0.18 * Math.sin(x * 0.5);
        for (let x = -6.2; x < 1.2; x += r.range(0.85, 1.1)) for (const s of [-1, 1]) {
          const z = street(x) + s * r.range(0.85, 1.05), w = r.range(0.5, 0.75);
          vh.push(place(houseGeo(w, 0.6, r.range(0.45, 0.62), r.pick(['#b5523b', '#c9643f', PAL.front[0], PAL.castle, '#8a4b3c']), PAL.roof[r.int(0, 3)], vh.length + 50, { roofH: 0.52 }), x, vHeight(x, z) - 0.03, z, s > 0 ? 0 : Math.PI));
        }
        // a little church at the end of the street
        vh.push(place(houseGeo(0.8, 0.55, 0.62, PAL.castle, PAL.roof[0], 99, { roofH: 0.5 }), -7.4, vHeight(-7.4, 0) - 0.03, 0, Math.PI / 2));
        const tw = new THREE.BoxGeometry(0.34, 1.1, 0.34); tw.translate(0, 0.55, 0); vh.push(place(facet(tw, (c, n, i) => tone(PAL.castle, i)), -7.4, vHeight(-7.4, 0.55), 0.55));
        const sp = new THREE.ConeGeometry(0.3, 0.6, 4); sp.rotateY(Math.PI / 4); sp.translate(0, 1.4, 0); vh.push(place(facet(sp, (c, n, i) => tone(PAL.roof[0], i)), -7.4, vHeight(-7.4, 0.55), 0.55));
        village.add(mesh(merge(vh), faceted({ snow: VU.snow })));
        const vt = [];
        for (let i = 0; i < 900; i++) { const x = r.range(-16, 16), z = r.range(-14, 6), d = Math.hypot(x - lake[0], (z - lake[1]) * 1.25); if (d < lake[2] + 0.4 || Math.abs(z - street(x)) < 1.7 && x < 1.6 && x > -8 || N.fbm(x * 0.3, z * 0.3, 2, 2) < -0.02) continue; vt.push({ x, z, s: r.range(0.6, 1.1), rot: r.range(0, 6) }); }
        const pm = new THREE.InstancedMesh(pineGeo(8), faceted({ snow: VU.snow }), vt.length); pm.castShadow = true; pm.receiveShadow = true; pm.frustumCulled = false;
        vt.forEach((q, i) => K.place(pm, i, [q.x, vHeight(q.x, q.z) - 0.03, q.z], [0, q.rot, 0], q.s)); village.add(pm);
        // snow drifts heaped along the street: they swell as the street is "buried"
        const dg = facet(jitter(new THREE.IcosahedronGeometry(0.5, 1), 0.06, 3), (c, n, i) => tone(n.y > 0.4 ? PAL.snow : PAL.snowShade, i, 0.4));
        const drifts = new THREE.InstancedMesh(dg, faceted(), 26); drifts.castShadow = true; drifts.receiveShadow = true; drifts.frustumCulled = false; village.add(drifts);
        VU.drifts = drifts; VU.driftAt = Array.from({ length: 26 }, (_, i) => { const x = -6.8 + i * 0.3, s = i % 2 ? 1 : -1; return [x, street(x) + s * 0.45 * K.hash(i, 2), 0.6 + 0.5 * K.hash(i, 3)]; });
      }

      // ============================================================ LAB: little paper-table dioramas for the physics
      // Each one stands on its own faceted islet in the same sea and light, far from the others.
      function islet(group, { rx = 7, rz = 5, h = 0.35, seed = 1, colour = 'meadow', sea = true, spacing = 0.5, cx = 0, cz = 0 } = {}) {
        const hgt = (x, z) => { x -= cx; z -= cz; const d = 1 - Math.hypot(x / rx, z / rz) + 0.12 * N.fbm(x * 0.3 + seed, z * 0.3, seed, 2); return d > 0 ? 0.08 + h * smooth(0, 0.25, d) : Math.max(-1.2, d * 3); };
        const pts = scatter([cx - rx * 2.2, cz - rz * 2.2, cx + rx * 2.2, cz + rz * 2.2], (x, z) => spacing * (1 + Math.max(0, Math.hypot((x - cx) / rx, (z - cz) / rz) - 1) * 1.2), seed);
        group.add(mesh(facet(surface(pts, hgt), (c, n) => { const key = c.x * 5.1 + c.z * 3.3 + seed; return tone(c.y < 0.04 ? PAL.sand : n.y < 0.8 ? PAL.grass : PAL[colour], key); }), faceted()));
        if (sea) { const sp = scatter([-70, -70, 70, 50], (x, z) => 0.7 * (1 + Math.max(0, Math.hypot(x, z) - 8) * 0.25), seed + 3); group.add(mesh(facet(surface(sp, () => 0), (c) => { const dp = -hgt(c.x, c.z); return tone(dp < 0.06 ? PAL.foam : dp < 0.45 ? PAL.seaShallow : dp < 1.0 ? PAL.sea : PAL.seaDeep, c.x * 3.1 + c.z * 7.7, 1.1); }), faceted({ roughness: 0.3, wave: 0.075, waveAmp: TU.wave }), { cast: false })); }
        return hgt;
      }
      // ---- HEAT: a block of land and a block of water under the same sun
      const lab = addSet('heat', [-700, 0, 0]);
      const LU = { sunGlow: { value: 1 } };
      islet(lab, { rx: 7.5, rz: 5, seed: 3 });
      const BLK = { land: [-1.55, 0.45, 0], water: [1.55, 0.45, 0] };
      {
        const s = 2.0, top = 0.45 + s / 2, lb = [];
        const box = new THREE.BoxGeometry(s, s, s, 3, 3, 3); jitter(box, 0.02, 4);
        lb.push(facet(box, (c, n, i) => tone(n.y > 0.5 ? PAL.meadow : c.y > 0.65 ? PAL.grass : c.y > -0.2 ? PAL.soil : PAL.trunk, i, 1.1)));
        const lm = mesh(merge(lb), faceted()); lm.position.set(...BLK.land); lab.add(lm);
        // the water block: glassy sides, a heaving top
        const side = new THREE.BoxGeometry(s, s * 0.94, s, 3, 3, 3); side.translate(0, -s * 0.03, 0);
        const wm = mesh(facet(side, (c, n, i) => tone(n.y > 0.5 ? PAL.seaShallow : c.y > 0.3 ? PAL.sea : PAL.seaDeep, i, 1.2)), faceted({ roughness: 0.25 })); wm.position.set(...BLK.water); lab.add(wm);
        const tp = []; for (let i = 0; i <= 6; i++) for (let j = 0; j <= 6; j++) tp.push([-s / 2 + (s * i) / 6 + (i % 6 ? (K.hash(i, j) - 0.5) * 0.12 : 0), -s / 2 + (s * j) / 6 + (j % 6 ? (K.hash(j, i) - 0.5) * 0.12 : 0)]);
        const wt = mesh(facet(surface(tp, () => 0), (c, n, i) => tone(PAL.seaShallow, i * 3.1, 1.3)), faceted({ roughness: 0.25, wave: 0.05 }), { cast: false }); wt.position.set(BLK.water[0], top - 0.03, BLK.water[2]); lab.add(wt);
      }
      const thLand = thermometer({ height: 1.5, lo: -10, hi: 30, card: 0.62 }), thWater = thermometer({ height: 1.5, lo: -10, hi: 30, card: 0.62 });
      thLand.group.position.set(BLK.land[0] + 0.55, 1.45, BLK.land[2] + 0.55); thWater.group.position.set(BLK.water[0] + 0.55, 1.42, BLK.water[2] + 0.55);
      lab.add(thLand.group, thWater.group); BILL.push(thLand.readout.group, thWater.readout.group);
      const LF = { land: flag('', 'LAND', { height: 0.95, side: -1 }), water: flag('', 'WATER', { height: 0.95 }), shc: flag('', 'SPECIFIC HEAT CAPACITY', { height: 4.4 }) };
      LF.land.group.position.set(-2.95, 0.4, 0.9); LF.water.group.position.set(2.95, 0.4, 0.9); LF.shc.group.position.set(-0.95, 0.4, -1.6);
      for (const k in LF) lab.add(LF[k].group);
      const labSun = new THREE.Mesh(new THREE.IcosahedronGeometry(0.55, 1), new THREE.MeshStandardMaterial({ color: '#ffd9a0', emissive: '#ffb45c', emissiveIntensity: 2.2, flatShading: true, roughness: 0.6 }));
      labSun.position.set(-3.4, 4.3, -2.6); lab.add(labSun);
      const labGems = new THREE.InstancedMesh(dropGeo(0.06, 0.1), gemMat, 40); labGems.frustumCulled = false; lab.add(labGems);

      // ---- TWIN: two identical towns on one latitude, one inland, one on an island
      const twin = addSet('twin', [-700, 0, 300]);
      const TWU = {};
      {
        const hgt = islet(twin, { rx: 1.8, rz: 1.5, h: 0.2, seed: 8, spacing: 0.4, cx: 6 });
        islet(twin, { rx: 1.8, rz: 1.5, h: 0.2, seed: 8, spacing: 0.4, cx: -6, sea: false });
        TWU.isle = hgt;
        const contH = (x, z) => 0.18 + 0.25 * N.fbm(x * 0.2, z * 0.2, 6, 2) + 0.6 * smooth(4, 14, Math.hypot(x + 6, z) - 2);
        // the continent: a big plate of land that unfolds outward from the left town
        const cpts = scatter([-26, -20, 0.4, 16], (x, z) => 0.55 * (1 + Math.max(0, Math.hypot(x + 6, z) - 6) * 0.2), 14).filter(([x, z]) => x < -1.2 - 0.4 * Math.sin(z * 0.5));
        const cg = facet(surface(cpts, contH), (c, n) => tone(n.y < 0.85 ? PAL.grass : N.fbm(c.x * 0.3, c.z * 0.3, 1, 2) > 0 ? PAL.meadow : PAL.forest, c.x * 3 + c.z * 7, 1));
        unfold(cg, { from: [-6, 0.2, 0], duration: 2.2, start: W('surround', 'continental') - 0.3 });
        const cm = mesh(cg, faceted({ unfold: true, fold: 0.35, snow: TU.snow })); twin.add(cm); TWU.cont = cm;
        // the identical towns
        const tgeo = [], r = K.rng(12);
        for (let i = 0; i < 11; i++) { const a = i * 2.4 + r.range(-0.3, 0.3), d = 0.25 + 0.55 * Math.sqrt(i / 11); tgeo.push(place(houseGeo(r.range(0.3, 0.42), 0.32, r.range(0.32, 0.5), PAL.front[i % PAL.front.length], PAL.roof[i % 4], 300 + i, { windows: false }), Math.cos(a) * d, 0, Math.sin(a) * d * 0.8, a)); }
        const townG = merge(tgeo), tm = faceted({ snow: TU.snow });
        TWU.towns = [[-6, 0], [6, 0]].map(([x, z]) => { const m = mesh(townG, tm); m.position.set(x, x < 0 ? Math.max(0.27, contH(-6, 0)) - 0.02 : 0.26, z); twin.add(m); return m; });
        // the latitude line: a row of paper ticks across both
        const lt = []; for (let x = -14; x <= 14; x += 0.5) { const g = new THREE.BoxGeometry(0.32, 0.03, 0.06); lt.push(place(facet(g, () => new THREE.Color(PAL.accent)), x, 0.0, 1.55)); }
        TWU.line = mesh(merge(lt), faceted({ glow: 0.3 }), { cast: false }); twin.add(TWU.line);
        TWU.lat = card([{ text: 'SAME LATITUDE', size: 110, color: PAL.accent }], { height: 0.5 }); TWU.lat.group.position.set(0, 0.35, 1.7); twin.add(TWU.lat.group); BILL.push(TWU.lat.group);
        TWU.th = [-1, 1].map((s) => { const th = thermometer({ height: 1.7, lo: -20, hi: 15, card: 0.5 }); th.group.position.set(s * 6 + (s < 0 ? 1.8 : 1.2), 0.25, -0.7); twin.add(th.group); BILL.push(th.readout.group); return th; });
        TWU.flags = { cont: flag('', 'CONTINENTAL', { height: 1.35 }), mar: flag('', 'MARITIME', { height: 1.35 }), son: flag('', 'SØNDERBORG', { height: 1.0, side: -1 }) };
        TWU.flags.cont.group.position.set(-10.0, 0.3, 0.6); TWU.flags.mar.group.position.set(7.2, 0.22, 0.5); TWU.flags.son.group.position.set(4.7, 0.18, 0.9);
        for (const k in TWU.flags) twin.add(TWU.flags[k].group);
      }

      // ---- CHART: Sønderborg's winter months, and the narrow band between snow, sleet and rain
      const chart = addSet('chart', [-700, 0, 600]);
      const CH = {};
      {
        islet(chart, { rx: 7.5, rz: 5.5, seed: 21 });
        const k = 0.42, y0 = 0.4, zeroY = y0 + 2 * k;          // bars start at −2 °C; the freezing plane sits at 0 °C
        CH.zeroY = zeroY; CH.k = k;
        CH.bars = NUM.months.map(([m, v], i) => {
          const g = new THREE.CylinderGeometry(0.42, 0.42, 1, 6, 4); jitter(g, 0.015, i); g.translate(0, 0.5, 0);
          const bm = mesh(facet(g, (c, n, j) => tone(i === 1 ? PAL.accent : PAL.heat, j, 0.9)), faceted()); const x = (i - 1) * 1.7; bm.position.set(x, y0, -0.4); chart.add(bm);
          const lab2 = card([{ text: m, size: 120 }], { height: 0.5 }); lab2.group.position.set(x, 0.5, 0.75); chart.add(lab2.group); BILL.push(lab2.group);
          const val = card([{ text: degTxt(v), size: 120, color: PAL.accent }], { height: 0.55 }); chart.add(val.group); BILL.push(val.group);
          return { m: bm, v, x, lab: lab2, val, h: (v + 2) * k };
        });
        const pl = new THREE.BoxGeometry(6.4, 0.05, 2.4, 6, 1, 3); jitter(pl, 0.01, 5);
        CH.plane = mesh(facet(pl, (c, n, i) => tone(PAL.coldPale, i, 0.8)), faceted({ opacity: 0.55, roughness: 0.3 }), { cast: false }); CH.plane.position.set(0, zeroY, -0.4); chart.add(CH.plane);
        CH.zero = card([{ text: '0 °C', size: 120, color: '#2d6fb0' }], { height: 0.5 }); CH.zero.group.position.set(3.55, zeroY + 0.05, -0.4); chart.add(CH.zero.group); BILL.push(CH.zero.group);
        CH.src = flag('', 'DMI', { height: 1.1, side: -1 }); CH.src.group.position.set(-3.7, 0.35, -1.4); chart.add(CH.src.group);
        // the strip: snow | sleet | rain, a few degrees apart
        const ZONES = [['SNOW', PAL.snow, '−2 °C'], ['SLEET', PAL.coldPale, '+1 °C'], ['RAIN', PAL.seaShallow, '+4 °C']];
        CH.zones = ZONES.map(([w, col, temp], i) => {
          const g = new THREE.BoxGeometry(2.0, 0.22, 0.8, 3, 1, 2); jitter(g, 0.012, i + 9);
          const zm = mesh(facet(g, (c, n, j) => tone(col, j, 0.6)), faceted()); const x = (i - 1) * 2.1; zm.position.set(x, 0.42, 2.6); chart.add(zm);
          const f = card([{ text: w, size: 120 }, { text: temp, size: 90, color: i === 0 ? '#2d6fb0' : PAL.accent }], { height: 0.95 }); f.group.position.set(x, 0.55, 3.05); chart.add(f.group); BILL.push(f.group);
          return { m: zm, f, x };
        });
        CH.flakes = new THREE.InstancedMesh(dropGeo(0.06, 0.06, PAL.snow), new THREE.MeshStandardMaterial({ color: '#ffffff', emissive: '#dfefff', emissiveIntensity: 0.35, flatShading: true }), 90); CH.flakes.frustumCulled = false; chart.add(CH.flakes);
        CH.drops = new THREE.InstancedMesh(dropGeo(0.025, 0.12), new THREE.MeshStandardMaterial({ color: '#dff6ff', emissive: '#bfeaff', emissiveIntensity: 0.55, flatShading: true, roughness: 0.3 }), 90); CH.drops.frustumCulled = false; chart.add(CH.drops);
      }

      // ---- PROFILE: flat Sønderborg beside the Scandinavian mountains, cut open like a cake
      const prof = addSet('profile', [-700, 0, 900]);
      const PR = { snow: { value: 1 } };
      {
        islet(prof, { rx: 1, rz: 1, seed: 30, sea: true });
        const slab = (x0, x1, top, seed, paintTop) => {       // a cut-away block of land: real top, straight cut sides
          const nx = Math.round((x1 - x0) / 0.32), nz = 8, D = 2.6, pts = [];
          for (let i = 0; i <= nx; i++) for (let j = 0; j <= nz; j++) { const x = x0 + (x1 - x0) * i / nx + (i % nx ? (K.hash(i, j, seed) - 0.5) * 0.18 : 0), z = -D / 2 + D * j / nz + (j % nz ? (K.hash(j, i, seed) - 0.5) * 0.14 : 0); pts.push([x, z]); }
          const parts = [facet(surface(pts, top), paintTop)];
          const sides = []; const yb = -0.5;
          const edge = (ax, az, bx, bz) => { const ya = top(ax, az), yb2 = top(bx, bz); sides.push([[ax, yb, az], [bx, yb, bz], [bx, yb2, bz]], [[ax, yb, az], [bx, yb2, bz], [ax, ya, az]]); };
          for (let i = 0; i < nx; i++) { const xa = x0 + (x1 - x0) * i / nx, xb = x0 + (x1 - x0) * (i + 1) / nx; edge(xa, D / 2, xb, D / 2); edge(xb, -D / 2, xa, -D / 2); }
          for (let j = 0; j < nz; j++) { const za = -D / 2 + D * j / nz, zb = -D / 2 + D * (j + 1) / nz; edge(x1, zb, x1, za); edge(x0, za, x0, zb); }
          const sg = new THREE.BufferGeometry(); sg.setAttribute('position', new THREE.Float32BufferAttribute(sides.flat(2), 3));
          parts.push(facet(sg, (c) => tone(c.y > top(c.x, c.z) - 0.35 ? PAL.soil : c.y > 0.6 ? PAL.rock : PAL.rockDark, c.x * 7 + c.y * 13 + seed, 1)));
          return merge(parts);
        };
        const mtn = (x, z) => 0.3 + 4.6 * Math.exp(-((x + 3.6) ** 2) / 2.2) * (0.85 + 0.15 * Math.cos(z * 1.3)) + 3.2 * Math.exp(-((x + 6.4) ** 2) / 1.4) + 2.6 * Math.exp(-((x - 0.4) ** 2) / 3) + 0.25 * N.fbm(x * 0.8, z * 0.8, 3, 2);
        PR.mtnTop = mtn;
        const mg = slab(-8.5, 2.2, mtn, 1, (c, n) => tone(c.y > 2.4 + 0.25 * K.hash(c.x, c.z) ? PAL.snow : n.y < 0.7 ? PAL.rock : c.y > 1.5 ? PAL.forest : PAL.meadow, c.x * 9 + c.z * 5, 1));
        unfold(mg, { from: [-3.6, 0, 0], duration: 2.4, start: W('mountains', 'mountainous') - 0.2 });
        PR.mtn = mesh(mg, faceted({ unfold: true, fold: 0.4 })); prof.add(PR.mtn);
        const flat = (x, z) => 0.22 + 0.04 * N.fbm(x, z, 5, 2);
        PR.flat = mesh(slab(3.2, 7.6, flat, 2, (c, n) => tone(K.hash(c.x, c.z) < 0.5 ? PAL.meadow : PAL.grass, c.x * 9 + c.z * 5, 1)), faceted({ snow: PR.snow })); prof.add(PR.flat);
        const ft = [], r = K.rng(40); for (let i = 0; i < 9; i++) ft.push(place(houseGeo(r.range(0.28, 0.4), 0.3, r.range(0.3, 0.42), PAL.front[i % PAL.front.length], PAL.roof[i % 4], 600 + i, { windows: false }), 4.7 + (i % 3) * 0.45 + r.range(-0.1, 0.1), 0.24, -0.5 + Math.floor(i / 3) * 0.42));
        ft.push(place(houseGeo(0.7, 0.5, 0.38, PAL.castle, PAL.castleRoof, 700), 6.6, 0.24, 0.5));
        prof.add(mesh(merge(ft), faceted({ snow: PR.snow })));
        // altitude ruler: 0, 1000 and 2000 m, with the temperature a standard 6.5 °C per km lapse rate gives
        PR.k = 2.05;                                           // world units per 1000 m
        const rg = new THREE.CylinderGeometry(0.035, 0.035, 4.6, 5); rg.translate(0, 2.3 + 0.3, 0);
        PR.ruler = mesh(facet(rg, () => new THREE.Color(PAL.ink)), faceted()); PR.ruler.position.set(-9.0, 0, 1.0); prof.add(PR.ruler);
        PR.ticks = [['0 m', '+2 °C'], ['1000 m', '−4.5 °C'], ['2000 m', '−11 °C']].map(([m, tC], i) => { const c = card([{ text: m, size: 90 }, { text: tC, size: 110, color: i ? '#2d6fb0' : PAL.accent }], { height: 0.85 }); c.group.position.set(-9.95, 0.3 + i * PR.k - 0.42, 1.0); prof.add(c.group); BILL.push(c.group); return c; });
        PR.flags = { scand: flag('', 'NORWAY · SWEDEN', { height: 1.2, side: -1 }), son: flag('', 'SØNDERBORG', { height: 1.1 }) };
        PR.flags.scand.group.position.set(1.6, mtn(1.6, 1.0), 1.0); PR.flags.son.group.position.set(3.9, 0.24, 0.9);
        for (const k in PR.flags) prof.add(PR.flags[k].group);
      }
