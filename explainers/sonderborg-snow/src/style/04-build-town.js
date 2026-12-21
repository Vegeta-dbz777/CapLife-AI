
      // ============================================================ TOWN: Sønderborg on Alssund, at the mouth to Sønderborg Bay
      // x runs east, z runs south. One unit is roughly 100 m, the houses are drawn about five times too big, as on a model.
      // Alssund runs north-south through the town; Als (the island, with the old town and the castle) is to the east,
      // the Jutland side (Sundeved, Dybbøl) to the west; the bay opens south and east to the western Baltic Sea.
      const town = addSet('town', [0, 0, 0]);
      const TU = { snow: { value: 0 }, wave: { value: 1 }, heat: { value: 0 }, chill: { value: 0 }, flash: { value: new THREE.Vector4(0, 0, 0, 0) } };
      const xc = (z) => 0.06 * z + 0.15 * Math.sin(z * 0.21);
      const hw = (z) => (z > 1.5 ? 1.25 + (z - 1.5) * 0.45 : z < -10 ? 1.25 + (-10 - z) * 0.04 : 1.25);
      const zs = (x) => 3.6 + 0.1 * (x - 1.3) + 0.35 * Math.sin(x * 0.45);
      const xw = (z) => -1.45 - 0.32 * (z - 3.0);
      const landD = (x, z) => {
        const xcz = xc(z), w = hw(z);
        const als = Math.min(x - (xcz + w), zs(x) - z);
        let west = Math.min(xcz - w - x, xw(z) - x); west = Math.min(west, 13 - z + Math.max(0, -x - 12));
        const ca = Math.cos(0.25), sa = Math.sin(0.25), dx = x + 6, dz = z - 15.5, rx = dx * ca - dz * sa, rz = dx * sa + dz * ca;
        const broager = (1 - Math.hypot(rx / 8.5, rz / 3.4)) * 3;
        return Math.max(als, west, broager) + 0.22 * N.fbm(x * 0.32, z * 0.32, 0, 3);
      };
      const inTownE = (x, z) => x > xc(z) + hw(z) + 0.25 && x < 8.8 - 0.15 * z && z > -9.5 && z < zs(x) - 0.35;
      const inTownW = (x, z) => x < xc(z) - hw(z) - 0.25 && x > -6.2 && z > -8.5 && z < 4.2 && x < xw(z) - 0.3;
      const tHeight = (x, z) => {
        const d = landD(x, z);
        if (d <= 0) return Math.max(-1.6, d * 0.7 - 0.05);
        let h = 0.1 + 0.3 * (1 - Math.exp(-d * 0.55)) + 0.07 * N.fbm(x * 0.4, z * 0.4, 1, 3);
        h += 1.0 * Math.exp(-((x + 7.2) ** 2 + (z + 2.6) ** 2) / 9) + 0.45 * Math.exp(-((x - 10) ** 2 + (z + 8) ** 2) / 30) + 0.3 * Math.exp(-((x + 14) ** 2 + (z + 1) ** 2) / 40);
        const tw = inTownE(x, z) || inTownW(x, z) ? 1 : 0;
        return K.lerp(h, 0.12 + 0.05 * Math.min(d, 3), tw * 0.85);
      };
      const hero = (x, z) => Math.max(Math.abs(x - 1) - 13, -12 - z, z - 9, 0);
      {
        const pts = scatter([-64, -64, 64, 44], (x, z) => 0.5 * (1 + hero(x, z) * 0.22), 5);
        for (let z = -11; z <= 3.2; z += 0.38) for (const s of [-1, 1]) {   // quay walls along the sound
          const xe = xc(z) + s * hw(z); pts.push([xe + s * 0.04, z, 0.13], [xe - s * 0.1, z, -0.38]);
        }
        const paintLand = (c, n) => {
          const key = c.x * 12.9898 + c.z * 78.233 + c.y * 37.7, j = K.hash(key, 5) - 0.5;
          let name;
          if (c.y < -0.04) name = c.y < -0.5 ? 'bed' : 'sand';
          else if (inTownE(c.x, c.z) || inTownW(c.x, c.z)) name = K.hash(key, 2) < 0.7 ? 'bed' : 'sand';
          else if (c.y < 0.17 + j * 0.06 && landD(c.x, c.z) < 0.6) name = 'sand';
          else if (n.y < 0.8 + j * 0.06) name = K.hash(key, 9) < 0.5 ? 'meadow' : 'forest';
          else name = N.fbm(c.x * 0.25, c.z * 0.25, 3, 2) > 0.05 ? 'meadow' : 'grass';
          return tone(PAL[name], key, 1);
        };
        const lg = facet(surface(pts, tHeight), paintLand);
        perFacet(lg, 'aInland', (c) => K.clamp((landD(c.x, c.z) - 1.2) / 6));
        const landMatT = faceted({ snow: TU.snow, uniforms: { uChill: TU.chill }, head: 'attribute float aInland; uniform float uChill;\n',
          tint: 'vColor.rgb = mix(vColor.rgb, vec3(0.8, 0.88, 0.98), uChill * aInland * 0.75);\n' });
        town.add(mesh(lg, landMatT));
        // the sea: heaving facets coloured by depth; when it is giving off stored heat its facets warm to amber
        const sp = scatter([-130, -130, 130, 90], (x, z) => 0.55 * (1 + hero(x, z) * 0.3), 6);
        const sg = facet(surface(sp, () => 0), (c) => { const dp = -tHeight(c.x, c.z), key = c.x * 3.1 + c.z * 7.7; return tone(dp < 0.06 ? PAL.foam : dp < 0.4 ? PAL.seaShallow : dp < 1.0 ? PAL.sea : PAL.seaDeep, key, 1.1); });
        const seaT = faceted({ roughness: 0.3, wave: 0.075, waveAmp: TU.wave, uniforms: { uHeat: TU.heat, uFlash: TU.flash }, head: 'uniform float uHeat; uniform vec4 uFlash;\n',
          tint: `float hd = length(aCen.xz - vec2(1.5, 1.0)), hk = uHeat * smoothstep(26.0, 6.0, hd) * (0.65 + 0.35 * sin(uTime * 1.6 + fract(sin(dot(aCen.xz, vec2(12.9898, 78.233))) * 43758.5453) * 6.2832));
            vColor.rgb = mix(vColor.rgb, vec3(1.0, 0.7, 0.42), hk * 0.32) * (1.0 + hk * 0.28);
            float fr = (uTime - uFlash.w) * 9.0, fd = length(aCen.xz - uFlash.xy);
            vColor.rgb = mix(vColor.rgb, vec3(0.8, 0.97, 0.95), uFlash.z * 0.7 * smoothstep(1.2, 0.0, abs(fd - fr)) * step(0.0, fr) * smoothstep(30.0, 8.0, fr));\n` });
        town.add(mesh(sg, seaT, { cast: false }));
      }
      // ---- buildings
      const houses = [], hr = K.rng(77);
      const addHouse = (x, z, rot, w, d, h, front, roof, o) => { const y = tHeight(x, z) - 0.02; houses.push(place(houseGeo(w, d, h, front, roof, houses.length + 1, o), x, y, z, rot)); };
      // Havnegade: the coloured row on the Als quay, eaves to the water
      for (let z = -5.6; z < 0.55;) {
        const w = hr.range(0.42, 0.56), x = xc(z + w / 2) + hw(z) + 0.52, i = houses.length;
        addHouse(x, z + w / 2, Math.PI / 2, w, 0.72, hr.range(0.52, 0.78), PAL.front[(i * 3 + hr.int(0, 1)) % PAL.front.length], PAL.roof[hr.int(0, 3)]);
        z += w + 0.035;
      }
      for (let z = -5.4; z < 0.4;) { const w = hr.range(0.5, 0.75), x = xc(z) + hw(z) + 1.45; addHouse(x, z + w / 2, Math.PI / 2, w, 0.7, hr.range(0.6, 0.9), hr.pick([PAL.front[2], PAL.front[0], PAL.castle, PAL.front[5]]), PAL.roof[hr.int(0, 3)]); z += w + 0.12; }
      // the rest of the town, block by block, on both banks
      for (let x = -6; x < 9; x += 0.95) for (let z = -9.2; z < 4.5; z += 0.95) {
        const px = x + hr.range(-0.2, 0.2), pz = z + hr.range(-0.2, 0.2);
        const onE = inTownE(px, pz) && px > xc(pz) + hw(pz) + 2.1, onW = inTownW(px, pz);
        if (!onE && !onW) continue;
        if (px > 1.8 && px < 5.4 && pz > 0.3 && pz < 3.6) continue;              // the castle and its lawn
        if (hr.chance(0.16)) continue;
        const big = hr.chance(0.2), w = big ? hr.range(0.7, 1.0) : hr.range(0.45, 0.65);
        addHouse(px, pz, hr.chance(0.5) ? 0 : Math.PI / 2, w, hr.range(0.5, 0.7), big ? hr.range(0.8, 1.15) : hr.range(0.5, 0.75), hr.pick([PAL.castle, PAL.front[2], PAL.front[0], PAL.front[3], PAL.front[4], PAL.front[1], PAL.front[6]]), PAL.roof[hr.int(0, 3)]);
      }
      // the west bank waterfront faces the old town
      for (let z = -6.5; z < 2.6;) { const w = hr.range(0.6, 0.9), x = xc(z) - hw(z) - 0.6; addHouse(x, z + w / 2, -Math.PI / 2, w, 0.7, hr.range(0.6, 1.0), hr.pick([PAL.castle, PAL.front[2], PAL.front[4], PAL.front[3]]), PAL.roof[hr.int(0, 3)]); z += w + 0.25; }
      // Sønderborg Castle: four pale wings round a courtyard, red-tiled, on the shore where the sound meets the bay
      const CASTLE = [3.25, 2.05];
      {
        const [cx0, cz0] = CASTLE, y = tHeight(cx0, cz0) - 0.02, W2 = 1.0, D2 = 0.95, t2 = 0.44, h2 = 0.66;
        houses.push(place(houseGeo(W2 * 2, t2, h2, PAL.castle, PAL.castleRoof, 901, { roofH: 0.42 }), cx0, y, cz0 - D2 + t2 / 2));
        houses.push(place(houseGeo(W2 * 2, t2, h2, PAL.castle, PAL.castleRoof, 902, { roofH: 0.42 }), cx0, y, cz0 + D2 - t2 / 2));
        houses.push(place(houseGeo(D2 * 2 - t2 * 2 + 0.02, t2, h2, PAL.castle, PAL.castleRoof, 903, { roofH: 0.42 }), cx0 - W2 + t2 / 2, y, cz0, Math.PI / 2));
        houses.push(place(houseGeo(D2 * 2 - t2 * 2 + 0.02, t2, h2, PAL.castle, PAL.castleRoof, 904, { roofH: 0.42 }), cx0 + W2 - t2 / 2, y, cz0, Math.PI / 2));
        for (const [dx, dz] of [[-0.7, -0.95], [0.5, -0.95], [-0.7, 0.95], [0.6, 0.95]]) houses.push(place(facet(new THREE.BoxGeometry(0.09, 0.3, 0.09), (c, n, i) => tone(PAL.castleRoof, i)), cx0 + dx, y + h2 + 0.3, cz0 + dz));
        const court = new THREE.BoxGeometry(W2 * 2 - t2 * 2, 0.04, D2 * 2 - t2 * 2); houses.push(place(facet(court, (c, n, i) => tone(PAL.bed, i)), cx0, y + 0.02, cz0));
      }
      // King Christian X's Bridge across the sound
      const BRIDGE_Z = -1.9;
      {
        const xa = xc(BRIDGE_Z) - hw(BRIDGE_Z) - 0.35, xb = xc(BRIDGE_Z) + hw(BRIDGE_Z) + 0.35, L = xb - xa, mid = (xa + xb) / 2;
        houses.push(place(facet(new THREE.BoxGeometry(L, 0.1, 0.4), (c, n, i) => tone(n.y > 0.5 ? '#b8aca0' : PAL.rockDark, i)), mid, 0.4, BRIDGE_Z));
        for (const fx of [-0.36, -0.12, 0.12, 0.36]) houses.push(place(facet(new THREE.BoxGeometry(0.14, 0.9, 0.36), (c, n, i) => tone(PAL.rock, i)), mid + fx * L, -0.05, BRIDGE_Z));
        for (const s of [-1, 1]) houses.push(place(facet(new THREE.BoxGeometry(L, 0.07, 0.025), (c, n, i) => tone(PAL.paper, i)), mid, 0.49, BRIDGE_Z + s * 0.19));
        for (const s of [-1, 1]) houses.push(place(houseGeo(0.22, 0.22, 0.22, PAL.front[4], PAL.roof[2], 950 + s), mid + s * 0.14, 0.45, BRIDGE_Z + s * 0.32, 0, 1));
      }
      // quay edging: a pale stone kerb along the town banks
      for (let z = -9; z < 2.8; z += 0.5) for (const s of [-1, 1]) houses.push(place(facet(new THREE.BoxGeometry(0.16, 0.08, 0.5), (c, n, i) => tone('#d8ccb6', z * 10 + i + s)), xc(z + 0.25) + s * (hw(z) + 0.05), 0.15, z + 0.25, -Math.atan(0.06)));
      const townMat = faceted({ snow: TU.snow });
      town.add(mesh(merge(houses), townMat));
      // Dybbøl Mill on its hill to the west, sails turning
      const MILL = [-7.2, -2.6];
      const millSails = new THREE.Group();
      {
        const y = tHeight(...MILL);
        const tw = new THREE.CylinderGeometry(0.2, 0.32, 0.95, 8); tw.translate(0, 0.47, 0);
        const cap = new THREE.ConeGeometry(0.25, 0.3, 8); cap.translate(0, 1.1, 0);
        const mg = merge([facet(tw, (c, n, i) => tone(PAL.paper, i, 0.5)), facet(cap, (c, n, i) => tone(PAL.roof[2], i))]);
        const mm = mesh(mg, townMat); mm.position.set(MILL[0], y, MILL[1]); town.add(mm);
        for (let k = 0; k < 4; k++) { const s = new THREE.BoxGeometry(0.07, 0.62, 0.015); s.translate(0, 0.34, 0); s.rotateZ(k * Math.PI / 2); millSails.add(mesh(facet(s, (c, n, i) => tone(PAL.paper, k * 3 + i, 0.5)), faceted())); }
        millSails.position.set(MILL[0] + 0.05, y + 1.0, MILL[1] + 0.3); town.add(millSails);
      }
      // trees and rocks, placed by rules: none in the town, none on the quays
      const plants = { pine: [], tree: [], ochre: [] };
      {
        const r = K.rng(31);
        for (let i = 0; i < 4200; i++) {
          const x = r.range(-22, 22), z = r.range(-16, 10), y = tHeight(x, z), d = landD(x, z);
          if (y < 0.2 || d < 0.45 || inTownE(x, z) || inTownW(x, z) || Math.hypot(x - MILL[0], z - MILL[1]) < 0.9) continue;
          const grove = N.fbm(x * 0.35, z * 0.35, 9, 2);
          if (grove > 0.06 && r.chance(0.55)) plants[r.chance(0.45) ? 'pine' : r.chance(0.2) ? 'ochre' : 'tree'].push({ x, z, y: y - 0.03, s: r.range(0.55, 0.95), rot: r.range(0, 6.28), ph: r.range(0, 6.28) });
        }
        for (let i = 0; i < 60; i++) { const x = r.range(1.5, 8), z = r.range(-9, 3.4); if (inTownE(x, z) && !(x > 1.8 && x < 5.4 && z > 0.3 && z < 3.6) && r.chance(0.5)) plants.tree.push({ x, z, y: tHeight(x, z) - 0.03, s: r.range(0.45, 0.6), rot: r.range(0, 6.28), ph: r.range(0, 6.28) }); }
        for (const [x, z] of [[4.9, 1.3], [5.1, 2.6], [4.7, 3.2], [2.3, 0.6], [4.3, 0.55]]) plants.tree.push({ x, z, y: tHeight(x, z) - 0.03, s: 0.62, rot: x * 3, ph: z });
      }
      const treeKinds = { pine: pineGeo(1), tree: treeGeo(3, PAL.leaf), ochre: treeGeo(4, PAL.ochre) }, treeInst = {};
      const treeMat = faceted({ snow: TU.snow });
      for (const k in treeKinds) { const m = treeInst[k] = new THREE.InstancedMesh(treeKinds[k], treeMat, Math.max(1, plants[k].length)); m.count = plants[k].length; m.castShadow = true; m.receiveShadow = true; m.frustumCulled = false; town.add(m); plants[k].forEach((q, i) => m.setColorAt(i, new THREE.Color().setScalar(0.9 + 0.2 * K.hash(q.x, q.z)))); }
      // boats: moored along the quay, and a couple sailing in the bay
      const boatMat = faceted({ roughness: 0.8, double: true, snow: TU.snow });
      const BOATS = [[xc(-3.2) + hw(-3.2) - 0.32, -3.2, 1.57, PAL.accent, 0], [xc(-0.4) + hw(-0.4) - 0.32, -0.4, 1.57, PAL.front[4], 0], [xc(-6) - hw(-6) + 0.32, -6, -1.57, PAL.front[0], 0], [6, 7.2, 0.4, PAL.accent, 0.18], [11, 9.6, 0.2, PAL.paper, 0.12], [-1.5, 8.5, -0.3, PAL.front[0], 0.15]]
        .map(([x, z, ry, sail, v]) => { const m = mesh(boatGeo(sail), boatMat); m.scale.setScalar(0.9); town.add(m); return { m, x, z, ry, v }; });
      // the town's labels
      const TF = {
        sonderborg: flag('', 'SØNDERBORG', { height: 1.7 }), castle: flag('', 'SØNDERBORG CASTLE', { height: 1.35, side: -1 }),
        als: flag('', 'ALS', { height: 1.4 }), alssund: flag('', 'ALSSUND', { height: 1.35 }), baltic: flag('', 'BALTIC SEA', { height: 1.45, side: -1 }),
      };
      const TF_AT = { sonderborg: [6.4, -4.4, 0.15], castle: [3.6, 1.0, 0.25], als: [12.5, -5.5, 0], alssund: [xc(-7.6), -7.6, 0], baltic: [14.5, 8.5, -0.1] };
      const buoyGeo = facet(new THREE.IcosahedronGeometry(0.16, 0), (c, n, i) => tone(PAL.accent, i, 0.6));
      for (const k in TF) {
        const [x, z, yaw] = TF_AT[k], y = Math.max(0, tHeight(x, z)) - 0.02; TF[k].group.position.set(x, y, z); TF[k].group.rotation.y = yaw; town.add(TF[k].group);
        if (y < 0.05) { const b = mesh(buoyGeo, faceted({ roughness: 0.5 })); b.scale.set(1, 0.6, 1); TF[k].group.add(b); }
      }
      // thermometers: one on the castle lawn (the coast), one far inland to the west
      const thCoast = thermometer({ height: 1.7, card: 0.48 }), thInland = thermometer({ height: 1.7, card: 0.48 });
      thCoast.group.position.set(5.6, tHeight(5.6, 1.6), 1.6); thInland.group.position.set(-16.5, tHeight(-16.5, -3.5), -3.5);
      town.add(thCoast.group, thInland.group); BILL.push(thCoast.readout.group, thInland.readout.group);

      // ---- weather: a cloud deck that rolls in from the west, rain or snow, gusts, heat leaving or entering the sea
      const deckMat = faceted({ glow: 0.2 }), STORM = new THREE.Color(0.55, 0.57, 0.64), WHITE = new THREE.Color(1, 1, 1);
      const DECK = [[-6, 5.6, -6, 2.4, 0], [1, 6.2, -8, 2.8, 1], [7, 5.4, -4, 2.2, 2], [-2, 5.2, 0, 2.0, 0], [5, 6.0, 2, 2.4, 1], [-9, 6.4, 3, 2.6, 2], [10, 6.6, -10, 3.0, 0], [-12, 6.0, -10, 2.8, 1], [2, 6.8, 6, 2.6, 2]]
        .map(([x, y, z, s, k], i) => { const m = mesh(cloudGeo(PUFFS[k], 40 + i), deckMat); m.scale.setScalar(s); town.add(m); return { m, x, y, z, ph: i * 1.7 }; });
      // shower clouds over the bay: they unfold upwards when cold air crosses the warmer sea
      const SHOWER = [[5.5, 3.4, 6.5], [9.5, 3.6, 5.0], [2.5, 3.8, 7.6], [12.5, 3.5, 3.5]].map(([x, y, z], i) => {
        const puffs = [[0, 0.3, 0, 1.0], [-0.8, 0.2, 0.2, 0.75], [0.85, 0.25, -0.1, 0.8], [0.1, 1.15, 0, 0.85], [-0.3, 1.9, 0.1, 0.65], [0.35, 1.75, -0.1, 0.6], [0, 2.5, 0, 0.5]];
        const g = unfold(cloudGeo(puffs, 70 + i), { from: [0, 0, 0], start: W('seaEffect', 'snow') - 1.2 + i * 0.35, duration: 2.6 });
        const m = mesh(g, faceted({ unfold: true, fold: 0.5, glow: 0.2 })); m.position.set(x, y, z); m.scale.setScalar(1.25); town.add(m); return m;
      });
      // window frame for "look outside your window": it rides in front of the lens
      const winFrame = new THREE.Group();
      {
        const fm = faceted({ roughness: 0.85 }), bars = [[0, 1.05, 3.4, 0.2], [0, -1.05, 3.4, 0.2], [-1.62, 0, 0.2, 2.3], [1.62, 0, 0.2, 2.3], [0, 0, 0.08, 2.1], [0, 0.3, 3.3, 0.08]];
        for (const [x, y, w, h] of bars) { const g = new THREE.BoxGeometry(w, h, 0.12); const m = mesh(facet(g, (c, n, i) => tone(PAL.paper, x * 3 + y * 5 + i, 0.5)), fm, { cast: false }); m.position.set(x, y, 0); winFrame.add(m); }
        // the room's wall around the window, so the window fills the screen
        for (const [x, y, w, h] of [[0, 2.65, 9, 3.0], [0, -2.65, 9, 3.0], [-3.2, 0, 3.0, 2.4], [3.2, 0, 3.0, 2.4]]) { const g = new THREE.BoxGeometry(w, h, 0.1); g.translate(0, 0, -0.04); const m = mesh(facet(g, (c, n, i) => tone('#e8d2b6', i + x, 0.25)), fm, { cast: false }); m.position.set(x, y, 0); winFrame.add(m); }
        const sill = new THREE.BoxGeometry(3.6, 0.1, 0.5); const sm = mesh(facet(sill, (c, n, i) => tone(PAL.front[0], i, 0.5)), fm, { cast: false }); sm.position.set(0, -1.12, 0.2); winFrame.add(sm);
        scene.add(winFrame);
      }
