
  // ---------------------------------------------------------------- the palette
  // A short list of family tones. Nothing in the scene uses a colour that is not in here. Warm sand, coral and cream
  // against teal water and sage greens; snow and ice lean cool, the town adds a few Danish facade colours.
  const PAL = {
    seaDeep: '#1f6a80', sea: '#2e8f9c', seaShallow: '#63bfb4', foam: '#e6f5ea', river: '#59b9cc',
    sand: '#ecd3a0', bed: '#c9b99a', grass: '#a5bf66', meadow: '#86ad5c', forest: '#5d9160', pine: '#3f7d62', leaf: '#74a857', ochre: '#e0a646',
    rock: '#a3929b', rockDark: '#857a8c', snow: '#fffbf4', snowShade: '#dfe6f2', ice: '#cfe9f1', iceDeep: '#a9d3e3', trunk: '#7d5e4e', soil: '#9b7653',
    cloud: '#fff8ef', cloudSide: '#f4e7de', cloudBase: '#c8c4dc',
    paper: '#fff6e4', ink: '#22303c', accent: '#e9684a', cold: '#6fa8dc', coldPale: '#a9cdf0', heat: '#f39a4a', glow: '#ffc47a',
    skyTop: '#66a9cf', skyPale: '#f7ead9', haze: '#f8dcc0', sun: '#ffcf99',
    // Sønderborg's waterfront: yellow, red, cream, green, blue and pink fronts, red-tile and slate roofs
    front: ['#e9b949', '#e9684a', '#f3e1c0', '#9fc1a0', '#8db4cc', '#eaa39a', '#d98b4e', '#f5d27a'],
    roof: ['#9a4b3c', '#a8553f', '#5b5266', '#7d4637'], castle: '#f1e3c4', castleRoof: '#8e4a3b', window: '#3c4a5c',
  };
  const _hsl = {};
  function tone(hex, key, amount = 1) {
    const c = new THREE.Color(hex); c.getHSL(_hsl);
    return c.setHSL(_hsl.h + (K.hash(key, 1.3) - 0.5) * 0.03 * amount, K.clamp(_hsl.s * (1 + (K.hash(key, 7.7) - 0.5) * 0.22 * amount)), K.clamp(_hsl.l * (1 + (K.hash(key, 13.1) - 0.5) * 0.15 * amount)));
  }
  const D2R = Math.PI / 180;

  // ---------------------------------------------------------------- facet tools (from the style, unchanged in spirit)
  const _a = new THREE.Vector3(), _b = new THREE.Vector3(), _c = new THREE.Vector3(), _n = new THREE.Vector3(), _m = new THREE.Vector3();
  const vkey = (p, i) => Math.round(p.getX(i) * 500) + ',' + Math.round(p.getY(i) * 500) + ',' + Math.round(p.getZ(i) * 500);
  function jitter(geo, amount, seed = 1) {
    const p = geo.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const k = Math.round(p.getX(i) * 500) * 0.731 + Math.round(p.getY(i) * 500) * 1.913 + Math.round(p.getZ(i) * 500) * 3.377 + seed * 17.17;
      p.setXYZ(i, p.getX(i) + (K.hash(k, 1) - 0.5) * 2 * amount, p.getY(i) + (K.hash(k, 2) - 0.5) * 2 * amount, p.getZ(i) + (K.hash(k, 3) - 0.5) * 2 * amount);
    }
    return geo;
  }
  function facet(src, paint) {
    const g = src.index ? src.toNonIndexed() : src, p = g.attributes.position, pos = [], col = [], nor = [], cen = [];
    for (let i = 0; i < p.count; i += 3) {
      _a.fromBufferAttribute(p, i); _b.fromBufferAttribute(p, i + 1); _c.fromBufferAttribute(p, i + 2);
      _n.subVectors(_b, _a).cross(_m.subVectors(_c, _a));
      if (_n.length() < 1e-9) continue;
      _n.normalize(); _m.copy(_a).add(_b).add(_c).divideScalar(3);
      const k = paint(_m, _n, i / 3);
      for (const v of [_a, _b, _c]) { pos.push(v.x, v.y, v.z); col.push(k.r, k.g, k.b); nor.push(_n.x, _n.y, _n.z); cen.push(_m.x, _m.y, _m.z); }
    }
    const out = new THREE.BufferGeometry();
    for (const [name, arr] of [['position', pos], ['color', col], ['normal', nor], ['aCen', cen]]) out.setAttribute(name, new THREE.Float32BufferAttribute(arr, 3));
    return out;
  }
  // a per-facet number (or vec) computed from the facet centre: perFacet(geo, 'aInland', (c) => ...)
  function perFacet(geo, name, fn, size = 1) {
    const cen = geo.attributes.aCen, n = cen.count, arr = new Float32Array(n * size), v = new THREE.Vector3();
    for (let i = 0; i < n; i += 3) { v.fromBufferAttribute(cen, i); const r = fn(v); for (let k = 0; k < 3; k++) for (let j = 0; j < size; j++) arr[(i + k) * size + j] = size === 1 ? r : r[j]; }
    geo.setAttribute(name, new THREE.BufferAttribute(arr, size));
    return geo;
  }
  function merge(list) {
    const out = new THREE.BufferGeometry();
    for (const name of Object.keys(list[0].attributes)) {
      const size = list[0].attributes[name].itemSize, arr = new Float32Array(list.reduce((s, g) => s + g.attributes[name].array.length, 0));
      let o = 0; for (const g of list) { arr.set(g.attributes[name].array, o); o += g.attributes[name].array.length; }
      out.setAttribute(name, new THREE.BufferAttribute(arr, size));
    }
    return out;
  }
  const moved = (geo, x, y, z, ry = 0, s = 1) => { const g = geo.clone(); if (s !== 1) g.scale(s, s, s); if (ry) g.rotateY(ry); g.translate(x, y, z); return g; };
  // cleanup after translate/rotate: aCen must follow the triangles
  function recentre(geo) { const p = geo.attributes.position, c = geo.attributes.aCen; for (let i = 0; i < p.count; i += 3) for (let k = 0; k < 3; k++) { const x = (p.getX(i) + p.getX(i + 1) + p.getX(i + 2)) / 3, y = (p.getY(i) + p.getY(i + 1) + p.getY(i + 2)) / 3, z = (p.getZ(i) + p.getZ(i + 1) + p.getZ(i + 2)) / 3; c.setXYZ(i + k, x, y, z); } return geo; }
  const place = (geo, x, y, z, ry = 0, s = 1) => recentre(moved(geo, x, y, z, ry, s));
  function unfold(geo, { from = [0, 0, 0], speed = 3, duration = 0, start = 0 } = {}) {
    const p = geo.attributes.position, cen = geo.attributes.aCen, n = p.count / 3, edges = new Map(), nb = Array.from({ length: n }, () => []);
    for (let f = 0; f < n; f++) for (let e = 0; e < 3; e++) {
      const k0 = vkey(p, f * 3 + e), k1 = vkey(p, f * 3 + (e + 1) % 3), k = k0 < k1 ? k0 + '|' + k1 : k1 + '|' + k0, o = edges.get(k);
      if (o) { nb[f].push([o.f, e, o.e]); nb[o.f].push([f, o.e, e]); } else edges.set(k, { f, e });
    }
    const born = new Float32Array(n).fill(Infinity), hinge = new Int8Array(n), seen = new Uint8Array(n);
    const dist = (f, x, y, z) => Math.hypot(cen.getX(f * 3) - x, cen.getY(f * 3) - y, cen.getZ(f * 3) - z);
    // a heap would be faster; meshes here are small enough for a simple scan with a bucket of candidates
    const open = new Set();
    for (let k = 0; k < n; k++) {
      let f = -1, best = Infinity;
      for (const i of open) if (born[i] < best) { best = born[i]; f = i; }
      if (f < 0) {
        for (let i = 0; i < n; i++) if (!seen[i]) { const d = dist(i, from[0], from[1], from[2]); if (d < best) { best = d; f = i; } }
        born[f] = best / speed;
      }
      seen[f] = 1; open.delete(f);
      for (const [g, , eg] of nb[f]) { const t = born[f] + dist(g, cen.getX(f * 3), cen.getY(f * 3), cen.getZ(f * 3)) / speed; if (!seen[g] && t < born[g]) { born[g] = t; hinge[g] = eg; open.add(g); } }
    }
    let last = 0; for (let f = 0; f < n; f++) last = Math.max(last, born[f]);
    const pace = duration ? duration / Math.max(last, 1e-3) : 1;
    const A = new Float32Array(n * 9), Bv = new Float32Array(n * 9), bt = new Float32Array(n * 3);
    for (let f = 0; f < n; f++) {
      _a.fromBufferAttribute(p, f * 3 + (hinge[f] + 1) % 3); _b.fromBufferAttribute(p, f * 3 + hinge[f]);
      for (let v = 0; v < 3; v++) { _a.toArray(A, f * 9 + v * 3); _b.toArray(Bv, f * 9 + v * 3); bt[f * 3 + v] = start + born[f] * pace + K.hash(f, 3.1) * 0.04; }
    }
    geo.setAttribute('aHingeA', new THREE.BufferAttribute(A, 3)); geo.setAttribute('aHingeB', new THREE.BufferAttribute(Bv, 3)); geo.setAttribute('aBorn', new THREE.BufferAttribute(bt, 1));
    return geo;
  }

  // faceted(): the one material of the style. Options:
  //   unfold, wave, tint, glow (as in the style), plus
  //   snow: { value }   a shared 0..1 uniform: facets that face up whiten patch by patch (and melt the same way)
  //   body: '...'       extra GLSL in the vertex stage (after the wave/unfold), for radial waves on the globe etc.
  //   uniforms / head   extra uniforms and declarations for tint/body code
  const clock = { value: 0 };
  const WAVE = 'float seaWave(vec2 p, float t){ return sin(p.x * 1.25 + t * 1.35) * cos(p.y * 1.05 - t * 1.1) * 0.6 + sin(p.x * 2.7 - p.y * 2.2 + t * 2.3) * 0.4; }\n';
  const SNOW_GLSL = `
    #ifdef USE_INSTANCING
      vec3 sP = aCen + instanceMatrix[3].xyz + modelMatrix[3].xyz;
    #else
      vec3 sP = aCen + modelMatrix[3].xyz;
    #endif
    float sH = fract(sin(dot(sP.xz, vec2(12.9898, 78.233)) + sP.y * 4.1) * 43758.5453);
    float sCov = smoothstep(sH * 0.85, sH * 0.85 + 0.15, uSnow) * smoothstep(0.28, 0.62, normal.y);
    vColor.rgb = mix(vColor.rgb, mix(vec3(0.86, 0.9, 0.98), vec3(1.0, 0.99, 0.97), normal.y) * (0.95 + 0.07 * sH), sCov);\n`;
  function faceted(o = {}) {
    const m = new THREE.MeshStandardMaterial({ vertexColors: true, flatShading: true, roughness: o.roughness == null ? 0.9 : o.roughness, metalness: 0, side: o.unfold || o.double ? THREE.DoubleSide : THREE.FrontSide, transparent: !!o.opacity, opacity: o.opacity || 1, depthWrite: o.opacity ? false : true });
    const uniforms = Object.assign({ uTime: clock, uFold: { value: o.fold || 0.38 } }, o.snow ? { uSnow: o.snow } : {}, o.uniforms || {});
    const patch = (sh, colour) => {
      Object.assign(sh.uniforms, uniforms);
      let head = 'uniform float uTime, uFold; attribute vec3 aCen;\n' + (o.snow ? 'uniform float uSnow;\n' : '') + (o.head || ''), body = '';
      if (o.wave) { head += WAVE + 'uniform float uWaveAmp;\n'; body += `transformed.y += seaWave(transformed.xz, uTime) * ${o.wave.toFixed(4)} * uWaveAmp;\n`; }
      if (o.unfold) {
        head += 'attribute vec3 aHingeA, aHingeB; attribute float aBorn;\n';
        body += `float fu = clamp((uTime - aBorn) / uFold, 0.0, 1.0);
          float fopen = 1.0 - pow(1.0 - fu, 3.0) + 0.3 * sin(fu * 3.14159) * fu * fu;
          float fang = (1.0 - fopen) * 2.4;
          vec3 fax = normalize(aHingeB - aHingeA), frel = transformed - aHingeA;
          frel = frel * cos(fang) + cross(fax, frel) * sin(fang) + fax * dot(fax, frel) * (1.0 - cos(fang));
          transformed = mix(0.5 * (aHingeA + aHingeB), aHingeA + frel, smoothstep(0.0, 0.45, fu));\n`;
      }
      if (o.body) body += o.body + '\n';
      sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\n' + head).replace('#include <begin_vertex>', '#include <begin_vertex>\n' + body);
      if (colour && (o.tint || o.snow)) sh.vertexShader = sh.vertexShader.replace('#include <color_vertex>', '#include <color_vertex>\n' + (o.snow ? SNOW_GLSL : '') + (o.tint || ''));
    };
    if (o.wave) uniforms.uWaveAmp = o.waveAmp || { value: 1 };
    const id = JSON.stringify([o.wave, o.unfold, o.tint, o.head, o.glow, !!o.snow, o.body]);
    m.onBeforeCompile = (sh) => {
      patch(sh, true);
      if (o.glow) sh.fragmentShader = sh.fragmentShader.replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>\ntotalEmissiveRadiance += diffuseColor.rgb * ${o.glow.toFixed(3)};`);
    };
    m.customProgramCacheKey = () => 'facet' + id;
    if (o.unfold || o.wave || o.body) {
      m.depth = new THREE.MeshDepthMaterial({ side: m.side });
      m.depth.onBeforeCompile = (sh) => patch(sh, false); m.depth.customProgramCacheKey = () => 'facetDepth' + id;
    }
    return m;
  }
  const mesh = (geo, mat, o = {}) => { const m = new THREE.Mesh(geo, mat); m.castShadow = o.cast !== false; m.receiveShadow = o.receive !== false; if (mat.depth) m.customDepthMaterial = mat.depth; return m; };

  // ---------------------------------------------------------------- ground tools
  function scatter([x0, z0, x1, z1], spacing, seed, root = 11) {
    const r = K.rng(seed), out = [];
    const cell = (x, z, s) => { if (s > spacing(x + s / 2, z + s / 2)) { const h = s / 2; cell(x, z, h); cell(x + h, z, h); cell(x, z + h, h); cell(x + h, z + h, h); } else out.push([x + s * r.range(0.15, 0.85), z + s * r.range(0.15, 0.85)]); };
    for (let x = x0; x < x1; x += root) for (let z = z0; z < z1; z += root) cell(x, z, root);
    return out;
  }
  function triangulate(pts) {
    const n = pts.length, P = pts.concat([[-4e3, -4e3], [4e3, -4e3], [0, 4e3]]);
    const circ = (a, b, c) => {
      const [ax, ay] = P[a], [bx, by] = P[b], [cx, cy] = P[c], d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
      const x = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d, y = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d;
      return { a, b, c, x, y, r2: (ax - x) * (ax - x) + (ay - y) * (ay - y) };
    };
    let open = [circ(n, n + 1, n + 2)]; const done = [];
    for (const i of pts.map((_, k) => k).sort((u, v) => P[u][0] - P[v][0])) {
      const [px, py] = P[i], edge = new Map(), keep = [];
      for (const t of open) {
        const dx = px - t.x, dy = py - t.y;
        if (dx > 0 && dx * dx > t.r2) { done.push(t); continue; }
        if (dx * dx + dy * dy >= t.r2) { keep.push(t); continue; }
        for (const [u, v] of [[t.a, t.b], [t.b, t.c], [t.c, t.a]]) { const k = u < v ? u * 1e6 + v : v * 1e6 + u; if (edge.has(k)) edge.delete(k); else edge.set(k, [u, v]); }
      }
      open = keep; for (const [u, v] of edge.values()) open.push(circ(u, v, i));
    }
    return done.concat(open).filter((t) => t.a < n && t.b < n && t.c < n).map((t) => [t.a, t.b, t.c]);
  }
  function upward(tris) {
    const pos = [];
    for (const [a, b, c] of tris) { const up = (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]); pos.push(...a, ...(up < 0 ? c : b), ...(up < 0 ? b : c)); }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    return g;
  }
  const surface = (pts, height, keep) => upward(triangulate(pts).filter((tri) => !keep || keep(tri.map((i) => pts[i]))).map((tri) => tri.map((i) => [pts[i][0], pts[i][2] == null ? height(pts[i][0], pts[i][1]) : pts[i][2], pts[i][1]])));

  // ---------------------------------------------------------------- props: jittered primitives, cut flat where it helps
  function rockGeo(seed) {
    const g = jitter(new THREE.IcosahedronGeometry(0.5, 1), 0.11, seed); g.scale(1.15, 0.72, 0.9);
    const p = g.attributes.position; for (let i = 0; i < p.count; i++) if (p.getY(i) < -0.12) p.setY(i, -0.12);
    return facet(g, (c, n) => tone(n.y > 0.55 ? PAL.rock : PAL.rockDark, c.x * 31 + c.y * 17 + c.z * 7 + seed));
  }
  function pineGeo(seed, slim = 1) {
    const r = K.rng(seed), parts = [];
    const trunk = new THREE.CylinderGeometry(0.04, 0.06, 0.26, 5); trunk.translate(0, 0.13, 0);
    parts.push(facet(trunk, (c) => tone(PAL.trunk, c.x * 9 + c.z * 5 + c.y)));
    [[0.33, 0.46, 0.2], [0.25, 0.42, 0.5], [0.165, 0.4, 0.78]].forEach(([rad, h, y], i) => {
      const g = jitter(new THREE.ConeGeometry(rad * slim, h, 6, 1), 0.022, seed + i);
      g.rotateZ(r.range(-0.07, 0.07)); g.rotateY(r.range(0, 6.28)); g.translate(r.range(-0.015, 0.015), y + h / 2, r.range(-0.015, 0.015));
      parts.push(facet(g, (c, n) => tone(PAL.pine, c.x * 13 + c.y * 7 + c.z * 3 + seed, 1).multiplyScalar(n.y < -0.5 ? 0.6 : 1 + i * 0.1)));
    });
    return merge(parts);
  }
  function treeGeo(seed, colour) {
    const parts = [], trunk = new THREE.CylinderGeometry(0.035, 0.055, 0.42, 5); trunk.translate(0, 0.21, 0);
    parts.push(facet(trunk, (c) => tone(PAL.trunk, c.x * 9 + c.z * 5 + c.y)));
    [[0, 0.68, 0, 0.36], [0.2, 0.52, 0.08, 0.22]].forEach(([x, y, z, rad], i) => {
      const g = jitter(new THREE.IcosahedronGeometry(rad, 1), rad * 0.16, seed + i * 3); g.scale(1, 0.92, 1); g.translate(x, y, z);
      parts.push(facet(g, (c, n) => tone(colour, c.x * 13 + c.y * 7 + c.z * 3 + seed, 1.2).multiplyScalar(0.92 + 0.14 * n.y)));
    });
    return merge(parts);
  }
  function cloudGeo(puffs, seed) {
    return merge(puffs.map(([x, y, z, rad], i) => {
      const g = jitter(new THREE.IcosahedronGeometry(rad, 1), rad * 0.12, seed + i * 5); g.scale(1, 0.86, 0.92); g.translate(x, y, z);
      const p = g.attributes.position, base = -0.012 * i; for (let k = 0; k < p.count; k++) if (p.getY(k) < base) p.setY(k, base);
      return facet(g, (c, n) => tone(n.y < -0.5 ? PAL.cloudBase : n.y > 0.3 ? PAL.cloud : PAL.cloudSide, c.x * 11 + c.y * 5 + c.z * 3 + seed + i, 0.55));
    }));
  }
  const PUFFS = [
    [[0, 0.3, 0, 1.0], [-1.05, 0.12, 0.1, 0.72], [1.0, 0.18, -0.05, 0.8], [1.8, 0.02, 0.12, 0.5], [0.25, 0.02, 0.55, 0.62], [-0.45, 0.72, -0.1, 0.55]],
    [[0, 0.35, 0, 1.05], [-1.1, 0.15, 0.15, 0.75], [1.05, 0.2, -0.1, 0.82], [0.3, 0.05, 0.6, 0.66], [-0.4, 0.05, -0.6, 0.6], [0.45, 0.85, -0.05, 0.6], [1.85, 0.03, 0.1, 0.48]],
    [[0, 0.25, 0, 0.9], [-0.95, 0.1, 0.1, 0.65], [0.9, 0.12, 0, 0.7], [1.6, 0.02, 0.1, 0.42]],
  ];
  function dropGeo(w, h, col) { const g = new THREE.OctahedronGeometry(1, 0); g.scale(w, h, w); return facet(g, (c, n, i) => tone(col || '#ffffff', i, 0.3)); }
  // a six-armed snowflake, flat, cut from thin gems
  function flakeGeo(size = 1) {
    const parts = [];
    for (let k = 0; k < 6; k++) {
      const arm = new THREE.OctahedronGeometry(1, 0); arm.scale(0.5 * size, 0.07 * size, 0.035 * size); arm.translate(0.5 * size, 0, 0); arm.rotateZ(k * Math.PI / 3);
      parts.push(facet(arm, (c, n, i) => tone(PAL.snow, k * 7 + i, 0.4)));
      for (const s of [-1, 1]) { const br = new THREE.OctahedronGeometry(1, 0); br.scale(0.17 * size, 0.04 * size, 0.03 * size); br.translate(0.15 * size, 0, 0); br.rotateZ(s * 0.9); br.translate(0.58 * size, 0, 0); br.rotateZ(k * Math.PI / 3); parts.push(facet(br, (c, n, i) => tone(PAL.snowShade, k * 5 + i + s, 0.4))); }
    }
    const hub = new THREE.OctahedronGeometry(0.13 * size, 0); hub.scale(1, 1, 0.4); parts.push(facet(hub, (c, n, i) => tone(PAL.ice, i, 0.4)));
    return merge(parts);
  }
  function boatGeo(sail) {
    const P = { bow: [0.36, 0.13, 0], stern: [-0.36, 0.13, 0], l: [0, 0.11, 0.12], r: [0, 0.11, -0.12], keel: [0, -0.05, 0], mast: [0.02, 0.56, 0], s0: [-0.2, 0.14, 0], s1: [0.22, 0.14, 0] };
    const tris = [['bow', 'l', 'keel'], ['l', 'stern', 'keel'], ['stern', 'r', 'keel'], ['r', 'bow', 'keel'], ['bow', 'stern', 'l'], ['bow', 'r', 'stern'], ['s0', 's1', 'mast'], ['s1', 's0', 'mast']];
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(tris.flatMap((t) => t.flatMap((k) => P[k])), 3));
    return facet(g, (c, n, i) => tone(i >= 6 ? (sail || PAL.accent) : PAL.paper, i, 0.6));
  }
  // a house: box body + pitched roof (+ optional dormer of window marks). w along x (eaves), d along z, h wall height
  function houseGeo(w, d, h, front, roof, seed, o = {}) {
    const parts = [], rh = o.roofH || Math.min(w, d) * 0.62, over = 0.04;
    const body = new THREE.BoxGeometry(w, h, d); body.translate(0, h / 2, 0);
    parts.push(facet(body, (c, n, i) => tone(front, seed * 13 + i, 0.7).multiplyScalar(n.y > 0.5 ? 0.8 : 1)));
    // gable roof, ridge along x
    const x0 = -w / 2 - over, x1 = w / 2 + over, z0 = -d / 2 - over, z1 = d / 2 + over, y0 = h, y1 = h + rh;
    const R = [[x0, y0, z1], [x1, y0, z1], [x1, y1, 0], [x0, y0, z1], [x1, y1, 0], [x0, y1, 0], [x1, y0, z0], [x0, y0, z0], [x0, y1, 0], [x1, y0, z0], [x0, y1, 0], [x1, y1, 0],
      [x0 + over, y0, z1 - over], [x0 + over, y1, 0], [x0 + over, y0, z0 + over], [x1 - over, y0, z0 + over], [x1 - over, y1, 0], [x1 - over, y0, z1 - over]];
    const rg = new THREE.BufferGeometry(); rg.setAttribute('position', new THREE.Float32BufferAttribute(R.flat(), 3));
    parts.push(facet(rg, (c, n, i) => (i >= 4 ? tone(front, seed * 7 + i, 0.6) : tone(roof, seed * 11 + i, 0.8))));
    // windows: small dark panes on the long sides
    if (o.windows !== false) {
      const nw = Math.max(1, Math.round(w / 0.22)), rows = Math.max(1, Math.round(h / 0.3));
      for (let r = 0; r < rows; r++) for (let k = 0; k < nw; k++) for (const s of [-1, 1]) {
        const wg = new THREE.PlaneGeometry(0.07, 0.1); if (s < 0) wg.rotateY(Math.PI);
        wg.translate(-w / 2 + (k + 0.5) * w / nw, h * (r + 0.55) / rows, s * (d / 2 + 0.004));
        parts.push(facet(wg, () => new THREE.Color(PAL.window)));
      }
    }
    return merge(parts);
  }

  // ---------------------------------------------------------------- paper labels
  // flag(): a paper flag on a pin, as in the style. num may be '' for a place name. side 1 = paper to the right.
  const FLAGS = [];      // every flag, so the update can keep them a readable size on screen
  function flag(num, word, { height = 1.25, side = 1, scale = 1 } = {}) {
    const FONT = '700 150px "Oswald"', PXH = 250, BH = 0.64, u = BH / PXH, gap = num ? 34 : 0, pad = 50, notch = 70;
    const meas = document.createElement('canvas').getContext('2d'); meas.font = FONT; meas.letterSpacing = '7px';
    const wn = num ? meas.measureText(String(num)).width : 0, ww = meas.measureText(word).width, W = Math.ceil(pad + wn + gap + ww + pad + notch);
    const x0 = side > 0 ? pad : notch + pad;
    const tex = K.canvasTex(W, PXH, (ctx) => {
      ctx.fillStyle = PAL.paper; ctx.fillRect(0, 0, W, PXH);
      ctx.font = FONT; ctx.letterSpacing = '7px'; ctx.textBaseline = 'alphabetic';
      if (num) { ctx.fillStyle = PAL.accent; ctx.fillText(String(num), x0, PXH / 2 + 60); }
      ctx.fillStyle = PAL.ink; ctx.fillText(word, x0 + wn + gap, PXH / 2 + 60);
    });
    const w = W * u, s = new THREE.Shape();
    s.moveTo(0, 0); s.lineTo(w, 0); s.lineTo(w - notch * u, BH / 2); s.lineTo(w, BH); s.lineTo(0, BH); s.closePath();
    const sg = new THREE.ShapeGeometry(s), uv = sg.attributes.uv, sp = sg.attributes.position;
    for (let i = 0; i < sp.count; i++) { const fx = sp.getX(i) / w; uv.setXY(i, side > 0 ? fx : 1 - fx, sp.getY(i) / BH); if (side < 0) sp.setX(i, -sp.getX(i)); }
    if (side < 0) sg.index.array.reverse();
    const board = new THREE.Mesh(sg, new THREE.MeshStandardMaterial({ map: tex, emissiveMap: tex, emissive: '#ffffff', emissiveIntensity: 0.35, roughness: 0.95, side: THREE.DoubleSide }));
    board.position.set(0, height - BH - 0.05, 0.03); board.castShadow = true; board.receiveShadow = true;
    const pg = new THREE.CylinderGeometry(0.02, 0.02, height, 5); pg.translate(0, height / 2, 0);
    const pole = new THREE.Group(), pin = mesh(facet(pg, () => new THREE.Color(PAL.ink)), faceted({ roughness: 0.6 }));
    const head = mesh(facet(new THREE.IcosahedronGeometry(0.075, 0), (c, n, i) => tone(PAL.accent, i, 0.7)), faceted({ roughness: 0.5 })); head.position.y = height + 0.04;
    pole.add(pin, head, board);
    const group = new THREE.Group(); group.add(pole); group.scale.setScalar(scale); group.userData.base = scale; FLAGS.push(group);
    const pop = (t, t0, t1 = Infinity) => {
      const a = K.spring(t - t0, 2.6, 0.38), b = K.spring(t - t0 - 0.14, 2.1, 0.42), out = t1 === Infinity ? 0 : K.seg(t, t1, t1 + 0.35, K.ease.in);
      group.visible = t > t0 && out < 1; pole.scale.set(1, Math.max(0.001, a * (1 - out)), 1);
      board.rotation.y = side * (1 - b) * -1.9 + 0.06 * Math.sin(t * 2.1 + t0) * (1 - out); board.scale.set(Math.max(0.001, K.seg(t, t0 + 0.12, t0 + 0.34, K.ease.out) * (1 - out)), 1, 1);
    };
    return { group, pop, board };
  }
  // card(): a paper card that always faces the camera (for readouts on the globe and above thermometers).
  // lines: [{ text, color, size }] stacked; anchored at its bottom centre.
  const cardCache = new Map();
  function cardTex(lines, o = {}) {
    const key = JSON.stringify([lines, o.pad]);
    if (cardCache.has(key)) return cardCache.get(key);
    const meas = document.createElement('canvas').getContext('2d'), pad = o.pad || 44;
    let wpx = 0, hpx = pad;
    const L = lines.map((l) => { const px = l.size || 120; meas.font = `700 ${px}px "Oswald"`; meas.letterSpacing = '5px'; const w = meas.measureText(l.text).width + (l.num ? meas.measureText(l.num).width + px * 0.3 : 0); wpx = Math.max(wpx, w); const y = hpx + px * 0.5; hpx += px * 1.05; return { ...l, px, y }; });
    hpx += pad * 0.8; wpx = Math.ceil(wpx + pad * 2); hpx = Math.ceil(hpx);
    const tex = K.canvasTex(wpx, hpx, (ctx) => {
      const r = 26; ctx.fillStyle = PAL.paper; ctx.beginPath(); ctx.roundRect(0, 0, wpx, hpx, r); ctx.fill();
      ctx.fillStyle = PAL.accent; ctx.fillRect(0, hpx - 14, wpx, 14);
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      for (const l of L) {
        ctx.font = `700 ${l.px}px "Oswald"`; ctx.letterSpacing = '5px';
        if (l.num) { const nw = ctx.measureText(l.num).width, g = l.px * 0.3, tw = ctx.measureText(l.text).width, x0 = wpx / 2 - (nw + g + tw) / 2; ctx.textAlign = 'left'; ctx.fillStyle = PAL.accent; ctx.fillText(l.num, x0, l.y + l.px * 0.06); ctx.fillStyle = l.color || PAL.ink; ctx.fillText(l.text, x0 + nw + g, l.y + l.px * 0.06); ctx.textAlign = 'center'; }
        else { ctx.fillStyle = l.color || PAL.ink; ctx.fillText(l.text, wpx / 2, l.y + l.px * 0.06); }
      }
    });
    const v = { tex, aspect: wpx / hpx }; cardCache.set(key, v); return v;
  }
  function card(lines, { height = 0.8, glow = 0.45 } = {}) {
    const g = new THREE.PlaneGeometry(1, 1); g.translate(0, 0.5, 0);
    const mat = new THREE.MeshStandardMaterial({ map: null, emissiveMap: null, emissive: '#ffffff', emissiveIntensity: glow, roughness: 0.95, transparent: true, alphaTest: 0.05, side: THREE.DoubleSide });
    const m = new THREE.Mesh(g, mat); m.castShadow = false; m.receiveShadow = false;
    const holder = new THREE.Group(), zoom = new THREE.Group(); zoom.add(m); holder.add(zoom);
    const set = (ls) => { const c = cardTex(ls); if (mat.map !== c.tex) { mat.map = c.tex; mat.emissiveMap = c.tex; mat.needsUpdate = true; } m.scale.set(height * c.aspect, height, 1); };
    set(lines);
    const pop = (t, t0, t1 = Infinity) => { const a = K.spring(t - t0, 2.4, 0.42), out = t1 === Infinity ? 0 : K.seg(t, t1, t1 + 0.3, K.ease.in); holder.visible = t > t0 && out < 1; const s = Math.max(0.001, a * (1 - out)); holder.scale.setScalar(s); };
    return { group: holder, zoom, mesh: m, set, pop };
  }
  const degTxt = (v, dp = 0) => { const r = +v.toFixed(dp); return (r > 0 ? '+' : r < 0 ? '−' : '') + Math.abs(r).toFixed(dp) + ' °C'; };
  // thermometer(): a faceted glass tube with a coral column and a readout card above. level from value via range.
  function thermometer({ height = 1.6, lo = -25, hi = 30, card: cardH = 0.42 } = {}) {
    const g = new THREE.Group(), tube = new THREE.CylinderGeometry(0.075, 0.075, height, 6); tube.translate(0, height / 2 + 0.12, 0);
    g.add(mesh(facet(tube, (c, n, i) => tone(PAL.paper, i, 0.5)), faceted({ roughness: 0.4 })));
    const bulb = mesh(facet(new THREE.IcosahedronGeometry(0.15, 0), (c, n, i) => tone(PAL.accent, i, 0.6)), faceted({ roughness: 0.5, glow: 0.1 })); bulb.position.y = 0.1; g.add(bulb);
    const colG = new THREE.CylinderGeometry(0.045, 0.045, 1, 6); colG.translate(0, 0.5, 0);
    const col = mesh(facet(colG, (c, n, i) => tone(PAL.accent, i, 0.5)), faceted({ roughness: 0.5, glow: 0.1 })); col.position.y = 0.12; g.add(col);
    // freezing mark
    const zm = new THREE.BoxGeometry(0.26, 0.025, 0.04), z0 = 0.12 + height * (0 - lo) / (hi - lo);
    const mark = mesh(facet(zm, () => new THREE.Color(PAL.cold)), faceted()); mark.position.y = z0; g.add(mark);
    const readout = card([{ text: '0 °C', size: 120 }], { height: cardH }); readout.group.position.y = height + 0.32; g.add(readout.group);
    const set = (v, dp = 0) => { col.scale.y = Math.max(0.01, height * K.clamp((v - lo) / (hi - lo))); readout.set([{ text: degTxt(v, dp), size: 120, color: v < 0 ? '#2d6fb0' : PAL.accent }]); };
    set(0);
    return { group: g, set, readout };
  }
