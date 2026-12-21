
    // ============================================================ the score: every move has a sound; big hits sit in the pauses
    sound(k) {
      const m = (fn) => k.withMinor(fn);
      // beds and music (dropped automatically under a voiceover)
      k.music('pad', 0, END, { bpm: 64, gain: 0.7, chords: [['D3', 'A3', 'E4', 'F#4'], ['B2', 'F#3', 'D4', 'A4'], ['G2', 'D3', 'B3', 'F#4'], ['A2', 'E3', 'C#4', 'G4']] });
      k.bed('room', 0, END, { gain: 0.6 });
      k.bed('rain', W('reality', 'rain') - 0.2, B.brief.a, { gain: 0.7 }); k.bed('rain', CUTS[3], CUTS[4], { gain: 0.8 }); k.bed('rain', CUTS[15], CUTS[16], { gain: 1 });
      // wind: a filtered noise swell
      const wind = (t, d, g = 1, f = 500) => k.noise(t, { dur: d, color: 'pink', filter: 'bandpass', f: [[0, f * 0.6], [d * 0.5, f * 1.6], [d, f * 0.7]], q: 0.7, gain: 0.12 * g, a: d * 0.4, hold: d * 0.2, bus: 'amb' });
      // water: a soft rising pluck chain for heat carried by the sea
      const water = (t, n = 4, root = 'D5') => { for (let i = 0; i < n; i++) k.tone(t + i * 0.11, { f: SOUND.hz(root) * Math.pow(2, [0, 4, 7, 11, 14][i % 5] / 12), type: 'sine', dur: 0.35, gain: 0.07, a: 0.004, verb: 0.35 }); };
      const chill = (t) => { k.tone(t, { f: 'B6', dur: 0.9, gain: 0.05, verb: 0.4 }); k.tone(t + 0.05, { f: 'F#7', dur: 0.7, gain: 0.03, verb: 0.4 }); };
      const flag = (t, pan = 0) => { k.play('paper', t - 0.05, { dur: 0.18, gain: 0.8, pan }); k.play('pop', t + 0.08, { f: 520, gain: 0.8, pan }); };
      const card = (t, pan = 0) => m(() => { k.play('pop', t, { f: 760, gain: 0.7, pan }); k.play('tick', t + 0.05, { pan }); });
      const unfold = (t, d = 1.6) => m(() => { k.play('paper', t, { dur: d, gain: 1 }); });

      // ---- scene changes: a soft cloud whoosh in every pause
      CUTS.forEach((c, i) => { k.play('whoosh', c - 0.45, { dur: 0.95, top: 1800, gain: 0.9, pan: i % 2 ? 0.3 : -0.3 }); });

      // ---- village
      k.play('ding', 0.05, { f: 'A5', gain: 0.6 });
      m(() => { k.play('sparkle', W('imagine', 'rooftops'), { n: 4 }); chill(W('imagine', 'frozen')); k.play('swish', W('imagine', 'white')); k.play('thud', W('imagine', 'buried'), { f: 90, gain: 0.5 }); });
      // ---- globe 1
      m(() => { k.play('riser', B.north.a, { dur: 2.2, gain: 0.6 }); chill(B.north.b - 1); });
      k.play('ding', W('meet', 'danish'), { f: 'E6', gain: 0.5 }); flag(W('meet', 'sønderborg'));
      // ---- town 1
      wind(W('reality', 'wind') - 0.2, 3.2, 1.2); m(() => k.play('swish', W('reality', 'wind'), { dur: 0.4 }));
      flag(C0(1) + 0.6, 0.3); flag(C0(1) + 1.4, -0.3);
      m(() => { k.play('sparkle', W('brief', 'snow'), { n: 5, gain: 0.7 }); k.play('swish', W('brief', 'disappears'), { dur: 0.5 }); });
      k.play('riser', B.why.a - 0.2, { dur: 1.4, gain: 0.5 });
      // ---- globe 2: the 55th parallel and the far-away places
      m(() => k.play('stroke', W('lat55', 'fifty'), { material: 'marker', dur: 1.6, gain: 0.8 })); card(W('lat55', 'fifty'));
      flag(W('moscow', 'moscow'), 0.4); card(W('moscow', 'cold'), 0.4); chill(W('moscow', 'cold') + 0.2);
      m(() => k.play('stroke', W('moscow', 'moscow') + 0.5, { material: 'marker', dur: 4.5, gain: 0.6 }));
      flag(W('canada', 'canada') + 0.4, -0.4); card(W('canada', 'below'), -0.4); chill(W('canada', 'below') + 0.2);
      card(W('mild', 'above')); k.play('ding', W('mild', 'above') + 0.1, { f: 'G5', gain: 0.4 });
      k.play('impact', (B.surprise.b + B.notLat.a) / 2, { gain: 0.35 });
      m(() => { for (let i = 0; i < 3; i++) k.play('tock', B.notLat.a + 0.15 + i * 0.28, { f: 640, gain: 0.6 }); });
      // the long trip to the tropics
      k.play('whoosh', W('travel', 'thousands') - 0.3, { dur: 2.6, top: 1400, gain: 0.8 });
      m(() => k.play('sparkle', W('travel', 'warm waters'), { n: 6 }));
      flag(W('gulf', 'gulf stream')); water(W('gulf', 'begins'), 5, 'A4');
      flag(W('nac', 'north atlantic current')); water(W('nac', 'transports'), 5, 'D5');
      k.play('riser', W('pump', 'heat transport') - 0.6, { dur: 0.9, gain: 0.5 }); k.play('thud', W('pump', 'heat transport') + 0.3, { f: 80, gain: 0.5 });
      m(() => { water(W('pump', 'circulation'), 4, 'E4'); k.play('sparkle', W('solar', 'solar'), { n: 8 }); water(W('solar', 'redistribute'), 5, 'F#5'); });
      m(() => { k.play('riser', W('toAir', 'transfers') - 0.2, { dur: 1.6, gain: 0.5 }); water(W('milderAir', 'milder'), 3, 'A5'); });
      // the wind
      wind(W('wind', 'wind') - 0.3, 3.4, 1.4, 650); flag(W('westerlies', 'westerly'), -0.3);
      wind(B.across.a, 4.4, 0.9, 520); m(() => k.play('swish', W('moist', 'moisture'), { dur: 0.6 }));
      // ---- town 2
      wind(W('arrive', 'strong') - 0.3, 4, 1.6, 420); m(() => k.play('slap', W('arrive', 'rainfall'), { gain: 0.4 }));
      // ---- globe 3: cold continent
      chill(W('eastAir', 'colder')); m(() => { for (let i = 0; i < 6; i++) k.play('tick', W('landLoss', 'lose') + i * 0.09, { f: 5200 - i * 300, gain: 0.6 }); });
      wind(W('easterly', 'easterly') - 0.3, 4.2, 1.2, 900); card(W('easterly', 'temperatures') - 0.2);
      m(() => { for (let i = 0; i < 5; i++) k.play('count', W('easterly', 'below') + i * 0.24); }); chill(W('easterly', 'below') + 1.3);
      // ---- town 3: heavy snow, then the coast
      k.play('impact', C0(5) + 0.2, { gain: 0.35 }); m(() => k.play('sparkle', W('heavySnow', 'heavy'), { n: 8 }));
      m(() => k.play('swish', W('heavySnow', 'mild'), { dur: 0.6 }));
      k.play('riser', B.special.a, { dur: 1.8, gain: 0.45 });
      flag(W('coast', 'waterways'), -0.2); flag(W('coast', 'islands'), 0.3); flag(W('coast', 'baltic'), 0.5); water(W('coast', 'coast'), 3, 'D5');
      m(() => water(W('protect', 'additional'), 5, 'B4'));
      // ---- heat lab
      flag(B.shc.a + 0.4, -0.4); flag(B.shc.a + 0.8, 0.4); flag(W('shc', 'specific')); k.play('ding', W('shc', 'specific') + 0.15, { f: 'D6', gain: 0.5 });
      m(() => { k.play('sparkle', W('energy', 'energy'), { n: 7 }); for (let i = 0; i < 8; i++) k.play('count', W('energy', 'energy') + 0.5 + i * 0.17, { pan: -0.4 }); for (let i = 0; i < 3; i++) k.play('count', W('energy', 'energy') + 0.6 + i * 0.45, { pan: 0.4 }); });
      m(() => { k.play('swish', W('slow', 'summer'), { dur: 0.35 }); chill(W('slow', 'winter') + 0.2); });
      // ---- town 4: store and release
      m(() => { water(W('store', 'absorbs'), 5, 'G4'); water(W('release', 'releases'), 5, 'D5'); chill(W('release', 'cool')); });
      card(W('coastal', 'coastal'), 0.4); card(W('coastal', 'inland'), -0.4);
      m(() => { for (let i = 0; i < 6; i++) k.play('tick', B.damp.a + 0.6 + i * 1.3, { f: 3000, gain: 0.5, pan: -0.4 }); });
      // ---- twin towns
      m(() => { k.play('pop', W('twins', 'two'), { f: 480, pan: -0.4 }); k.play('pop', W('twins', 'two') + 0.15, { f: 480, pan: 0.4 }); k.play('stroke', W('twins', 'latitude') - 0.2, { material: 'marker', dur: 1.0 }); });
      card(W('twins', 'latitude') + 0.3); unfold(W('surround', 'continental') - 0.3, 2.2);
      m(() => { for (let i = 0; i < 5; i++) k.play('tick', W('swing', 'extreme') + i * 0.6, { f: 2600, pan: -0.5 }); });
      flag(W('terms', 'continental'), -0.5); flag(W('terms', 'maritime'), 0.5); flag(W('latter', 'sønderborg'), 0.5);
      k.play('ding', W('latter', 'sønderborg') + 0.2, { f: 'A5', gain: 0.4 });
      // ---- the air column: a snowflake melting on the way down
      unfold(B.form.a + 0.2, 1.4); m(() => k.play('sparkle', W('form', 'snowflakes'), { n: 5 }));
      card(W('form', 'well below')); card(W('fall', 'layers')); card(W('fall', 'warmer') + 0.2);
      m(() => { k.tone(W('melt', 'melt'), { f: [[0, 1400], [0.6, 500]], type: 'sine', dur: 0.7, gain: 0.06, verb: 0.3 }); k.play('tock', W('melt', 'turning') + 1.7, { f: 900, gain: 0.5 }); });
      // ---- DMI chart
      flag(W('dmi', 'danish'), -0.4); m(() => k.play('swish', W('dmi', 'average'), { dur: 0.4 })); card(W('dmi', 'average') + 0.3, -0.4);
      ['december', 'january', 'february'].forEach((w, i) => { k.play('pop', W('dmi', w), { f: 420 + i * 80, gain: 0.8, pan: (i - 1) * 0.4 }); card(W('dmi', w) + 0.35, (i - 1) * 0.4); });
      ['snowfall', 'sleet', 'rain'].forEach((w, i) => { k.play('stamp', W('degrees', w), { gain: 0.45, pan: (i - 1) * 0.4 }); });
      // ---- town 6: settle and melt
      m(() => { k.play('sparkle', C0(11) + 0.3, { n: 4 }); k.tone(W('settle', 'melt'), { f: [[0, 900], [1.5, 300]], dur: 1.6, gain: 0.05, verb: 0.3 }); }); card(W('settle', 'mild'));
      // ---- profile
      flag(W('low', 'low'), 0.4); unfold(W('mountains', 'mountainous') - 0.2, 2.4); k.play('thud', W('mountains', 'mountainous') + 0.6, { f: 70, gain: 0.45 });
      flag(W('mountains', 'norway'), -0.4);
      m(() => { const tr = W('mountains', 'temperatures'); k.play('stroke', tr - 0.6, { material: 'pencil', dur: 1.0 }); for (let i = 0; i < 3; i++) card(tr + i * 0.45, -0.5); });
      // ---- town 7: climate change, sea-effect snow
      card(B.cc.a + 0.4); m(() => { k.play('riser', W('ccRise', 'rise'), { dur: 3.2, gain: 0.4 }); for (let i = 0; i < 6; i++) k.play('count', W('ccRise', 'rise') + 0.4 + i * 0.5); });
      m(() => k.play('slap', W('snowToRain', 'rain'), { gain: 0.35 }));
      k.play('impact', B.notGone.a - 0.15, { gain: 0.3 }); wind(B.notGone.a, 3.6, 1.2, 380);
      wind(W('seaEffect', 'cold') - 0.3, 4, 1.1, 800); m(() => { water(W('seaEffect', 'moisture'), 4, 'E5'); unfold(W('seaEffect', 'snow') - 1.2, 2.6); k.play('sparkle', W('seaEffect', 'snow') + 0.4, { n: 9 }); });
      m(() => water(W('seaSnow', 'warm'), 4, 'A4'));
      // ---- globe 4: summary
      SUMMARY.forEach((_, i) => { const t = [W('sum1', 'ocean'), W('sum2', 'prevailing'), W('sum3', 'seawater'), W('sum3', 'elevation')][i]; flag(t, [-0.5, -0.2, 0.2, 0.5][i]); k.play('ding', t + 0.1, { f: ['D5', 'F#5', 'A5', 'D6'][i], gain: 0.35 }); });
      // ---- town 8: the window
      m(() => { k.play('tock', C0(15) + 0.4, { f: 520, gain: 0.5 }); k.play('riser', W('window', 'much larger') - 0.4, { dur: 2.2, gain: 0.45 }); });
      // ---- globe 5: everything connected
      ['ocean', 'atmospheric', 'geography', 'water'].forEach((w, i) => m(() => k.play('ding', W('combined', w), { f: ['A5', 'C#6', 'E6', 'A6'][i], gain: 0.5 })));
      m(() => { k.play('stroke', W('connected', 'connected'), { material: 'marker', dur: 2.6, gain: 0.6 }); water(W('connected', 'away'), 5, 'D5'); });
      k.play('whoosh', B.planet.a - 0.2, { dur: 1.6, top: 1200, gain: 0.6 });
      k.play('success', W('example', 'sønderborg'), { f: 'D6', gain: 0.6 }); m(() => k.play('sparkle', W('example', 'sønderborg') + 0.25, { n: 6 }));
      function C0(i) { return CUTS[i]; }
    },
  });
}
