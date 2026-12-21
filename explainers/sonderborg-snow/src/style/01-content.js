{
  // ================================================================ content (change this block for a new topic)
  // BEATS: one entry per idea, timed from the voiceover (seconds). `say` is what is spoken, `show` what the picture
  // does while it is said. Every move in build() reads its times from here (B.id.a / B.id.b) or from word times
  // (W('id', 'word')), never from loose numbers, so a new take only means editing this table.
  const BEATS = [
    { id: 'askWinter', a: 0.000, b: 3.710, say: 'When you think of Northern Europe in winter, what comes to mind?', show: 'Snowy Nordic village at dawn, flakes drifting past snow-heavy rooftops' },
    { id: 'imagine', a: 4.140, b: 11.590, say: 'Perhaps snow-covered rooftops, frozen lakes, white landscapes, and streets buried beneath thick layers of snow.', show: 'Crane over the rooftops, across the frozen lake, up to the white hills; snow drifts swell in the street' },
    { id: 'north', a: 12.030, b: 16.870, say: 'After all, the farther north you travel, the colder you would expect the weather to become.', show: 'Through the clouds to the globe: winter snow cover creeps south from the pole, a traveller pin climbs north and its thermometer drops' },
    { id: 'meet', a: 17.210, b: 22.280, say: 'But there is something rather interesting about a small Danish city called Sønderborg.', show: 'Globe turns to Denmark, Denmark flashes, a pin drops on Sønderborg' },
    { id: 'reality', a: 22.460, b: 31.990, say: 'Despite its northern geographical location, the city often experiences winters dominated by rain, wind, and cloudy skies rather than persistent snowfall.', show: 'Dive into Sønderborg on Alssund: green, wet; rain starts, wind bends the trees, cloud closes over' },
    { id: 'brief', a: 32.200, b: 36.670, say: 'Occasionally, snow does arrive, but it frequently disappears within a short period.', show: 'Rain turns to snow, roofs whiten, then it thaws away patch by patch' },
    { id: 'why', a: 37.110, b: 38.770, say: 'So why does this happen?', show: 'Camera rises off the wet town' },
    { id: 'howNorth', a: 39.010, b: 44.170, say: 'How can a city located so far north experience such relatively mild winters?', show: 'Rising high above the town toward the cloud deck' },
    { id: 'lat55', a: 44.680, b: 48.730, say: 'Sønderborg lies at approximately fifty-five degrees north of the equator.', show: 'Globe: Sønderborg pin, the 55°N ring starts to draw, equator line glows' },
    { id: 'moscow', a: 49.080, b: 56.200, say: 'Interestingly, this places it at almost the same latitude as Moscow, a city famous for its cold and snowy winters.', show: 'Ring runs east to a Moscow pin in snow; its card reads about −6 °C' },
    { id: 'canada', a: 56.430, b: 61.850, say: 'Parts of Canada at similar latitudes also experience temperatures far below freezing for extended periods.', show: 'Ring closes round the pole to Thompson, Canada: about −21 °C' },
    { id: 'mild', a: 62.220, b: 67.520, say: 'Yet Sønderborg frequently experiences winter temperatures just a few degrees above zero.', show: 'Back on Sønderborg: its card reads about +1 °C, green Denmark against white continents' },
    { id: 'surprise', a: 67.720, b: 71.040, say: 'This surprising difference reveals something important about our planet.', show: 'Pull back over the pole: three pins on one ring, three very different numbers' },
    { id: 'notLat', a: 71.130, b: 74.430, say: 'Latitude alone does not determine how cold a place becomes.', show: 'The ring pulses; hold on the whole comparison' },
    { id: 'travel', a: 75.060, b: 84.160, say: 'To understand this climatic mystery, we need to travel thousands of kilometres away from Denmark, across the Atlantic Ocean, towards the warm waters of the tropics.', show: 'A dashed path runs from Denmark across the Atlantic to the Caribbean; the tropical sea warms' },
    { id: 'gulf', a: 84.500, b: 89.240, say: 'Here begins one of the most influential ocean currents on Earth, the Gulf Stream.', show: 'A warm ribbon unfolds out of the Gulf of Mexico up the American coast: GULF STREAM' },
    { id: 'nac', a: 89.370, b: 96.100, say: 'Together with its extension, the North Atlantic Current, it transports enormous amounts of heat towards the northern Atlantic Ocean.', show: 'The ribbon carries on to Europe: NORTH ATLANTIC CURRENT; warm gems stream along it' },
    { id: 'pump', a: 96.800, b: 102.220, say: 'Think of this ocean circulation as a gigantic natural heat transport system.', show: 'Pull back: the cool return current closes the loop, the whole gyre turns' },
    { id: 'solar', a: 102.570, b: 108.640, say: 'Solar energy warms the tropical ocean, and ocean currents redistribute some of this heat towards higher latitudes.', show: 'A low-poly sun sends warm gems into the tropical sea; the current carries them north' },
    { id: 'toAir', a: 109.250, b: 115.490, say: 'As relatively warm ocean water moves across the Atlantic, it transfers heat to the atmosphere above it.', show: 'Close on the mid-Atlantic: heat gems rise off the current into the air' },
    { id: 'milderAir', a: 115.750, b: 121.180, say: 'This helps keep the air over the North Atlantic considerably milder during winter than it would otherwise be.', show: 'A warm layer of air settles over the North Atlantic; ice stays far north' },
    { id: 'onlyPart', a: 121.680, b: 124.700, say: 'But the ocean current is only part of the explanation.', show: 'Current dims back, camera lifts' },
    { id: 'wind', a: 124.820, b: 127.630, say: 'The wind plays an equally fascinating role.', show: 'First paper wind streamers lift off the Atlantic' },
    { id: 'westerlies', a: 128.060, b: 133.730, say: 'Denmark is located within a geographical region dominated by prevailing westerly winds.', show: 'A belt of westerly streamers wraps the mid-latitudes; WESTERLIES' },
    { id: 'across', a: 134.080, b: 138.580, say: 'These winds frequently travel across the Atlantic Ocean before reaching Northern Europe.', show: 'Follow the streamers east across the ocean to Europe' },
    { id: 'moist', a: 138.740, b: 143.740, say: 'During their journey, they carry relatively mild and moisture-rich air towards Denmark.', show: 'Vapour rises into the wind, small clouds ride it to Denmark' },
    { id: 'arrive', a: 144.140, b: 153.080, say: 'By the time this air reaches Sønderborg, it often brings clouds, strong winds, and rainfall instead of the extreme cold necessary for prolonged snowfall.', show: 'Down into Sønderborg: clouds roll in from the west, wind streaks, rain' },
    { id: 'eastAir', a: 153.350, b: 160.510, say: 'In contrast, winter air travelling from eastern Europe or the interior of Russia can become significantly colder.', show: 'Globe over Eurasia: the continent chills to icy blue' },
    { id: 'landLoss', a: 160.600, b: 165.640, say: 'This is because large continental landmasses lose heat much more rapidly than oceans.', show: 'Heat gems escape the land quickly; over the sea they linger' },
    { id: 'easterly', a: 165.960, b: 173.740, say: 'Whenever these cold easterly or northeasterly winds reach Denmark, temperatures can drop below freezing, creating favourable conditions for snow.', show: 'Icy streamers blow west to Denmark, the snow line slides over it, the card drops below zero' },
    { id: 'heavySnow', a: 174.090, b: 180.120, say: 'This explains why Sønderborg can occasionally experience heavy snowfall, even though its winters are generally mild.', show: 'Sønderborg in a heavy snowfall, then it starts to thaw' },
    { id: 'special', a: 180.410, b: 184.880, say: 'However, there is another reason why Sønderborg itself is particularly interesting.', show: 'Sky clears, crane up over the town' },
    { id: 'coast', a: 185.120, b: 191.640, say: 'The city is located directly on the coast, surrounded by waterways, islands, and the waters of the western Baltic Sea.', show: 'Wide aerial: ALSSUND, ALS and BALTIC SEA flags pop as named' },
    { id: 'protect', a: 191.810, b: 197.120, say: 'Its geographical surroundings provide an additional layer of protection against extreme winter temperatures.', show: 'The water around the town glows warm, a gentle ring of heat' },
    { id: 'shc', a: 197.560, b: 202.110, say: 'Water has a remarkable physical property known as high specific heat capacity.', show: 'Lab table: a block of land and a block of water; SPECIFIC HEAT CAPACITY' },
    { id: 'energy', a: 202.450, b: 207.210, say: 'In simple terms, water requires a relatively large amount of energy to change its temperature.', show: 'Equal sun-gems fall into both; the land thermometer shoots up, the water one barely moves' },
    { id: 'slow', a: 207.580, b: 213.060, say: 'Compared with land, water heats up more slowly during summer and cools down more slowly during winter.', show: 'Summer light then winter light: land swings hot then cold, water stays steady' },
    { id: 'store', a: 213.840, b: 218.830, say: 'Throughout the warmer months, the sea surrounding Sønderborg absorbs and stores thermal energy.', show: 'Summer Sønderborg: sunlight gems sink into the sea, the sea facets turn amber' },
    { id: 'release', a: 219.050, b: 226.220, say: 'When winter arrives and the surrounding land begins to cool, the seawater gradually releases some of that stored energy into the atmosphere.', show: 'Light turns to winter, the land frosts, warm gems rise off the sea' },
    { id: 'coastal', a: 226.440, b: 232.760, say: 'Consequently, coastal areas often remain warmer during winter than inland regions experiencing similar weather conditions.', show: 'Two thermometers: frosty inland about −3 °C, the coast about +2 °C' },
    { id: 'damp', a: 232.970, b: 241.100, say: 'This marine influence creates a significant dampening effect on the climate, preventing temperatures from dropping as low as they might in places further from the sea.', show: 'Day and night pass: inland swings far, the coast barely moves' },
    { id: 'twins', a: 241.610, b: 246.800, say: 'Imagine two identical cities located at exactly the same latitude.', show: 'Two identical paper towns pop up on one latitude line' },
    { id: 'surround', a: 247.060, b: 253.730, say: 'One is surrounded by a vast continental landmass, while the other is surrounded by seawater.', show: 'Land unfolds around the left town, sea around the right one' },
    { id: 'swing', a: 254.180, b: 263.660, say: 'During winter, the continental city will generally experience more extreme temperature drops, while the coastal city will experience smaller temperature fluctuations.', show: 'Winter light; the left thermometer plunges and swings, the right one wobbles around +2 °C' },
    { id: 'terms', a: 264.140, b: 267.910, say: 'This difference is known as continental versus maritime climate.', show: 'Flags: CONTINENTAL, then MARITIME' },
    { id: 'latter', a: 268.420, b: 271.070, say: 'Sønderborg is a clear example of the latter.', show: 'A SØNDERBORG flag joins the maritime town' },
    { id: 'precip', a: 271.940, b: 275.250, say: 'Now, consider what happens when precipitation reaches the city.', show: 'Back over Sønderborg, looking up into a cloud' },
    { id: 'form', a: 275.550, b: 280.070, say: 'Snowflakes can form high in the atmosphere, where temperatures are well below freezing.', show: 'A column of air above the town; the cold top layer (−8 °C); a snowflake unfolds in the cloud' },
    { id: 'fall', a: 280.100, b: 285.060, say: 'But as they fall towards the ground, they may pass through layers of warmer air.', show: 'The flake falls; the 0 °C line and the warm layer below (+3 °C) appear' },
    { id: 'melt', a: 285.140, b: 291.850, say: 'If those layers are sufficiently warm, the snowflakes begin to melt before reaching the surface, eventually turning into rain.', show: 'The flake melts into a drop at the 0 °C line; all flakes become rain on the roofs' },
    { id: 'dmi', a: 292.440, b: 302.830, say: "Historical climate data from the Danish Meteorological Institute shows that Sønderborg's average temperatures during December, January, and February have often remained above freezing.", show: 'Data table: DEC, JAN, FEB bars rise through the 0 °C plane: about +3, +1, +2 °C' },
    { id: 'degrees', a: 303.150, b: 309.750, say: 'Even a difference of just a few degrees can determine whether a winter day brings snowfall, sleet, or rain.', show: 'A temperature strip: SNOW, SLEET, RAIN zones a few degrees apart, each with its own precipitation' },
    { id: 'settle', a: 309.950, b: 315.130, say: 'And when snow does settle on the ground, relatively mild temperatures can cause it to melt quickly.', show: 'Snow-covered Sønderborg thaws in seconds; thermometer +3 °C' },
    { id: 'low', a: 315.720, b: 319.200, say: "The city's low elevation also contributes to this pattern.", show: 'A cut-away block of flat Sønderborg land, barely above the sea' },
    { id: 'mountains', a: 319.280, b: 328.640, say: 'Unlike the mountainous regions of Norway and Sweden, Sønderborg has no major mountains where temperatures decrease with altitude and snow can remain for extended periods.', show: 'Scandinavian mountains rise beside it; temperatures fall with height (+2, −4.5, −11 °C); snow stays on the peaks' },
    { id: 'cc', a: 328.760, b: 330.450, say: 'Then there is climate change.', show: 'Back in town: a big thermometer by the quay, hovering near zero' },
    { id: 'ccRise', a: 331.060, b: 340.430, say: 'As average winter temperatures rise, locations that already experience temperatures close to freezing become increasingly sensitive to even small amounts of warming.', show: 'The thermometer creeps up past 0 °C; the light snow on the roofs starts to go' },
    { id: 'snowToRain', a: 341.130, b: 345.580, say: 'A winter day that might previously have produced snow may instead produce rain.', show: 'Falling snow turns to rain in mid-air' },
    { id: 'notGone', a: 346.100, b: 350.020, say: 'However, this does not mean that heavy snowfall will disappear completely.', show: 'The sky darkens to a cold blue' },
    { id: 'seaEffect', a: 350.340, b: 357.930, say: 'Cold air arriving over relatively warmer seawater can sometimes collect moisture and produce surprisingly intense snow showers.', show: 'Icy streamers cross the bay, vapour rises off the warmer sea, shower clouds tower up' },
    { id: 'seaSnow', a: 358.550, b: 364.410, say: 'The sea that normally helps keep Sønderborg warm can, under the right conditions, also help create snow.', show: 'An intense snow shower sweeps the town while the sea still glows warm' },
    { id: 'ultimately', a: 365.130, b: 371.610, say: "Ultimately, Sønderborg's relatively mild winters are the result of several interconnected natural processes.", show: 'Globe of the North Atlantic with everything running' },
    { id: 'sum1', a: 371.980, b: 374.910, say: 'Ocean currents transport heat across the Atlantic.', show: 'Flag 1 OCEAN CURRENTS; the current brightens' },
    { id: 'sum2', a: 374.940, b: 378.750, say: 'Prevailing winds carry mild maritime air towards Denmark.', show: 'Flag 2 WESTERLY WINDS; the streamers brighten' },
    { id: 'sum3', a: 379.100, b: 385.800, say: "The surrounding seawater moderates local temperatures, while the city's low elevation limits prolonged snow accumulation.", show: 'Closer on Denmark: flag 3 SEAWATER, flag 4 LOW ELEVATION' },
    { id: 'window', a: 386.440, b: 395.810, say: 'So the next time you look outside your window in Sønderborg on a cold December morning and see rain instead of snow, remember that you are witnessing something much larger than your local weather.', show: 'At a waterfront window on a grey December morning, rain on the quay; then the camera lifts away' },
    { id: 'combined', a: 396.320, b: 405.230, say: 'You are experiencing the combined effects of ocean circulation, atmospheric movement, geography, and the remarkable ability of water to store heat.', show: 'The globe again: current, winds, land and sea each flash as they are named' },
    { id: 'fascinating', a: 405.750, b: 408.050, say: 'And perhaps that is the most fascinating part.', show: 'Slow push in' },
    { id: 'connected', a: 408.180, b: 414.830, say: 'The winter weather of a small Danish city is connected to natural processes unfolding thousands of kilometres away.', show: 'A bright thread runs from the tropics along the current to the Sønderborg pin' },
    { id: 'planet', a: 415.360, b: 418.560, say: 'Our planet is not simply a collection of separate climates.', show: 'Pull back to the whole globe' },
    { id: 'system', a: 418.590, b: 424.050, say: 'It is an enormous, interconnected system, constantly moving energy from one place to another.', show: 'Every flow running together as the globe turns' },
    { id: 'example', a: 424.350, b: 427.770, say: 'And Sønderborg is a beautiful example of how that system works.', show: 'Settle on Denmark: the warm current arriving, the Sønderborg pin glowing; hold' },
  ];
  const B = Object.fromEntries(BEATS.map((b) => [b.id, b]));
  // Real word timestamps go here when there are some, e.g. WORDS.lat55 = { 'fifty-five': 46.92 }. Until then a word's
  // time is estimated from where it sits in its line, a touch early so the picture leads the voice.
  const WORDS = {};
  function W(id, word, nth = 0) {
    if (WORDS[id] && WORDS[id][word] != null) return WORDS[id][word];
    const b = B[id], s = b.say.toLowerCase(); let i = -1;
    for (let k = 0; k <= nth; k++) i = s.indexOf(word.toLowerCase(), i + 1);
    if (i < 0) throw new Error('no "' + word + '" in beat ' + id);
    return b.a + (b.b - b.a) * (i / s.length) - 0.12;
  }
  const gap = (x, y) => (B[x].b + B[y].a) / 2;    // the middle of the pause between two beats: where scene changes go
  const END = B.example.b + 1.05;

  // The places, as [lat, lon] (degrees).
  const PLACES = { sonderborg: [54.91, 9.79], moscow: [55.76, 37.62], thompson: [55.74, -97.86] };
  // Climate numbers shown on screen (January means, rounded): Sønderborg about +1 °C, Moscow about −6 °C, Thompson
  // (Manitoba) about −21 °C. Winter months in Sønderborg: about +3 / +1 / +2 °C for Dec / Jan / Feb.
  const NUM = { sonderborgJan: '+1 °C', moscowJan: '−6 °C', thompsonJan: '−21 °C', months: [['DEC', 3], ['JAN', 1], ['FEB', 2]] };
  // The ocean currents, [lat, lon] along their path.
  const PATHS = {
    equatorial: [[14.5, -22], [13.5, -32], [13.5, -42], [14.5, -52], [15.5, -62], [16.5, -72], [18.0, -80], [20.5, -85.5], [23.5, -87.0], [25.6, -86.0], [25.0, -83.2], [24.3, -81.2]],
    gulf: [[24.3, -81.2], [25.3, -79.9], [27.5, -79.8], [30.0, -79.8], [32.5, -78.6], [34.6, -75.8], [36.6, -72.5], [38.6, -67.5], [40.3, -61.0], [41.6, -54.5], [42.8, -48.5]],
    nac: [[42.8, -48.5], [44.6, -43.5], [47.0, -38.5], [50.0, -32.0], [52.8, -25.5], [55.2, -19.0], [57.5, -13.0], [59.8, -7.0], [62.0, -1.0], [64.5, 5.0], [67.2, 10.5], [70.2, 16.5]],
    canary: [[45.0, -24.0], [41.0, -19.5], [36.5, -15.0], [31.5, -13.5], [27.0, -16.0], [22.0, -19.5], [17.5, -21.5], [14.5, -22]],
  };
  const SUMMARY = [['1', 'OCEAN CURRENTS'], ['2', 'WESTERLY WINDS'], ['3', 'SEAWATER'], ['4', 'LOW ELEVATION']];
  // scene changes: in the middle of the pauses where the story moves to a new place
  const CUTS = [gap('imagine', 'north'), gap('meet', 'reality'), gap('howNorth', 'lat55'), gap('moist', 'arrive'), gap('arrive', 'eastAir'), gap('easterly', 'heavySnow'), gap('protect', 'shc'),
    gap('slow', 'store'), gap('damp', 'twins'), gap('latter', 'precip'), gap('melt', 'dmi'), gap('degrees', 'settle'), gap('settle', 'low'), gap('mountains', 'cc'), gap('seaSnow', 'ultimately'), gap('sum3', 'window'), gap('window', 'combined')];

