# Why does it snow so little in Sønderborg?

A 7-minute low-poly 3D explainer built in three.js and timed to the voiceover.

- `index.html` is the finished, self-contained player. Open it in a browser and press **Load voiceover** (or drop the WAV on the page). With a voiceover loaded, the audio drives the clock. Without one, the film runs on its own clock. Sound effects are synthesized live.
- `src/style/*.js` is the film:
  - `01-content.js` holds the BEATS table (one entry per subtitle line), word timing, places and the climate numbers.
  - `02`–`06` build the sets (globe, town, village, lab islets) and the moving parts.
  - `07-update.js` is the shot list and the stateless `update(t)`.
  - `08-sound.js` is the sound score.
- `src/stage.js` and `src/sound.js` are the STAGE and SOUND kits, unchanged.
- `make.js` assembles `index.html` from `src/shell.html`, the kits, the style files and `data/land.txt`.
- `data/land.txt` holds the Natural Earth 1:50m land outlines (public domain), simplified to about 12 km and delta-encoded.

## Rebuild

```bash
node make.js
```

## Render the video (headless Chromium with SwiftShader)

```bash
npm i three@0.187.0 playwright-core @fontsource/oswald@5
```

```bash
for w in 0 1 2 3; do node render.js $w 4 3 & done; wait
```

```bash
node fx.js
```

`render.js` writes `out/seg_<w>.mp4`: it opens one browser per CPU core and gives each a slice of the frames. `fx.js` writes `out/effects.wav`. Join the segments with ffmpeg's concat demuxer, then mix in the voiceover with the loudnorm/sidechain command.

## Numbers on screen

The temperatures shown are rounded approximations of January and winter means:

| Place | Shown |
|---|---|
| Sønderborg | about +1 °C in January; +3, +1 and +2 °C for Dec, Jan and Feb |
| Moscow | about −6 °C |
| Thompson, Manitoba | about −21 °C |

Check them against the DMI and Environment Canada climate normals before using the film anywhere formal. The lab, twin-town and altitude scenes are illustrations, not measurements; the altitude ticks use the standard 6.5 °C per km lapse rate.
