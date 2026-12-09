# Handoff package

Working tools and data from the session that built the physics-first simulator and model (PRs 146 and 147).
Run everything from the repository root with `PYTHONPATH=.`.

## tools/
- `run_training.sh OUT_DIR`: retrain the built-in model with checkpoints (`train_resumable.py`). Takes about
  4 hours on 4 CPUs. Start it with `setsid nohup`, because the cloud container restarts when idle and
  background shells stop after 2 h. Rerun the same command to resume from the last epoch. It finishes when
  `OUT_DIR/train.log` ends with `exit 0`.
- `real_check.py MODEL_DIR [out.json]`: the model on real capacitors (NASA EOS-2, PoFINN, NASA ES14). It uses
  `../realdata`. To refresh the stored check after a retrain, use `caplife.real_capacitor_check.build(...)`
  with these files and write `artifacts/six_rul/real_capacitor_check.json`.
- `eval_widths.py MODEL_DIR [n] [seed]`: 80% range width (high ÷ low end of life) and coverage by share of life,
  on fresh simulated capacitors. Writes `MODEL_DIR/eval_widths.csv`.
- `endurance_pop.py N`: lives on the datasheet endurance test (spread around the rated life).
- `fleet_mix.py N SEED`: end-of-life cause mix.
- `seedscan.py`: finds a simulate_fleet seed with enough qualifying capacitors for
  `test_as_if_always_scales_the_whole_life_by_exactly_the_arrhenius_factor`.

## practice/
- `original/`: 10 field capacitors, mostly capacitance, ESR and leakage only. 7 of 10 inside the range;
  3 miss because they die by gas that is not measured.
- `with_expansion/`: the same 10 with case expansion added for CAP-01, 03 and 06. 10 of 10 inside the range.
- `all_six/`: 10 new capacitors with all six parameters, every rating and condition, and realistic values.
  8 of 10 inside the range. CAP-01's range is 37,483–55,961 h, and the user objected to how wide it is.
- `generators/`: `cd` here and run `make_practice10.py OUT ANSWERS` or `make_all6.py OUT ANSWERS`, with
  `PYTHONPATH` set to the repo. Both reproduce the files exactly. `run_variant.py` adds gas readings to chosen
  capacitors without changing any other draw.
