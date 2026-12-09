---
saved-at: 2026-12-09T08:21:18Z
saved-at-sha: 5c15e04
saved-at-branch: claude/confident-planck-tnbkf1
saved-from-cwd: /home/user/CapLife-AI
---

- **Pick up:** narrow the built-in model's 80% remaining-life range honestly. The user saw CAP-01 in
  `package/practice/all_six` (24,090 h old, 11.3% capacitance lost) get a range of 37,483–55,961 h and found a
  19k-h span unacceptable. They asked to fix it *after* this save, so propose a plan and get their go-ahead before
  retraining. Retraining costs about 4 h.
- **Likely sources of the width:**
  - curve-shape uncertainty: `c_shape` U(0.45, 1.8) in `caplife/six_sim.py` `_traits`, backed by real data
    (ES14/PoFINN about √t, EOS-2 about 1.7);
  - which limit ends the life;
  - reading noise;
  - calibration: Mondrian conformal by stage in `caplife/six_rul.py`.

  Options already offered to the user:
  - learn each capacitor's own curve shape from its readings;
  - check whether the c_shape range is wider than real data justifies;
  - weight the parameter closest to its limit.
- **Measure before and after:**
  - `package/tools/eval_widths.py` (now 2.2×, 1.7×, 1.3×, 1.14×, 1.12× at 10/20/40/70/90% of life; coverage 72–80%);
  - `package/tools/real_check.py` (PoFINN 29% error and 64% coverage is the gain to keep);
  - the three practice files.

  Coverage must stay about 80%: never narrow it just on paper.
- **Read first:** `.claude/handoff/package/README.md`, the model section of `README.md`,
  `artifacts/six_rul/metadata.json`, and merged PRs Vegeta-dbz777/CapLife-AI#146 and #147.
- **Settled, don't relitigate:**
  - Life comes from chemistry (series, fill, seal, own traits); the rated life is only a starting guess.
  - No datasheet weighting in the what-if.
  - The spread is equal by ratio.
- **Constraints:**
  - Commit or push to `claude/confident-planck-tnbkf1` only with the user's approval, and open a PR only when
    asked. Backups to `claude/confident-planck-tnbkf1-wip` are pre-approved.
  - Never commit `signed_in_app.py`, `preview.db` or `.streamlit/secrets.toml`.
  - No model names in commits or PRs.
  - GitHub through `gh api` REST only.
  - Never edit `caplife/*.py` during a full pytest run: the app reloads changed modules mid-run, and the
    failures are spurious.
  - Long jobs: use `setsid nohup` with a `send_later` fallback, because the container restarts.
- **Talking to the user:** use plain language with tables and concrete numbers; they're a hands-on engineer.
