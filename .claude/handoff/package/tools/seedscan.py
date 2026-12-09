import sys
from caplife.six_rul import SixRULModel
from caplife.six_sim import simulate_fleet, CONDITION_COLUMNS
from caplife import operating_conditions as conditions, arrhenius
from pathlib import Path
model = SixRULModel(Path("artifacts/six_rul"))
for n, seed in [(12, s) for s in range(41, 61)]:
    m, _ = simulate_fleet(n, seed=seed); ok = 0
    for _, r in m.groupby("Cap_ID"):
        r = r.iloc[:8].reset_index(drop=True); held = conditions.latest(r)
        if not 60 <= held["Ambient_C"] <= 90: continue
        r = r.assign(**{c: held[c] for c in CONDITION_COLUMNS if c in r})
        b = model.assess(r, cap=False).iloc[-1]
        if b["Hours"] + b["RUL_high_h"] < arrhenius.LIFE_LIMIT_H[0]: ok += 1
    print(n, seed, ok, flush=True)
