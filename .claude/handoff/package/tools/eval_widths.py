"""80% range width (high / low end-of-life age and high / low remaining life) and coverage by how much of the life
has passed, on fresh simulated capacitors (new simulator), truth capped by an age limit drawn like the app's.

Usage: PYTHONPATH=. python eval_widths.py MODEL_DIR [n] [seed]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from caplife import arrhenius, six_sim
from caplife.six_rul import SixRULModel, SIGNALS, capacitor_limits

model = SixRULModel(Path(sys.argv[1]))
n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 9090)
THREE = ("Capacitance_uF", "ESR_ohm", "Leakage_uA")
rows = []
for i in range(n):
    frame, meta = six_sim.simulate_device(rng, f"E{i}")
    end = min(meta["eol_h"], arrhenius.LIFE_LIMIT_MEDIAN_H * rng.lognormal(0, arrhenius.LIFE_LIMIT_SPREAD))
    for share in (0.05, 0.1, 0.2, 0.4, 0.7, 0.9):
        r = frame[frame.Hours <= share * end].reset_index(drop=True)
        if len(r) < 3:
            continue
        age = float(r.Hours.iloc[-1])
        true = end - age
        for signals in ("six", "three"):
            for life in (True, False):
                cols = ["Cap_ID", "Hours", *(SIGNALS if signals == "six" else THREE), *six_sim.CONDITION_COLUMNS]
                if not life:
                    cols.remove("Rated_Life_h")
                a = model.assess(r[cols], SIGNALS if signals == "six" else THREE, capacitor_limits(meta)).iloc[-1]
                if pd.isna(a.get("RUL_median_h")) or a.End_of_life_reached:
                    continue
                rows.append(dict(share=share, signals=signals, rated_life=life, readings=len(r),
                                 rul_ratio=a.RUL_high_h / max(a.RUL_low_h, 1),
                                 eol_ratio=(age + a.RUL_high_h) / (age + a.RUL_low_h),
                                 inside=a.RUL_low_h <= true <= a.RUL_high_h,
                                 err=abs(a.RUL_median_h - true) / true,
                                 early=true < a.RUL_median_h))
d = pd.DataFrame(rows)
out = Path(sys.argv[1]) / "eval_widths.csv"
d.to_csv(out, index=False)
pd.set_option("display.width", 200)
print(d.groupby(["signals", "rated_life", "share"]).agg(
    n=("inside", "size"), readings=("readings", "median"), eol_high_over_low=("eol_ratio", "median"),
    rul_high_over_low=("rul_ratio", "median"), inside=("inside", "mean"), median_error=("err", "median"),
    true_before_median=("early", "mean")).round(3).to_string())
