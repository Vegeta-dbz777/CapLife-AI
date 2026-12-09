"""Same 10 practice capacitors; CAP-01/03/06 also get gas readings from a separate random stream,
so every other draw (and so every capacitor) stays identical. Usage: run_variant.py EXTRA OUT TRUTH"""
import sys, runpy
import numpy as np
sys.path.insert(0, sys.argv[4])
import gen_common
EXTRA = {"expansion": ["Case_Expansion_um"],
         "all_gas": ["Case_Expansion_um", "H2_Generated_mL_STP", "Pressure_Abs_kPa"]}[sys.argv[1]]
TARGETS = {"CAP-01": 1, "CAP-03": 3, "CAP-06": 6}
orig = gen_common.readings
def readings(rng, dev, fine, truth, times, measured, cap_id, noise_scale=1.0):
    rows = orig(rng, dev, fine, truth, times, measured, cap_id, noise_scale)
    if cap_id in TARGETS:
        extra = orig(np.random.default_rng(1000 + TARGETS[cap_id]), dev, fine, truth, times, EXTRA, cap_id, noise_scale)
        for r, e in zip(rows, extra):
            r.update({k: e[k] for k in EXTRA})
    return rows
gen_common.readings = readings
sys.argv = [sys.argv[5], sys.argv[2], sys.argv[3]]
runpy.run_path(sys.argv[0], run_name="__main__")
