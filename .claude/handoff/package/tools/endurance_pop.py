"""Endurance-test lives of simulated capacitors (the real _device, conditions forced to the datasheet test).

Prints the unit-only median ratio (life / series life) to set UNIT_MEDIAN_CENTRING, and the population shape."""
import sys, math, collections
from multiprocessing import Pool
import numpy as np
from caplife import six_sim as s, arrhenius

def life_on_test(seed):
    rng = np.random.default_rng(seed)
    d = s._device(rng)
    core = s.RATED_TEMP_C + s.SIMULATED_RIPPLE_HEATING_K
    acc = float(arrhenius.wear_acceleration(core, d["ea_wear_ev"], s.RATED_TEMP_C, s.RATED_TEMP_C))
    d.update(change_h=np.inf, rated_temp_c=s.RATED_TEMP_C, ripple_Hz=120.0)
    for sfx in ("", "2"):
        d.update({f"ambient{sfx}_C": s.RATED_TEMP_C, f"core{sfx}_C": core, f"voltage{sfx}_ratio": 1.0,
                  f"ripple{sfx}_ratio": 1.0})
    d["tau_h"] = d["tau2_h"] = d["tau_rated_h"] / acc
    hours = np.linspace(0, 6 * d["series_life_h"], 12001)
    truth = s._state(d, hours)
    base = {k: v[0] for k, v in truth.items()}
    ends = [s.end_of_life_causes(base, {k: v[i] for k, v in truth.items()}) for i in (len(hours) - 1,)]
    if not ends[0]:
        return math.inf, math.inf, None
    lo, hi = 0, len(hours) - 1  # bisection on monotone indicators
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if s.end_of_life_causes(base, {k: v[mid] for k, v in truth.items()}):
            hi = mid
        else:
            lo = mid
    cause = s.end_of_life_causes(base, {k: v[hi] for k, v in truth.items()})[0]
    return hours[hi] / d["rated_life_h"], hours[hi] / d["series_life_h"], cause

if __name__ == "__main__":
    n = int(sys.argv[1])
    with Pool(4) as pool:
        out = pool.map(life_on_test, range(n), chunksize=50)
    total = np.array([o[0] for o in out]); unit = np.array([o[1] for o in out])
    causes = collections.Counter(o[2] for o in out)
    for name, v in (("population (life / rated)", total), ("unit (life / series life)", unit)):
        p = np.percentile(v, [1, 10, 25, 50, 75, 90, 99])
        print(f"{name}: {np.round(p, 3)}  80% factor {math.sqrt(p[5] / p[1]):.3f}  before 1: {np.mean(v < 1):.3f}")
    print("unit median", round(float(np.median(unit)), 4), dict(causes))
