import sys, numpy as np
from caplife.six_sim import simulate_fleet
m, meta = simulate_fleet(int(sys.argv[1]), seed=int(sys.argv[2]))
first = meta["eol_cause"].str.split(", ").str[0]
print(first.value_counts(normalize=True).round(3).to_dict())
gas = first.isin(["H2", "pressure", "expansion"]).mean()
print("gas share", round(float(gas), 3), "readings/cap", round(len(m) / len(meta), 1))
print("eol h pcts", np.round(np.percentile(meta["eol_h"], [1, 10, 50, 90, 99])))
