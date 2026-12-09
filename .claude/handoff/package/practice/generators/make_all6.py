"""Realistic practice file: 10 capacitors, all six parameters measured, every rating and operating condition logged.

Usage: python3 make_all6.py OUT.csv ANSWERS.csv [seed]
"""
import sys

import numpy as np
import pandas as pd

from gen_common_all6 import ROUND, device, readings, true_end

rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 11)
# Typical datasheet values. ESR at the operating ripple frequency; leakage is the in-service value (far below the
# datasheet maximum). h2_scale keeps hydrogen per hour at the simulator's level whatever the leakage magnitude.
def part(**k):
    k["h2_scale"] = 8.0 / k["leak"]
    return k
BULK_450 = part(rated_V=450.0, rated_ripple=2.4, C=680.0, esr=0.22, leak=120.0, life=5000.0)
LOW_ESR_63 = part(rated_V=63.0, rated_ripple=2.3, C=1000.0, esr=0.028, leak=35.0, life=10000.0)
GENERAL_35 = part(rated_V=35.0, rated_ripple=1.05, C=470.0, esr=0.11, leak=12.0, life=2000.0)
HOT_160 = part(rated_V=160.0, rated_ripple=1.3, C=220.0, esr=0.35, leak=25.0, life=3000.0)
LOW_ESR_25 = part(rated_V=25.0, rated_ripple=2.9, C=2200.0, esr=0.018, leak=30.0, life=8000.0)
ALL6 = ("Capacitance_uF", "ESR_ohm", "Leakage_uA", "Case_Expansion_um", "H2_Generated_mL_STP", "Pressure_Abs_kPa")
Q, M = 2190, 730  # quarterly, monthly (h)

# id, where, part, rated °C, ambient, voltage, ripple A, Hz, measured, interval h, watched h, extras
UNITS = [
    ("CAP-01", "Industrial PSU bulk capacitor", BULK_450, 105, 70, 400, 1.9, 120, ALL6, Q, 3 * 8760, {}),
    ("CAP-02", "Motor drive DC link, hot enclosure", BULK_450, 105, 82, 420, 2.1, 360, ALL6, M, 2 * 8760, {}),
    ("CAP-03", "48 V telecom rectifier output", LOW_ESR_63, 105, 60, 54, 1.8, 100000, ALL6, Q, 4 * 8760, {}),
    ("CAP-04", "LED driver output", GENERAL_35, 105, 78, 28, 0.85, 65000, ALL6, M, 2 * 8760, {}),
    ("CAP-05", "Solar inverter DC link, fan failed after 2 years", BULK_450, 105, 55, 380, 2.0, 10000, ALL6, M,
     3 * 8760, {"change": (2 * 8760, {"ambient": 72})}),
    ("CAP-06", "125 °C part, engine-bay inverter", HOT_160, 125, 100, 140, 1.0, 20000, ALL6, 500, 8760, {}),
    ("CAP-07", "PLC supply, cabinet fan failed after 18 months", LOW_ESR_25, 105, 45, 20, 2.0, 65000, ALL6, Q,
     3 * 8760, {"change": (13140, {"ambient": 80})}),
    ("CAP-08", "Cheap 2,000 h part near rated voltage", GENERAL_35, 105, 85, 33, 1.0, 100, ALL6, M, 3 * 8760, {}),
    ("CAP-09", "Reliability lab endurance test at rated conditions", LOW_ESR_25, 105, 105, 25, 2.9, 100000, ALL6,
     250, 12000, {}),
    ("CAP-10", "Air-conditioned control cabinet", BULK_450, 105, 35, 330, 1.0, 120, ALL6, Q, 4 * 8760, {}),
]

rows, truth = [], []
for cap, where, part, rated, amb, volt, rip, hz, measured, step, watch, extra in UNITS:
    dev = device(rng, part, amb, volt, rip, hz, rated, change=extra.get("change"))
    eol, cause, fine, state = true_end(dev)
    end = min(watch, eol)
    times = np.arange(0, end, step, dtype=float)
    if eol <= watch:  # the inspection that found it past its limit
        times = np.append(times, times[-1] + step) if times[-1] + step <= eol + step else times
        times = times[times <= np.ceil(eol / step) * step]
        if times[-1] < eol:
            times = np.append(times, np.ceil(eol / step) * step)
    if "change" in extra and extra["change"][0] < times[-1]:
        at = extra["change"][0]
        times = np.array(sorted({*times[np.abs(times - at) >= step / 3], at}))
    rs = readings(rng, dev, fine, state, times, measured, cap)
    rows += rs
    last = rs[-1]["Hours"]
    failed = eol <= last
    truth.append(dict(Cap_ID=cap, Where=where, Rated=f"{rated} °C / {part['life']:,.0f} h", Series_factor=round(dev["series_factor"], 2), Ambient_C=amb,
                      Measured=len(measured), Readings=len(rs), Last_reading_h=last,
                      Status="failed" if failed else "running", True_end_h=round(eol),
                      True_end_years=round(eol / 8760, 1), Cause=cause,
                      True_remaining_h=0 if failed else round(eol - last)))

cols = ["Cap_ID", "Hours", "Capacitance_uF", "ESR_ohm", "Leakage_uA", "Case_Expansion_um", "H2_Generated_mL_STP", "Pressure_Abs_kPa", "Ambient_C", "Core_C",
        "Voltage_V", "Rated_V", "Ripple_A", "Rated_Ripple_A", "Ripple_Hz", "Rated_Temp_C", "Rated_Life_h"]
pd.DataFrame(rows).reindex(columns=cols).round(ROUND).to_csv(sys.argv[1], index=False)
t = pd.DataFrame(truth)
t.to_csv(sys.argv[2], index=False)
pd.set_option("display.width", 250)
print(t.drop(columns="Where").to_string(index=False))
