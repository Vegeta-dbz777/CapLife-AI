"""Practice file: 10 field capacitors in different equipment, real part series, realistic service intervals.

Usage: python3 make_practice10.py OUT.csv TRUTH.csv [seed]
"""
import sys

import numpy as np
import pandas as pd

from gen_common import ROUND, device, readings, true_end

rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 11)
# Series: rated V, rated ripple A, C µF, ESR ohm, leakage µA, rated life h (at the rated temperature).
BULK_450 = dict(rated_V=450.0, rated_ripple=2.6, C=680.0, esr=0.12, leak=25.0, life=5000.0)
LOW_ESR_63 = dict(rated_V=63.0, rated_ripple=2.5, C=1000.0, esr=0.03, leak=30.0, life=10000.0)
GENERAL_35 = dict(rated_V=35.0, rated_ripple=1.2, C=470.0, esr=0.08, leak=8.0, life=2000.0)
HOT_400 = dict(rated_V=400.0, rated_ripple=1.8, C=330.0, esr=0.25, leak=15.0, life=3000.0)
OUT_25 = dict(rated_V=25.0, rated_ripple=2.8, C=2200.0, esr=0.025, leak=20.0, life=8000.0)
THREE = ("Capacitance_uF", "ESR_ohm", "Leakage_uA")
TWO = ("Capacitance_uF", "ESR_ohm")
FOUR = ("Capacitance_uF", "ESR_ohm", "Leakage_uA", "Case_Expansion_um")
Q, M = 2190, 730  # quarterly, monthly (h)

# id, where, part, rated °C, ambient, voltage, ripple A, Hz, measured, interval h, watched h, extras
UNITS = [
    ("CAP-01", "Industrial PSU bulk capacitor", BULK_450, 105, 75, 400, 2.0, 120, THREE, Q, 3 * 8760, {}),
    ("CAP-02", "Motor drive DC link, hot enclosure", BULK_450, 105, 85, 420, 2.2, 120, THREE, M, 2 * 8760, {}),
    ("CAP-03", "48 V telecom rectifier output", LOW_ESR_63, 105, 65, 54, 2.0, 100000, THREE, Q, 4 * 8760, {}),
    ("CAP-04", "LED driver output, datasheet unknown", GENERAL_35, 105, 75, 28, 0.9, 50000, TWO, M, 2 * 8760,
     {"no_rated_life": True}),
    ("CAP-05", "Solar inverter, core temperature logged", BULK_450, 105, 60, 380, 2.0, 10000, THREE, M, 3 * 8760,
     {"core": True}),
    ("CAP-06", "125 °C part, engine-bay inverter", HOT_400, 125, 105, 360, 1.4, 20000, THREE, 500, 8760, {}),
    ("CAP-07", "PLC supply, cabinet fan failed after 18 months", OUT_25, 105, 50, 20, 2.0, 65000, THREE, Q,
     3 * 8760, {"change": (13140, {"ambient": 85})}),
    ("CAP-08", "Cheap 2,000 h part near rated voltage", GENERAL_35, 105, 85, 33, 1.0, 100, THREE, M, 3 * 8760, {}),
    ("CAP-09", "Reliability lab, case bulge measured", OUT_25, 105, 100, 25, 2.5, 100000, FOUR, 250, 6000,
     {"core": True}),
    ("CAP-10", "Air-conditioned control cabinet", BULK_450, 105, 40, 330, 1.0, 120, THREE, Q, 4 * 8760, {}),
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
    for r in rs:
        if not extra.get("core"):
            r["Core_C"] = np.nan
        if extra.get("no_rated_life"):
            r["Rated_Life_h"] = np.nan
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
