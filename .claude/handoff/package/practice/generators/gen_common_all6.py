"""Shared pieces for the practice sets: capacitors that age by the simulator's physics-first law.

Wear-out: Arrhenius on the core temperature (0.72 eV: about 2x per 10 °C), a further 2x per 3 °C of ambient above
the part's rated temperature, (V/V_rated)^2. Each capacitor's life comes from its chemistry, as in the simulator the
built-in model learned from: its part series ages faster or slower than its datasheet rated life (one factor shared
by every capacitor of that series, 80% of series within 1.45x either way), its electrolyte fill and seal leak vary,
and it ends at whichever limit its own drift reaches first. Gas generation follows the same Arrhenius factor (times
V/V_rated). On top, each capacitor has an age limit drawn like the app's (median 15 years, 80% within 14-16): it is
retired (end of life by age) if it reaches that before any parameter limit. Core = ambient plus 5 K of ripple
heating at rated ripple. End of life at the app's default limits.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/user/CapLife-AI")
from caplife import arrhenius, six_sim  # noqa: E402
from caplife.six_sim import end_of_life_causes, ripple_heating  # noqa: E402

HEATING_K = 5.0
SERIES = {}  # each part series' own aging speed against its rating, drawn once
EA_WEAR = arrhenius.DEFAULT_EA_WEAR_EV


def thermal(ambient, voltage_ratio, ripple_ratio, hz, rated_t):
    """Core temperature and thermal wear-out speed (no rated life)."""
    core = ambient + float(ripple_heating(ripple_ratio, hz, HEATING_K))
    return core, float(arrhenius.wear_acceleration(core, EA_WEAR, ambient, rated_t) * arrhenius.voltage_factor(voltage_ratio))


def device(rng, part, ambient, voltage, ripple, hz, rated_t, change=None):
    """One capacitor of a series. ``part`` holds rated_V, rated_ripple, C, esr, leak and the series' datasheet rated
    life ``life`` (h at the rated temperature). ``change`` = (at_h, {ambient/voltage/ripple}) switches conditions."""
    vr, rr = voltage / part["rated_V"], ripple / part["rated_ripple"]
    core, acc = thermal(ambient, vr, rr, hz, rated_t)
    traits = dict(capacitance_uF=part["C"] * rng.normal(1, 0.03), esr_ohm=part["esr"] * rng.normal(1, 0.05),
                  leakage_uA=part["leak"] * rng.lognormal(0, 0.2), c_shape=part.get("c_shape", rng.uniform(0.45, 1.8)),
                  c_rate=rng.lognormal(0, 0.25), esr_gain=part.get("esr_gain", 1.0) * rng.lognormal(-0.3, 0.3),
                  leak_gain=rng.lognormal(0, 0.35), h2_efficiency=six_sim.H2_EFFICIENCY * part.get("h2_scale", 1.0) * rng.lognormal(0, 0.6),
                  retained_fraction=rng.uniform(0.3, 0.7), headspace_mL=rng.uniform(1.5, 3.0),
                  expansion_um_per_kPa=rng.uniform(0.25, 0.45), ea_wear_ev=EA_WEAR)
    # Its chemistry: the series' own aging speed (shared by the series), its electrolyte fill and seal.
    key = id(part)
    if key not in SERIES:
        SERIES[key] = float(np.exp(rng.normal(0.0, six_sim.SERIES_SPREAD)))
    series_life = part["life"] * SERIES[key]
    tau_rated = six_sim.dry_out_tau(series_life, EA_WEAR, float(np.exp(rng.normal(0.0, six_sim.FILL_SPREAD))),
                                    float(np.exp(rng.normal(0.0, six_sim.SEAL_SPREAD))), rated_t)
    tau = six_sim._tau(acc, tau_rated)
    dev = dict(ambient_C=ambient, core_C=core, voltage_ratio=vr, ripple_ratio=rr, ripple_Hz=hz,
               rated_V=part["rated_V"], rated_ripple_A=part["rated_ripple"], rated_life_h=part["life"],
               series_life_h=series_life, series_factor=SERIES[key],
               tau_h=tau, change_h=np.inf, ambient2_C=ambient, core2_C=core, voltage2_ratio=vr, ripple2_ratio=rr,
               tau2_h=tau, rated_temp_c=rated_t,
               age_limit_h=arrhenius.LIFE_LIMIT_MEDIAN_H * rng.lognormal(0, arrhenius.LIFE_LIMIT_SPREAD),
               rated_T=rated_t, **traits)
    if change:
        at, new = change
        a2 = new.get("ambient", ambient)
        vr2 = new.get("voltage", voltage) / part["rated_V"]
        rr2 = new.get("ripple", ripple) / part["rated_ripple"]
        core2, acc2 = thermal(a2, vr2, rr2, hz, rated_t)
        dev.update(change_h=at, ambient2_C=a2, core2_C=core2, voltage2_ratio=vr2, ripple2_ratio=rr2,
                   tau2_h=six_sim._tau(acc2, tau_rated))
    return dev


def true_end(dev):
    """Age at which the first default limit is reached, and which parameter(s); or the capacitor's age limit, with
    cause "age limit", if that comes first."""
    horizon = 15 * max(dev["tau_h"], dev["tau2_h"])
    fine = np.linspace(0, horizon, 80000)
    truth = six_sim._state(dev, fine)
    base = {k: v[0] for k, v in truth.items()}
    i = next(i for i in range(1, len(fine)) if end_of_life_causes(base, {k: v[i] for k, v in truth.items()}))
    if fine[i] > dev["age_limit_h"]:
        return float(dev["age_limit_h"]), "age limit", fine, truth
    return float(fine[i]), ", ".join(end_of_life_causes(base, {k: v[i] for k, v in truth.items()})), fine, truth


NOISE = {"Capacitance_uF": 0.003, "ESR_ohm": 0.015, "Leakage_uA": 0.03, "H2_Generated_mL_STP": 0.02}


def readings(rng, dev, fine, truth, times, measured, cap_id, noise_scale=1.0):
    """Rows of measured parameters and the conditions in effect, at the given inspection ages."""
    times = np.asarray(times, dtype=float)
    state = {k: np.interp(times, fine, v) for k, v in truth.items()}
    cond = six_sim.conditions_at(dev, times)
    rows = []
    for i, t in enumerate(times):
        row = {"Cap_ID": cap_id, "Hours": int(round(t))}
        for name in six_sim.SIGNALS:
            if name not in measured:
                continue
            v = float(state[name][i])
            if name in NOISE:
                v *= 1 + rng.normal(0, NOISE[name] * noise_scale)
            elif name == "Case_Expansion_um":
                v += rng.normal(0, six_sim.EXPANSION_NOISE_UM * noise_scale)
            else:
                v += rng.normal(0, 0.4)
            if i == 0 and name in ("Case_Expansion_um", "H2_Generated_mL_STP"):
                v = 0.0
            row[name] = v
        row.update(Ambient_C=round(float(cond["Ambient_C"][i]) + rng.normal(0, 0.5), 1),
                   Core_C=round(float(cond["Core_C"][i]) + rng.normal(0, 0.5), 1),
                   Voltage_V=round(float(cond["Voltage_V"][i]), 1), Rated_V=dev["rated_V"],
                   Ripple_A=round(float(cond["Ripple_A"][i]), 2), Rated_Ripple_A=dev["rated_ripple_A"],
                   Ripple_Hz=dev["ripple_Hz"], Rated_Temp_C=dev["rated_T"], Rated_Life_h=dev["rated_life_h"])
        rows.append(row)
    if "H2_Generated_mL_STP" in measured:  # cumulative: never falls
        best = 0.0
        for row in rows:
            best = max(best, max(row["H2_Generated_mL_STP"], 0.0))
            row["H2_Generated_mL_STP"] = best
    return rows


ROUND = {"Capacitance_uF": 1, "ESR_ohm": 4, "Leakage_uA": 2, "Case_Expansion_um": 1, "H2_Generated_mL_STP": 4,
         "Pressure_Abs_kPa": 2}
