"""Physics-inspired simulator of six-indicator aluminum electrolytic capacitor aging.

This generates *training data for a demonstration model*. The relations follow
mechanisms described in the AEC literature, but every coefficient is chosen for
illustration and none is calibrated against a real capacitor series:

- Temperature acts through the Arrhenius equation, AF = exp(Ea / k_B (1/T_ref - 1/T))
  with T in kelvin (``caplife.arrhenius``), and each process has its own activation
  energy, drawn per capacitor:
  * wear-out (electrolyte loss and the oxide degradation with it) lowers capacitance
    and raises ESR and leakage current; it runs at the Arrhenius factor relative to a
    105 °C core (Ea 0.6-0.85 eV, about 2x per 10 °C) times (V / V_rated)^2, at a speed set by
    the capacitor's chemistry (its series' life, electrolyte fill and seal; see below);
  * gas: the leakage current generates hydrogen, and so internal pressure and case
    expansion, at a rate that follows the same Arrhenius factor as wear-out (and the voltage
    ratio), so a temperature change scales both ways life ends alike.
  The app caps total life at about 15 years on top (``arrhenius.LIFE_LIMIT_H``); the simulated
  capacitors carry no cap, so the networks learn the Arrhenius law alone.
  Inspections are made at 25 °C, so readings carry no temperature effect of their own.
  Ripple current heats the core by about 5 K at the rated ripple current; at higher
  operating frequencies ESR is lower, so the same current heats less (up to 1.4 times
  the rated current for the same heating at 10 kHz and above).
- Each capacitor's life comes from its own chemistry, not from its datasheet. The rated
  life only says where its series lives on average: on the datasheet endurance test
  (rated temperature, rated voltage and rated ripple current) the median capacitor of the
  median series reaches end of life at its rated life, and three physical sources of
  variation move each capacitor's life from there (``SERIES_SPREAD``, ``FILL_SPREAD``,
  ``SEAL_SPREAD``):
  * the series: how fast its chemistry (electrolyte, oxide, seal design) ages compared
    with what the maker rated it for, so a whole series can sit early or late;
  * electrolyte dry-out, the main wear-out mechanism, takes the electrolyte the
    capacitor was filled with over the rate its seal lets vapour escape, and both vary
    from capacitor to capacitor;
  * each capacitor's own drift traits (how fast capacitance, ESR and leakage move as it
    dries out, how much gas it makes): it ends at whichever limit it reaches first.
  So capacitors fail early or late around their rated life as these combine (for a
  5,000 h part on the endurance test, 80% between about 3,200 and 7,500 h; about half
  before 5,000 h), and the spread is equal by ratio, as the multiplying physics makes it.
- Each capacitor has its own rated voltage, rated ripple current, operating
  frequency, ambient temperature, applied voltage and ripple current, and half
  of the capacitors move to new operating conditions part-way through life, at
  an inspection that records them. Every inspection records the conditions in
  effect from then on.
- Wear-out lowers capacitance and raises ESR and the leakage current.
- A fraction of the operating leakage current electrolyses water and generates
  hydrogen (Faraday's law: 0.116 mL of H₂ at STP per ampere-second).
- Retained hydrogen raises the absolute internal pressure in a fixed headspace,
  and the pressure rise bulges the case.

End of life is the first of six limits, one per indicator: capacitance loss of
20%, ESR at twice its initial value, leakage at five times its initial value,
case expansion of 52 µm, 6 mL of generated hydrogen, or internal pressure
reaching the vent pressure. The first two are common criteria in the AEC
literature; the others are illustrative. The expansion and hydrogen limits are
the levels at which a typical simulated capacitor reaches the vent pressure, so
a stiff-cased or gas-retaining capacitor can still vent first.
"""
from __future__ import annotations

import functools
import math

import numpy as np
import pandas as pd

from caplife import arrhenius

SIGNALS = ("Capacitance_uF", "ESR_ohm", "Leakage_uA", "Case_Expansion_um",
           "H2_Generated_mL_STP", "Pressure_Abs_kPa")
EOL_LIMITS = {
    "capacitance_loss_pct": 20.0,
    "esr_ratio": 2.0,
    "leakage_ratio": 5.0,
    "pressure_abs_kpa": 250.0,
    "expansion_um": 52.0,  # bulge of the case relative to the first reading
    "h2_ml": 6.0,  # cumulative hydrogen generated, at 0 °C and 1 atm
}
# Users can set their own limit for each indicator (a capacitor series' own tolerance). The model is
# trained on limits drawn from these ranges, so it can predict the time to any limit inside them.
LIMIT_RANGES = {
    "capacitance_loss_pct": (5.0, 40.0),
    "esr_ratio": (1.2, 4.0),
    "leakage_ratio": (1.5, 10.0),
    "expansion_um": (10.0, 100.0),
    "h2_ml": (1.0, 12.0),
    "pressure_abs_kpa": (130.0, 350.0),
}
DEFAULT_LIMIT_SHARE = 0.3  # share of training capacitors that keep the default limits


def random_limits(rng: np.random.Generator) -> dict:
    """The default limits, or each limit drawn log-uniformly from its range (pressure: its rise)."""
    if rng.random() < DEFAULT_LIMIT_SHARE:
        return dict(EOL_LIMITS)
    limits = {}
    for key, (low, high) in LIMIT_RANGES.items():
        if key in ("esr_ratio", "leakage_ratio"):  # the allowed rise is what varies by orders of magnitude
            limits[key] = 1 + float(np.exp(rng.uniform(np.log(low - 1), np.log(high - 1))))
        elif key == "pressure_abs_kpa":
            rise = np.exp(rng.uniform(np.log(low - ATMOSPHERE_KPA), np.log(high - ATMOSPHERE_KPA)))
            limits[key] = ATMOSPHERE_KPA + float(rise)
        else:
            limits[key] = float(np.exp(rng.uniform(np.log(low), np.log(high))))
    return limits
ATMOSPHERE_KPA = 101.325
FARADAY_ML_PER_AS = 0.116  # mL of H2 at 0 °C and 1 atm per ampere-second
MEASUREMENT_TEMP_K = 298.15
H2_EFFICIENCY = 0.004  # median fraction of leakage charge that generates H2 (about 1 in 9 capacitors end by gas)
EXPANSION_NOISE_UM = 0.25  # standard deviation of a precise laser displacement measurement
# Inspections over a capacitor's life (before jitter), evenly between these, or evenly by ratio.
INSPECTIONS_PER_LIFE = (12.0, 40.0)
INSPECTIONS_BY_RATIO = False
NOISE = {"Capacitance_uF": 0.003, "ESR_ohm": 0.015, "Leakage_uA": 0.03, "H2_Generated_mL_STP": 0.02}


CONDITION_COLUMNS = ("Ambient_C", "Core_C", "Voltage_V", "Rated_V", "Ripple_A", "Rated_Ripple_A", "Ripple_Hz",
                     "Rated_Temp_C", "Rated_Life_h")
# Datasheet rated lives of the simulated series (h at 105 °C, rated voltage and rated ripple current).
RATED_LIVES_H = (1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0, 8000.0, 10000.0, 12000.0, 15000.0)
# Each capacitor's life comes from its chemistry (see the module notes). Log-space standard deviations of the three
# physical sources of variation, each lognormal and centred on the rating, so a capacitor is as likely to fail early
# as late by a given factor:
# - a series' aging speed against what it was rated for (80% of series within 1.45x either way of their rating);
SERIES_SPREAD = 0.29
# - the electrolyte a capacitor is filled with (a few percent of filling tolerance);
FILL_SPREAD = 0.03
# - the rate its seal lets electrolyte vapour escape (rubber and crimp from capacitor to capacitor).
SEAL_SPREAD = 0.08
# The typical capacitor of a series: the median of each drift trait (``_traits``).
NOMINAL_TRAITS = {"capacitance_uF": 1000.0, "esr_ohm": 0.08, "leakage_uA": 8.0, "c_shape": 1.125, "c_rate": 1.0,
                  "esr_gain": float(np.exp(-0.3)), "leak_gain": 1.0, "h2_efficiency": H2_EFFICIENCY,
                  "retained_fraction": 0.5, "headspace_mL": 2.25, "expansion_um_per_kPa": 0.35}
# A capacitor ends at the first of its limits, so with the dry-out speed of the typical capacitor the median one
# ends sooner than it does (about 0.9 times): dry-out runs this much slower so that the median capacitor of a
# series reaches end of life at the series' life on the endurance test (measured over 20,000 capacitors).
UNIT_MEDIAN_CENTRING = 1.114
# Gas generation at a 105 °C core relative to the 25 °C leakage current (the leakage current's own temperature law).
GAS_AT_105 = float(arrhenius.leakage_factor(arrhenius.WEAR_REFERENCE_C))
RATED_VOLTAGES = (16.0, 25.0, 35.0, 50.0, 63.0, 100.0, 160.0, 250.0, 400.0, 450.0)
RATED_TEMP_C = arrhenius.DEFAULT_RATED_TEMP_C  # used where a capacitor's rated temperature is not given
CHANGE_SHARE = 0.5  # share of capacitors whose operating conditions change part-way through life


def frequency_multiplier(hz):
    """Allowed ripple current relative to the rated (120 Hz) value: 1 at 120 Hz, 1.4 from 10 kHz."""
    return 1 + 0.4 * np.clip(np.log10(np.asarray(hz, dtype=float) / 120) / 2, 0, 1)


# Core heating at the rated ripple current (120 Hz). Ripple current heats the core through the ESR (P = I² ESR,
# ΔT = P R_th), so the rise grows with the square of the current. A datasheet's rated ripple current is the current
# that heats the core by a stated amount, typically about 5 K for 105 °C capacitors, the default (also for the
# simulated training capacitors, whose histories record the core temperature).
DEFAULT_RIPPLE_HEATING_K = 5.0
SIMULATED_RIPPLE_HEATING_K = DEFAULT_RIPPLE_HEATING_K
RIPPLE_HEATING_RANGE_K = (0.0, 20.0)
HEATING_KEY = "ripple_heating_k"  # travels with a capacitor's end-of-life limits, like its activation energies


def ripple_heating(ripple_ratio, hz, heating_k=SIMULATED_RIPPLE_HEATING_K):
    """Core temperature rise (K) from ripple current: ``heating_k`` at the rated ripple current at 120 Hz, scaling with
    the square of ripple over rated ripple current, and less at higher frequencies (where more ripple is allowed)."""
    return heating_k * (np.asarray(ripple_ratio, dtype=float) / frequency_multiplier(hz)) ** 2


def operating_stress(ambient_c, voltage_ratio, ripple_ratio, hz, ea_ev=arrhenius.DEFAULT_EA_WEAR_EV):
    """Core temperature and thermal wear-out speed (Arrhenius times the voltage factor, 1 at a 105 °C core and
    rated voltage; the simulated capacitors are rated 105 °C and run at ambients up to it). The rated life comes on
    top (``_device``)."""
    core = np.asarray(ambient_c, dtype=float) + ripple_heating(ripple_ratio, hz)
    return core, (arrhenius.wear_acceleration(core, ea_ev, ambient_c, RATED_TEMP_C)
                  * arrhenius.voltage_factor(voltage_ratio))


def _tau(acceleration: float, tau_rated: float) -> float:
    """Hours for the electrolyte-loss coordinate to reach 1 at ``acceleration`` (``tau_rated`` at a 105 °C core)."""
    return tau_rated / acceleration


def _operating(rng: np.random.Generator) -> tuple[float, float, float]:
    """Ambient temperature, applied/rated voltage and ripple/rated ripple current."""
    return rng.uniform(40, 105), rng.uniform(0.5, 1.0), rng.uniform(0.2, 1.3)


def _traits(rng: np.random.Generator) -> dict:
    """A capacitor's own starting values and drift shapes (which parameter ages fastest, how much gas it makes)."""
    return {
        "capacitance_uF": 1000 * rng.normal(1, 0.05),
        "esr_ohm": 0.08 * rng.normal(1, 0.08),
        "leakage_uA": 8 * rng.lognormal(0, 0.2),
        # Capacitance loss grows as (dry-out)^c_shape: below 1 it slows down over time, as diffusion-limited
        # electrolyte loss does (about the square root of time in the NASA ES14 and PoFINN aging data); above 1 it
        # speeds up (about 1.7 in NASA EOS-2). The shape moves the path, not when the 20% default limit is reached.
        "c_shape": rng.uniform(0.45, 1.8),
        "c_rate": rng.lognormal(0, 0.25),
        "esr_gain": rng.lognormal(-0.3, 0.3),
        "leak_gain": rng.lognormal(0, 0.35),
        "h2_efficiency": rng.lognormal(np.log(H2_EFFICIENCY), 0.6),
        "retained_fraction": rng.uniform(0.3, 0.7),
        "headspace_mL": rng.uniform(1.5, 3.0),
        "expansion_um_per_kPa": rng.uniform(0.25, 0.45),
    }


def anchor_tau_rated(device: dict, rated_life_h: float, margin: float, rated_temp_c: float = RATED_TEMP_C,
                     heating_k: float = DEFAULT_RIPPLE_HEATING_K) -> float | None:
    """The hours for the electrolyte-loss coordinate to reach 1 at a 105 °C core and rated voltage (``tau_rated``)
    that make this capacitor (its ``_traits``, ``ea_wear_ev`` and ``rated_life_h``) reach the first default limit
    at exactly ``margin`` times its rated life on the datasheet endurance test: ``rated_temp_c`` ambient, rated
    voltage, rated ripple current at 120 Hz (core ``heating_k`` hotter). None when its gas generation alone would end
    its life sooner, whatever its wear-out speed. Used for the typical capacitor (``NOMINAL_TRAITS``) only: a
    simulated capacitor's own life is not set, it follows from its chemistry (``_device``)."""
    target = margin * rated_life_h
    core = rated_temp_c + heating_k
    acceleration = float(arrhenius.wear_acceleration(core, device["ea_wear_ev"], rated_temp_c, rated_temp_c))
    test = {**device, "rated_life_h": rated_life_h, "rated_temp_c": rated_temp_c, "rated_V": 1.0,
            "rated_ripple_A": 1.0, "ripple_Hz": 120.0, "change_h": np.inf}
    for suffix in ("", "2"):
        test.update({f"ambient{suffix}_C": rated_temp_c, f"core{suffix}_C": core, f"voltage{suffix}_ratio": 1.0,
                     f"ripple{suffix}_ratio": 1.0})
    hours = np.linspace(0.0, target, 801)

    def ended(tau_rated: float) -> bool:  # every indicator only moves toward its limit, so check the end
        test["tau_h"] = test["tau2_h"] = tau_rated / acceleration
        truth = _state(test, hours)
        return bool(end_of_life_causes({k: v[0] for k, v in truth.items()}, {k: v[-1] for k, v in truth.items()}))

    low, high = np.log(target * acceleration * 1e-3), np.log(target * acceleration * 1e3)
    if ended(float(np.exp(high))):
        return None
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if ended(float(np.exp(middle))) else (low, middle)
    return float(np.exp(high))


@functools.lru_cache(maxsize=None)
def _nominal_dry_out() -> float:
    """``tau_rated`` per hour of endurance-test life of the typical capacitor (``NOMINAL_TRAITS``), before the
    Arrhenius factor of the test: the typical capacitor at Ea 0.72 eV anchored on a 4,000 h life. Wear-out scales
    exactly with the life and with the test's Arrhenius factor, so one anchor serves every series and activation
    energy; gas generation scales with the life too, but its rate is stated at a 105 °C core, so a gas-limited
    capacitor's life moves by about 3% either way across the activation energies."""
    ea = arrhenius.DEFAULT_EA_WEAR_EV
    core = RATED_TEMP_C + SIMULATED_RIPPLE_HEATING_K
    acceleration = float(arrhenius.wear_acceleration(core, ea, RATED_TEMP_C, RATED_TEMP_C))
    tau = anchor_tau_rated({**NOMINAL_TRAITS, "ea_wear_ev": ea}, arrhenius.REFERENCE_LIFE_H, 1.0,
                           heating_k=SIMULATED_RIPPLE_HEATING_K)
    return tau / arrhenius.REFERENCE_LIFE_H / acceleration


def dry_out_tau(series_life_h: float, ea_wear_ev: float, fill: float = 1.0, seal_leak: float = 1.0,
                rated_temp_c: float = RATED_TEMP_C) -> float:
    """``tau_rated`` of a capacitor from its chemistry: a series whose median capacitor lasts ``series_life_h`` on
    the endurance test at ``rated_temp_c`` (``UNIT_MEDIAN_CENTRING``), the capacitor's electrolyte ``fill`` and
    ``seal_leak`` rate (each relative to the typical capacitor's): dry-out takes the electrolyte over the rate it
    escapes."""
    core = rated_temp_c + SIMULATED_RIPPLE_HEATING_K
    acceleration = float(arrhenius.wear_acceleration(core, ea_wear_ev, rated_temp_c, rated_temp_c))
    return _nominal_dry_out() * UNIT_MEDIAN_CENTRING * series_life_h * acceleration * fill / seal_leak


def _device(rng: np.random.Generator) -> dict:
    ambient, voltage, ripple = _operating(rng)
    hz = 120.0 if rng.random() < 0.45 else float(np.exp(rng.uniform(np.log(1e3), np.log(1e5))))
    ea_wear = rng.uniform(*arrhenius.EA_WEAR_RANGE_EV)
    core, acceleration = (float(v) for v in operating_stress(ambient, voltage, ripple, hz, ea_wear))
    rated_life = float(rng.choice(RATED_LIVES_H))
    # Its life from its chemistry: its series' aging speed, its electrolyte fill and seal, and its drift traits.
    series = float(np.exp(rng.normal(0.0, SERIES_SPREAD)))
    fill = float(np.exp(rng.normal(0.0, FILL_SPREAD)))
    seal_leak = float(np.exp(rng.normal(0.0, SEAL_SPREAD)))
    series_life = rated_life * series
    tau_rated = dry_out_tau(series_life, ea_wear, fill, seal_leak)
    traits = _traits(rng)
    device = {
        "ambient_C": ambient, "ripple_ratio": ripple, "voltage_ratio": voltage, "core_C": core,
        "ripple_Hz": hz, "rated_V": float(rng.choice(RATED_VOLTAGES)),
        "rated_ripple_A": float(rng.lognormal(np.log(1.5), 0.5)),
        "tau_h": _tau(acceleration, tau_rated), "change_h": np.inf, "rated_life_h": rated_life,
        "series_factor": series, "series_life_h": series_life, "electrolyte_fill": fill, "seal_leak": seal_leak,
        "tau_rated_h": tau_rated,
        "ea_wear_ev": ea_wear,
    }
    if rng.random() < CHANGE_SHARE:
        ambient2, voltage2, ripple2 = _operating(rng)
        core2, acceleration2 = (float(v) for v in operating_stress(ambient2, voltage2, ripple2, hz, ea_wear))
        # On the 0.1 h grid inspections are recorded on, so the inspection at the change records the new ones.
        change_h = math.ceil(rng.uniform(0.15, 0.7) * device["tau_h"] * 10) / 10
        device.update(change_h=change_h, ambient2_C=ambient2,
                      voltage2_ratio=voltage2, ripple2_ratio=ripple2, core2_C=core2,
                      tau2_h=_tau(acceleration2, tau_rated))
    else:
        device.update(ambient2_C=ambient, voltage2_ratio=voltage, ripple2_ratio=ripple, core2_C=core,
                      tau2_h=device["tau_h"])
    return {**device, **traits}


def conditions_at(device: dict, hours: np.ndarray) -> dict[str, np.ndarray]:
    """Operating conditions in effect at each age (the second set from ``change_h`` on)."""
    later = np.asarray(hours, dtype=float) >= device["change_h"]
    pick = lambda first, second: np.where(later, device[second], device[first])
    voltage, ripple = pick("voltage_ratio", "voltage2_ratio"), pick("ripple_ratio", "ripple2_ratio")
    return {"Ambient_C": pick("ambient_C", "ambient2_C"), "Core_C": pick("core_C", "core2_C"),
            "Voltage_V": voltage * device["rated_V"], "Rated_V": np.full(later.shape, device["rated_V"]),
            "Ripple_A": ripple * device["rated_ripple_A"],
            "Rated_Ripple_A": np.full(later.shape, device["rated_ripple_A"]),
            "Ripple_Hz": np.full(later.shape, device["ripple_Hz"]),
            "Rated_Temp_C": np.full(later.shape, device.get("rated_temp_c", RATED_TEMP_C)),
            "Rated_Life_h": np.full(later.shape, device.get("rated_life_h", np.nan)),
            "voltage_ratio": voltage}


def _state(device: dict, hours: np.ndarray) -> dict[str, np.ndarray]:
    """Noise-free indicators at the given ages, plus cumulative H2 by trapezoids."""
    before = np.minimum(hours, device["change_h"])
    loss = before / device["tau_h"] + (hours - before) / device["tau2_h"]
    conditions = conditions_at(device, hours)
    capacitance = device["capacitance_uF"] * (1 - 0.2 * (device["c_rate"] * loss) ** device["c_shape"])
    esr = device["esr_ohm"] * (1 + device["esr_gain"] * loss ** 2 / (1 - 0.3 * np.minimum(loss, 2.5)))
    leakage = device["leakage_uA"] * (1 + 3 * device["leak_gain"] * loss ** 2)
    # The leakage current drives gas generation, which speeds up with the core temperature by the same Arrhenius
    # factor as wear-out (sized at a 105 °C core by the leakage current's own temperature law).
    operating_leakage_a = (leakage * 1e-6 * GAS_AT_105
                           * arrhenius.gas_rate(conditions["Core_C"], conditions["voltage_ratio"], device["ea_wear_ev"],
                                                conditions["Ambient_C"], conditions["Rated_Temp_C"],
                                                device.get("series_life_h", device["rated_life_h"])))
    rate_ml_per_h = FARADAY_ML_PER_AS * operating_leakage_a * 3600 * device["h2_efficiency"]
    h2 = np.concatenate([[0.0], np.cumsum(np.diff(hours) * (rate_ml_per_h[1:] + rate_ml_per_h[:-1]) / 2)])
    retained = h2 * device["retained_fraction"]
    # Pressure reported at the 25 °C measurement temperature.
    pressure = ATMOSPHERE_KPA * (1 + retained / device["headspace_mL"] * MEASUREMENT_TEMP_K / 273.15)
    expansion = device["expansion_um_per_kPa"] * (pressure - ATMOSPHERE_KPA)
    return {"Capacitance_uF": capacitance, "ESR_ohm": esr, "Leakage_uA": leakage,
            "Case_Expansion_um": expansion, "H2_Generated_mL_STP": h2, "Pressure_Abs_kPa": pressure}


def end_of_life_causes(baseline: dict, reading: dict, limits: dict | None = None) -> list[str]:
    """Which end-of-life limits a reading meets, relative to its baseline (default limits unless given)."""
    limits = EOL_LIMITS if limits is None else limits
    # A small tolerance so a reading exactly at a limit counts despite floating-point rounding.
    tolerance = 1e-9
    causes = []
    if 100 * (1 - reading["Capacitance_uF"] / baseline["Capacitance_uF"]) >= limits["capacitance_loss_pct"] - tolerance:
        causes.append("capacitance")
    if reading["ESR_ohm"] / baseline["ESR_ohm"] >= limits["esr_ratio"] - tolerance:
        causes.append("ESR")
    if reading["Leakage_uA"] / baseline["Leakage_uA"] >= limits["leakage_ratio"] - tolerance:
        causes.append("leakage")
    if reading["Case_Expansion_um"] - baseline["Case_Expansion_um"] >= limits["expansion_um"] - tolerance:
        causes.append("expansion")
    if reading["H2_Generated_mL_STP"] - baseline["H2_Generated_mL_STP"] >= limits["h2_ml"] - tolerance:
        causes.append("H2")
    if reading["Pressure_Abs_kPa"] >= limits["pressure_abs_kpa"] - tolerance:
        causes.append("pressure")
    return causes


def inspections_per_life(rng: np.random.Generator) -> float:
    """How many inspections a capacitor gets over its life (before jitter): ``INSPECTIONS_PER_LIFE`` (low, high),
    drawn evenly by ratio when ``INSPECTIONS_BY_RATIO``, else evenly."""
    low, high = INSPECTIONS_PER_LIFE
    if INSPECTIONS_BY_RATIO:
        return float(np.exp(rng.uniform(np.log(low), np.log(high))))
    return float(rng.uniform(low, high))


def simulate_device(rng: np.random.Generator, cap_id: str, fine_step_h: float = 5.0,
                    limits: dict | None = None, keep_truth: bool = False, near_end_share: float = 0.0):
    """Noisy inspections until end of life, and the true (noise-free) end-of-life age and cause.

    ``limits`` (default: ``EOL_LIMITS``) decides end of life. With ``keep_truth`` the noise-free
    trajectory is returned as well, as ``(hours, {indicator: values})``. A ``near_end_share`` of
    capacitors get one or two extra inspections in the last 3% of their life, so a model also
    learns from readings taken right next to a limit.
    """
    limits = EOL_LIMITS if limits is None else limits
    while True:
        device = _device(rng)
        # Long enough for the loosest limits; coarser steps for very slow capacitors keep it small.
        horizon = 12 * max(device["tau_h"], device["tau2_h"])
        step = max(fine_step_h, horizon / 40000)
        fine = np.arange(0, horizon + step, step)
        truth = _state(device, fine)
        base = {name: values[0] for name, values in truth.items()}
        eol_index = next((i for i in range(1, len(fine))
                          if end_of_life_causes(base, {k: v[i] for k, v in truth.items()}, limits)), None)
        if eol_index is not None:
            break
    eol_h = float(fine[eol_index])
    causes = end_of_life_causes(base, {k: v[eol_index] for k, v in truth.items()}, limits)

    # Inspections at a device-specific interval with jitter, stopping before end of life.
    interval = eol_h / inspections_per_life(rng)
    times = [0.0]
    while True:
        step = interval * rng.uniform(0.7, 1.3)
        if times[-1] + step >= eol_h:
            break
        times.append(times[-1] + step)
    if device["change_h"] < eol_h:
        # Conditions are changed at an inspection, which records the new ones before any aging under them
        # (the situation of a user entering planned conditions).
        times = sorted([t for t in times if abs(t - device["change_h"]) >= 1.0] + [device["change_h"]])
    if near_end_share and rng.random() < near_end_share:
        extra = eol_h * (1 - rng.uniform(0.003, 0.03, rng.integers(1, 3)))
        times += sorted(t for t in extra if t > times[-1] + 1.0)
    times = np.round(np.array(times), 1)
    # Cumulative H2 is integrated on the sorted dense grid (``truth``) and then read off at the
    # inspection times, so it does not depend on inspection spacing.
    state = {k: np.interp(times, fine, v) for k, v in truth.items()}
    frame = pd.DataFrame({"Cap_ID": cap_id, "Hours": times})
    for name in SIGNALS:
        values = state[name].copy()
        if name in NOISE:
            values *= 1 + rng.normal(0, NOISE[name], len(values))
        elif name == "Case_Expansion_um":
            values += rng.normal(0, EXPANSION_NOISE_UM, len(values))
        else:
            values += rng.normal(0, 0.4, len(values))
        frame[name] = values
    conditions = conditions_at(device, times)
    frame["Ambient_C"] = np.round(conditions["Ambient_C"] + rng.normal(0, 0.3, len(times)), 1)
    frame["Core_C"] = np.round(conditions["Core_C"] + rng.normal(0, 0.5, len(times)), 1)
    frame["Voltage_V"] = np.round(conditions["Voltage_V"], 2)
    frame["Rated_V"] = conditions["Rated_V"]
    frame["Ripple_A"] = np.round(conditions["Ripple_A"] * (1 + rng.normal(0, 0.01, len(times))), 3)
    frame["Rated_Ripple_A"] = np.round(conditions["Rated_Ripple_A"], 3)
    frame["Ripple_Hz"] = np.round(conditions["Ripple_Hz"], 0)
    frame["Rated_Temp_C"] = conditions["Rated_Temp_C"]
    frame["Rated_Life_h"] = conditions["Rated_Life_h"]
    frame.loc[0, "H2_Generated_mL_STP"] = 0.0
    frame.loc[0, "Case_Expansion_um"] = 0.0
    frame["H2_Generated_mL_STP"] = frame["H2_Generated_mL_STP"].clip(lower=0).cummax()
    # Expansion is a change from the first reading, so a precise sensor can report small negative
    # values early on; they are kept rather than clipped to zero.
    rounding = {"Capacitance_uF": 2, "ESR_ohm": 5, "Leakage_uA": 3, "Case_Expansion_um": 2,
                "H2_Generated_mL_STP": 4, "Pressure_Abs_kPa": 2}
    frame = frame.round(rounding)
    meta = {"Cap_ID": cap_id, "eol_h": eol_h, "eol_cause": ", ".join(causes),
            **{f"limit_{k}": float(v) for k, v in limits.items()},
            **{k: round(float(v), 4) for k, v in device.items()}}
    if keep_truth:
        return frame, meta, (fine, truth)
    return frame, meta


def simulate_fleet(n_devices: int, seed: int, prefix: str = "SIM", vary_limits: bool = False,
                   on_truth=None, near_end_share: float = 0.0,
                   keep_readings: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A fleet of simulated capacitors with the default limits, or random ones with ``vary_limits``.

    ``on_truth(frame, meta, hours, truth)`` is called for each capacitor with its noise-free
    trajectory, which is not kept (it can be large). Without ``keep_readings`` the readings are passed to
    ``on_truth`` only, and an empty table is returned in their place.
    """
    rng = np.random.default_rng(seed)
    limit_rng = np.random.default_rng(seed + 10_000)
    frames, metas = [], []
    for index in range(1, n_devices + 1):
        limits = random_limits(limit_rng) if vary_limits else None
        frame, meta, (hours, truth) = simulate_device(rng, f"{prefix}_{index:04d}", limits=limits, keep_truth=True,
                                                      near_end_share=near_end_share)
        if on_truth is not None:
            on_truth(frame, meta, hours, truth)
        if keep_readings:
            frames.append(frame)
        metas.append(meta)
    readings = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["Cap_ID", "Hours", *SIGNALS])
    return readings, pd.DataFrame(metas)
