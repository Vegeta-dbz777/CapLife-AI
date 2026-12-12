"""Six-indicator neural RUL and parameter-trend models trained on simulated capacitors.

A GRU reads ``WINDOW`` readings of one capacitor: the latest ones and some spread over its earlier history. Each
indicator
is expressed as the fraction of its end-of-life limit already used, so the
network sees how quickly health is being consumed, and carries a flag saying
whether it was measured at all and the limit it is measured against.

Temperature and voltage act through the Arrhenius equation by construction
(``caplife.arrhenius``), separately for the two ways life ends:

- **Wear-out** (capacitance, ESR, leakage reaching a limit) runs on an aging clock: each hour at the
  recorded core temperature and voltage counts as the wear-out aging rate (Arrhenius relative to a 105 °C
  core with the series' wear-out activation energy, times the square of applied over rated voltage, times
  4,000 h over the datasheet rated life when given).
- **Gas** (hydrogen, internal pressure, case expansion reaching a limit) runs on a gas clock: each hour
  counts as the same Arrhenius factor and rated-life scaling, times the voltage ratio.

The network reads the history's age on both clocks and predicts the remaining time to the wear-out
limits on the aging clock and to the gas limits on the gas clock. Each is divided by its clock's rate at
the newest conditions (taken to hold from then on) and remaining life is whichever comes first. A
temperature change below the rated temperature therefore changes remaining life by exactly the Arrhenius
factor, whichever way life ends. Total life is capped on top at an age limit of about 15 years
(``arrhenius.LIFE_LIMIT_H``), as manufacturers cap their life formulas. When temperature or voltage is not
recorded, its factor is left out (taken as 1) and a flag says so; with neither, both clocks are real hours. Limits
are the user's own (a capacitor series' tolerance): training capacitors get
limits drawn at random from ``LIMIT_RANGES``, so the network predicts the time
to whatever limits a user sets inside those ranges. During training, indicators
are also hidden at random, and so are the operating conditions, so the network
predicts from any combination of them. It outputs the 10th, 50th and 90th percentiles of both remaining times.

A second GRU forecasts each indicator's path from the latest reading to end of
life: the fraction of its limit used at 10%, 20%, ..., 100% of the remaining
life, as the 10th, 50th and 90th percentiles. Its median can only rise, because
aging damage does not heal.

Separate calibration capacitors widen or narrow the 10-90 ranges of both models
(conformalized quantile regression) so that about 80% of true values fall inside
them, and independent test capacitors measure accuracy and coverage. All
capacitors come from ``caplife.six_sim``: the models demonstrate the method and
have not been validated on real devices.

Train with ``python -m caplife.six_rul --output artifacts/six_rul``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import zlib
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from caplife import arrhenius, six_sim
from caplife.six_sim import (ATMOSPHERE_KPA, DEFAULT_RIPPLE_HEATING_K, EOL_LIMITS, HEATING_KEY, LIMIT_RANGES, SIGNALS,
                             SIMULATED_RIPPLE_HEATING_K, ripple_heating, simulate_fleet)

# The network sees WINDOW readings: the latest RECENT_READINGS and the rest spread evenly over the earlier history
# (None: the latest WINDOW). With only the latest 8, a capacitor inspected monthly over a 50,000 h life showed the
# network its last 12% of life; small trials with 12-400 inspections per life put the 80% range of a densely
# inspected capacitor about 45% narrower (high / low 1.37 instead of 2.36) at the same coverage, with no change at
# 12-40. A model's metadata says which it was trained with (``configure_window``).
WINDOW = 16
RECENT_READINGS = 8
# Examples drawn from one capacitor at most (None: one at every reading from the third).
EXAMPLES_PER_CAPACITOR = None
# The training fleets: inspections per life evenly by ratio from 12 (a yearly check of a short-lived part) to 400 (a
# weekly check of a long-lived one), at most 32 examples from any one capacitor so the densely inspected do not
# outweigh the rest.
TRAINING_INSPECTIONS_PER_LIFE = (12.0, 400.0)
TRAINING_EXAMPLES_PER_CAPACITOR = 32
# Training examples masked together (hidden indicators and conditions) within an epoch.
TRAINING_CHUNK = 65536
MIN_READINGS = 3
QUANTILES = (0.1, 0.5, 0.9)
INTERVAL_MASS = 0.8
RUL_OFFSET_H = 24.0
# Expansion and generated H2 are measured from the first reading.
EOL_CAUSES = ("capacitance", "ESR", "leakage", "expansion", "H2", "pressure")
LIMIT_KEYS = {"Capacitance_uF": "capacitance_loss_pct", "ESR_ohm": "esr_ratio", "Leakage_uA": "leakage_ratio",
              "Case_Expansion_um": "expansion_um", "H2_Generated_mL_STP": "h2_ml",
              "Pressure_Abs_kPa": "pressure_abs_kpa"}
# Operating conditions the networks read with every reading, and the columns each needs.
CONDITIONS = ("core_temperature", "ambient_temperature", "voltage_ratio", "ripple_ratio", "frequency")
CONDITION_SOURCES = {"core_temperature": ("Core_C",), "ambient_temperature": ("Ambient_C",),
                     "voltage_ratio": ("Voltage_V", "Rated_V"), "ripple_ratio": ("Ripple_A", "Rated_Ripple_A"),
                     "frequency": ("Ripple_Hz",)}
CONDITION_LABELS = {"core_temperature": "Core temperature", "ambient_temperature": "Ambient temperature",
                    "voltage_ratio": "Applied / rated voltage", "ripple_ratio": "Ripple / rated ripple current",
                    "frequency": "Operating frequency"}
# The ranges the simulated training capacitors cover, in the units shown to users.
CONDITION_TRAINING_RANGES = {"core_temperature": (40.0, 114.0), "ambient_temperature": (40.0, 105.0),
                             "voltage_ratio": (0.5, 1.0), "ripple_ratio": (0.2, 1.3), "frequency": (100.0, 100_000.0)}
# The networks read the conditions as three groups, each recorded or not: temperature (core, or ambient plus
# ripple heating), voltage (applied over rated) and the datasheet rated life.
CONDITION_GROUPS = ("temperature", "voltage", "rated_life")
RATED_LIFE_TRAINING_RANGE = (1000.0, 15000.0)
STEP_FEATURES = ("log_equivalent_age", "log_equivalent_gap", *(f"{signal}_used" for signal in SIGNALS),
                 *(f"{signal}_measured" for signal in SIGNALS), *(f"{signal}_limit" for signal in SIGNALS),
                 "log_gas_clock_age", "log_gas_clock_gap", "gas_to_aging_rate", "temperature_recorded",
                 "voltage_recorded", "rated_life_recorded", "padding")
N = len(SIGNALS)
K = len(CONDITION_GROUPS)
USED, MEASURED, LIMIT = slice(2, 2 + N), slice(2 + N, 2 + 2 * N), slice(2 + 2 * N, 2 + 3 * N)
GAS, COND_KNOWN = 4 + 3 * N, slice(5 + 3 * N, 5 + 3 * N + K)
# Columns that depend on which condition groups are used: age and gap on both clocks, gas ratio, the group flags.
VARYING = np.array([0, 1, 2 + 3 * N, 3 + 3 * N, GAS, *range(5 + 3 * N, 5 + 3 * N + K)])
# The two ways life ends, each with its own clock: wear-out (aging clock) and gas (gas clock).
MECHANISMS = ("wear-out", "gas")
WEAR_SIGNALS = ("Capacitance_uF", "ESR_ohm", "Leakage_uA")
GAS_SIGNALS = ("Case_Expansion_um", "H2_Generated_mL_STP", "Pressure_Abs_kPa")
# The wear-out part of the network reads every column except the gas clock and the gas-to-aging ratio: the
# remaining aging to the wear-out limits does not depend on the conditions ahead, so planned conditions change
# its remaining life only through the Arrhenius aging rate.
GAS_CLOCK_COLUMNS = (2 + 3 * N, 3 + 3 * N, GAS)
WEAR_COLUMNS = np.array([i for i in range(len(STEP_FEATURES)) if i not in GAS_CLOCK_COLUMNS])
# Condition variants: index 4 * temperature + 2 * voltage + rated life (0: none used, 7: all).
VARIANTS = 2 ** K
ALL_RECORDED = VARIANTS - 1
NO_RATED_LIFE = ALL_RECORDED - 1  # temperature and voltage, without the rated life


def uses(variant, group: int):
    """Whether condition variant(s) ``variant`` use condition group ``group`` (index in CONDITION_GROUPS)."""
    return (np.asarray(variant) >> (K - 1 - group)) & 1
# The trend forecast gives each indicator at 10%, 20%, ..., 100% of the remaining life.
HORIZON_POINTS = 10
HORIZON_FRACTIONS = np.arange(1, HORIZON_POINTS + 1) / HORIZON_POINTS
SUBSETS = tuple(subset for size in range(len(SIGNALS), 0, -1) for subset in combinations(SIGNALS, size))
COMMON_SUBSET = ("Capacitance_uF", "ESR_ohm", "Leakage_uA")
# Subsets for which the slower trend-line baseline is also scored.
BASELINE_SUBSETS = (SIGNALS, COMMON_SUBSET, ("Capacitance_uF", "ESR_ohm"), ("Capacitance_uF",))
INDICATOR_LABELS = {
    "Capacitance_uF": "Capacitance", "ESR_ohm": "ESR", "Leakage_uA": "Leakage current",
    "Case_Expansion_um": "Case expansion", "H2_Generated_mL_STP": "H₂ generated",
    "Pressure_Abs_kPa": "Internal pressure",
}
HIDDEN = 128  # 64 before: the larger network, on more capacitors, cut the typical error by about a quarter
# Capacitors, seed, whether their limits vary, and the share with extra inspections right before end
# of life. User limits often put a capacitor close to one, so the calibration and random-limit test
# capacitors include such readings. "test" keeps the default limits and inspection plan so its
# accuracy is comparable with earlier models.
# 57,600 training capacitors (6x the 9,600 before): with all six parameters the 80% range came out about 15%
# narrower at the same coverage (3x data gave 9%); a larger network or an average of networks added nothing.
# The test fleets have 2,000 capacitors (400 before, same seeds extended): with 400, coverage moved by 2-3 points
# from luck alone, too much to state accuracy to the nearest percent.
SPLITS = {"train": (57600, 101, True, 0.0), "validation": (400, 202, True, 0.0),
          "calibration": (1000, 303, True, 0.5), "test": (2000, 404, False, 0.0), "test_custom": (2000, 505, True, 0.5)}
# Within 5% of a limit, remaining life is short and harder to predict, so the 80% range is
# calibrated separately there (Mondrian conformal prediction).
NEAR_LIMIT = 0.95
# Between 80% and 95% of a limit, remaining life is short too: that stage gets its own calibration as well.
MID_LIMIT = 0.8


def subset_key(signals) -> str:
    """Stable name for a combination of measured indicators, in SIGNALS order."""
    chosen = set(signals)
    return "+".join(signal for signal in SIGNALS if signal in chosen)


def measured_signals(readings: pd.DataFrame) -> tuple[str, ...]:
    """Indicators present in every reading of this history."""
    return tuple(signal for signal in SIGNALS if signal in readings and readings[signal].notna().all())


def full_limits(limits: dict | None = None) -> dict:
    """The default limits, activation energies and ripple heating with any user values laid over them."""
    return {**EOL_LIMITS, **arrhenius.ACTIVATION_DEFAULTS, HEATING_KEY: DEFAULT_RIPPLE_HEATING_K, **(limits or {})}


def _allowance(limits: dict) -> dict:
    """How far each indicator may move from its baseline before end of life, in its own terms."""
    return {"Capacitance_uF": limits["capacitance_loss_pct"], "ESR_ohm": limits["esr_ratio"] - 1,
            "Leakage_uA": limits["leakage_ratio"] - 1, "Case_Expansion_um": limits["expansion_um"],
            "H2_Generated_mL_STP": limits["h2_ml"], "Pressure_Abs_kPa": limits["pressure_abs_kpa"] - ATMOSPHERE_KPA}


def limit_features(limits: dict | None = None) -> np.ndarray:
    """Each limit relative to its default, as the network sees it (0 = default)."""
    given, default = _allowance(full_limits(limits)), _allowance(EOL_LIMITS)
    return np.array([np.log(given[signal] / default[signal]) for signal in SIGNALS])


def limits_outside_training(limits: dict | None) -> list[str]:
    """Limits outside the ranges the model was trained on."""
    limits = full_limits(limits)
    return [key for key, (low, high) in {**LIMIT_RANGES, **arrhenius.ACTIVATION_RANGES}.items()
            if not low - 1e-9 <= limits[key] <= high + 1e-9]


def value_at_fraction(signal: str, baseline: pd.Series, fraction, limits: dict | None = None):
    """The indicator value at which the given fraction of its limit is used (inverse of the fractions)."""
    allowed = _allowance(full_limits(limits))[signal]
    if signal == "Capacitance_uF":
        return baseline[signal] * (1 - fraction * allowed / 100)
    if signal in ("ESR_ohm", "Leakage_uA"):
        return baseline[signal] * (1 + fraction * allowed)
    if signal == "Pressure_Abs_kPa":
        return ATMOSPHERE_KPA + fraction * allowed
    return baseline[signal] + fraction * allowed


def limit_used(readings: pd.DataFrame, limits: dict | None = None) -> pd.DataFrame:
    """Fraction of each indicator's end-of-life limit used so far (NaN if not measured).

    Aging damage does not heal: a capacitor whose ESR doubled and then partly fell back has still
    used up that part of its life. Each value is therefore the worse of the current reading and the
    worst level held so far, where "held" means the median of three consecutive readings, so a
    single outlying reading cannot mark lasting damage. Readings must be in time order.
    """
    return np.maximum(current_limit_used(readings, limits), held_limit_used(readings, limits))


def held_limit_used(readings: pd.DataFrame, limits: dict | None = None) -> pd.DataFrame:
    """Worst fraction of each limit held so far, by the median of three consecutive readings."""
    return current_limit_used(readings, limits).rolling(3, min_periods=1).median().cummax()


def _network_inputs(readings: pd.DataFrame, limits: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Limit fractions the network sees: (past readings, newest reading).

    Damage does not heal, and one outlying reading should not drag down the predictions that
    follow it. When predicting at reading t, every earlier reading s already has its neighbour
    s + 1, so it is cleaned with the median of readings s - 1, s and s + 1 and the worst cleaned
    level is held. The newest reading has no later neighbour and enters as measured, or the
    worst cleaned level before it, whichever is higher. Nothing after t is used.
    """
    current = current_limit_used(readings, limits)
    cleaned = current.rolling(3, center=True, min_periods=1).median()
    cleaned.iloc[0] = current.iloc[0]
    past = cleaned.cummax()
    newest = np.maximum(current, past.shift(1).fillna(current))
    return past.to_numpy(dtype=float), newest.to_numpy(dtype=float)


def current_limit_used(readings: pd.DataFrame, limits: dict | None = None) -> pd.DataFrame:
    """Fraction of each indicator's end-of-life limit used at each reading alone, relative to the first."""
    allowed = _allowance(full_limits(limits))
    first = readings.iloc[0]
    nan = pd.Series(np.nan, index=readings.index)
    column = lambda name: readings[name] if name in readings else nan
    base = lambda name: first[name] if name in readings else np.nan
    return pd.DataFrame({
        "Capacitance_uF": (1 - column("Capacitance_uF") / base("Capacitance_uF")) * 100 / allowed["Capacitance_uF"],
        "ESR_ohm": (column("ESR_ohm") / base("ESR_ohm") - 1) / allowed["ESR_ohm"],
        "Leakage_uA": (column("Leakage_uA") / base("Leakage_uA") - 1) / allowed["Leakage_uA"],
        "Case_Expansion_um": (column("Case_Expansion_um") - base("Case_Expansion_um")) / allowed["Case_Expansion_um"],
        "H2_Generated_mL_STP": (column("H2_Generated_mL_STP") - base("H2_Generated_mL_STP"))
        / allowed["H2_Generated_mL_STP"],
        "Pressure_Abs_kPa": (column("Pressure_Abs_kPa") - ATMOSPHERE_KPA) / allowed["Pressure_Abs_kPa"],
    }, index=readings.index)


def condition_values(readings: pd.DataFrame) -> pd.DataFrame:
    """Each operating condition at every reading in user units (NaN where it cannot be worked out).

    A condition recorded at some readings carries forward (and back to the first reading), since
    operating conditions hold until they are changed.
    """
    column = lambda name: (pd.to_numeric(readings[name], errors="coerce") if name in readings
                           else pd.Series(np.nan, index=readings.index))
    with np.errstate(divide="ignore", invalid="ignore"):
        values = pd.DataFrame({
            "core_temperature": column("Core_C"), "ambient_temperature": column("Ambient_C"),
            "voltage_ratio": column("Voltage_V") / column("Rated_V"),
            "ripple_ratio": column("Ripple_A") / column("Rated_Ripple_A"), "frequency": column("Ripple_Hz"),
        }, index=readings.index)
    values = values.where(np.isfinite(values))
    values.loc[:, "frequency"] = values["frequency"].where(values["frequency"] > 0)
    return values.ffill().bfill()


def core_temperature(values: pd.DataFrame, heating_k: float = DEFAULT_RIPPLE_HEATING_K) -> np.ndarray:
    """Core temperature at every reading: recorded, else ambient plus ripple heating (``heating_k`` at the rated
    ripple current), else ambient (NaN if none)."""
    core = values["core_temperature"].to_numpy(dtype=float)
    ripple = values["ripple_ratio"].to_numpy(dtype=float)
    hz = values["frequency"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        heating = ripple_heating(ripple, np.nan_to_num(hz, nan=120.0), heating_k)
    estimate = values["ambient_temperature"].to_numpy(dtype=float) + np.where(np.isfinite(heating), heating, 0.0)
    return np.where(np.isfinite(core), core, estimate)


def rating_inputs(readings: pd.DataFrame, limits: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The ambient and rated temperatures that decide the above-rating aging, at every reading.

    The ambient is carried forward only: unlike the other conditions it is not carried back to earlier readings,
    since an ambient entered for the future (or written down late) says nothing about what the capacitor ran in
    before. Where none was recorded it is the core temperature less its ripple heating (the core alone without a
    ripple record). The rated temperature is the file's ``Rated_Temp_C`` (a datasheet value), 105 °C if not given.
    """
    column = lambda name: (pd.to_numeric(readings[name], errors="coerce") if name in readings
                           else pd.Series(np.nan, index=readings.index))
    ambient = column("Ambient_C").ffill().to_numpy(dtype=float)
    values = condition_values(readings)
    heating = ripple_heating(values["ripple_ratio"].to_numpy(dtype=float),
                             np.nan_to_num(values["frequency"].to_numpy(dtype=float), nan=120.0),
                             full_limits(limits)[HEATING_KEY])
    from_core = values["core_temperature"].to_numpy(dtype=float) - np.where(np.isfinite(heating), heating, 0.0)
    ambient = np.where(np.isfinite(ambient), ambient, from_core)
    rated = column("Rated_Temp_C").ffill().bfill().fillna(arrhenius.DEFAULT_RATED_TEMP_C).to_numpy(dtype=float)
    return ambient, rated


def aging_rates(readings: pd.DataFrame, limits: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rates of both clocks and the gas-to-aging input at every reading, for each condition variant.

    Returns ``rates`` (wear-out aging clock), ``gas`` and ``gas_rates`` (gas clock), each (readings, VARIANTS).
    Variant ``4 * t + 2 * v + r`` uses the temperature when ``t``, the voltage when ``v`` and the rated life when
    ``r`` (and when they were recorded); a group left out counts as factor 1 (105 °C core, rated voltage, a
    4,000 h rated life). The gas clock runs at the same Arrhenius factor and rated-life scaling, times the voltage
    ratio (not its square), so a temperature change scales both clocks alike. ``gas`` is log10 of the gas clock over
    the aging clock (0 at rated voltage).
    """
    limits = full_limits(limits)
    values = condition_values(readings)
    core = core_temperature(values, limits[HEATING_KEY])
    ratio = values["voltage_ratio"].to_numpy(dtype=float)
    t_known, v_known = np.isfinite(core), np.isfinite(ratio)
    ambient, rated_temp = rating_inputs(readings, limits)
    heat = np.where(t_known, arrhenius.wear_acceleration(np.nan_to_num(core, nan=arrhenius.WEAR_REFERENCE_C),
                                                         limits[arrhenius.EA_WEAR_KEY], ambient, rated_temp), 1.0)
    volt = np.where(v_known, np.nan_to_num(ratio, nan=1.0), 1.0)
    life = arrhenius.life_factor(rated_life(readings), rated_temp, limits[arrhenius.EA_WEAR_KEY])
    rates, gas = np.ones((len(readings), VARIANTS)), np.zeros((len(readings), VARIANTS))
    gas_rates = np.ones((len(readings), VARIANTS))
    for variant in range(VARIANTS):
        use_t, use_v, use_r = (bool(uses(variant, group)) for group in range(K))
        h = np.where(use_t, heat, 1.0)
        v = np.where(use_v, volt, 1.0)
        r = np.where(use_r, life, 1.0)
        rates[:, variant] = h * arrhenius.voltage_factor(v) * r
        gas_rates[:, variant] = h * v * r
        gas[:, variant] = np.log10(gas_rates[:, variant] / rates[:, variant])
    return rates, gas, gas_rates


def cap_at_life_limit(age_h, low, mid, high) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each percentile of remaining life capped by the age limit (``arrhenius.LIFE_LIMIT_H``) less the age, as
    manufacturers cap their life formulas: however cool and lightly loaded, a capacitor is not expected to last
    much beyond about 15 years."""
    age = np.asarray(age_h, dtype=float)
    return tuple(np.minimum(np.asarray(value, dtype=float), np.maximum(limit - age, 0.0))
                 for value, limit in zip((low, mid, high), arrhenius.LIFE_LIMIT_H))


# Fixed points along each limit at which a prediction is made when a user's limit differs from the default:
# every prediction is then monotone in every limit (see ``monotone_in_limits``). Each set holds the default and
# both ends of the allowed range (``LIMIT_RANGES``).
LIMIT_GRIDS = {
    "capacitance_loss_pct": (5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0),
    "esr_ratio": (1.2, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0),
    "leakage_ratio": (1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0),
    "expansion_um": (10.0, 20.0, 30.0, 40.0, 52.0, 65.0, 80.0, 100.0),
    "h2_ml": (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0),
    "pressure_abs_kpa": (130.0, 160.0, 190.0, 220.0, 250.0, 280.0, 310.0, 350.0),
}


def _limit_axis(key: str, value: float) -> tuple[list[float], float]:
    """The grid points from the default out to ``value`` (and one past it when it falls between two), in order
    away from the default, and how far ``value`` lies between the last two (1 = on the last)."""
    default, grid = EOL_LIMITS[key], np.asarray(LIMIT_GRIDS[key])
    value = float(np.clip(value, grid[0], grid[-1]))
    away = grid[grid > default] if value > default else grid[grid < default][::-1]
    points = [default]
    for point in away:
        points.append(float(point))
        if (point >= value - 1e-9) if value > default else (point <= value + 1e-9):
            break
    if np.isclose(points[-1], value):
        return points, 1.0
    return points, (value - points[-2]) / (points[-1] - points[-2])


def limit_envelope(values: np.ndarray, axes: list[tuple[list[float], float]]) -> np.ndarray:
    """Predictions on a grid of limits (one leading axis per changed limit, along its ``_limit_axis`` points,
    then the predictions' own axes) made monotone in every limit, at the user's values.

    The network's remaining life wobbles by a percent or so as a limit moves. Moving away from the default,
    each prediction keeps the most (loosening) or the least (tightening) remaining life seen so far along every
    changed limit in turn: that leaves the order along the earlier limits intact, so a looser limit never
    shortens the remaining life and a tighter one never lengthens it, however many limits are changed. A value
    between two grid points is interpolated (which keeps the order). At the default limits nothing changes."""
    for axis, (points, _) in enumerate(axes):
        values = (np.maximum if points[-1] > points[0] else np.minimum).accumulate(values, axis=axis)
    for points, weight in axes:  # each in turn is now the first axis
        values = (1 - weight) * values[-2] + weight * values[-1]
    return values


def rated_life(readings: pd.DataFrame) -> np.ndarray:
    """The datasheet rated life (h) at every reading: the file's ``Rated_Life_h``, carried both ways (NaN if none)."""
    if "Rated_Life_h" not in readings:
        return np.full(len(readings), np.nan)
    life = pd.to_numeric(readings["Rated_Life_h"], errors="coerce")
    return life.where(life > 0).ffill().bfill().to_numpy(dtype=float)


def available_variant(readings: pd.DataFrame) -> int:
    """The variant that uses every condition group recorded for this history."""
    values = condition_values(readings)
    t_known = bool(np.isfinite(core_temperature(values)).all())
    v_known = bool(values["voltage_ratio"].notna().all())
    r_known = bool(np.isfinite(rated_life(readings)).all())
    return 4 * t_known + 2 * v_known + r_known


def remaining_dose(hours: np.ndarray, rates: np.ndarray, ages: np.ndarray, end: float) -> np.ndarray:
    """Equivalent aging hours from each of ``ages`` to ``end``: each reading's rate holds until the next
    reading, the last one's from then on. ``rates`` is (readings,) or (readings, VARIANTS)."""
    hours = np.asarray(hours, dtype=float)
    rates = np.asarray(rates, dtype=float)
    cumulative = np.concatenate([np.zeros((1, *rates.shape[1:])),
                                 np.cumsum(np.diff(hours)[(...,) + (None,) * (rates.ndim - 1)] * rates[:-1], axis=0)])

    def dose(t):
        index = np.clip(np.searchsorted(hours, t, side="right") - 1, 0, len(hours) - 1)
        return cumulative[index] + rates[index] * (np.asarray(t) - hours[index])[(...,) + (None,) * (rates.ndim - 1)]

    return np.maximum(dose(np.asarray(end, dtype=float)) - dose(np.asarray(ages, dtype=float)), 0.0)


def to_real_log(q: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """Percentiles of log(remaining aging + offset) to log(remaining real hours + offset), by the aging rate."""
    rate = np.asarray(rate, dtype=float).reshape(-1, *([1] * (np.ndim(q) - 1)))
    return np.log(np.maximum(np.exp(q) - RUL_OFFSET_H, 0.0) / rate + RUL_OFFSET_H)


def combine_real(q: np.ndarray, rate: np.ndarray, gas_rate: np.ndarray) -> np.ndarray:
    """Percentiles of log(remaining real hours + offset) from the network's two outputs (n, 2, 3): each
    mechanism's remaining clock time over its clock rate, then whichever comes first (each percentile)."""
    return np.minimum(to_real_log(q[:, 0], rate), to_real_log(q[:, 1], gas_rate))


def real_log_torch(values: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
    """``to_real_log`` for training (differentiable): (n, 3) percentiles, (n,) rates."""
    return torch.log(torch.clamp(torch.exp(values) - RUL_OFFSET_H, min=0.0) / rate[:, None] + RUL_OFFSET_H)



def conditions_outside_training(values: pd.Series) -> list[str]:
    """Recorded conditions outside the ranges the model was trained on (labels)."""
    return [CONDITION_LABELS[name] for name, (low, high) in CONDITION_TRAINING_RANGES.items()
            if np.isfinite(values.get(name, np.nan)) and not low * 0.98 <= values[name] <= high * 1.02]


def configure_window(metadata: dict) -> None:
    """Use the window a model was trained with: its metadata's ``window`` and ``recent_readings`` (models saved
    before the spread window: the latest 8)."""
    global WINDOW, RECENT_READINGS
    WINDOW = int(metadata.get("window", 8))
    RECENT_READINGS = metadata.get("recent_readings")


def window_rows(end: int) -> np.ndarray:
    """Which readings (row numbers) the network sees for the prediction at reading ``end``: the latest
    ``RECENT_READINGS`` and the rest of the ``WINDOW`` spread evenly over the earlier history, or the latest
    ``WINDOW`` when there are no more than that (or no ``RECENT_READINGS``)."""
    if RECENT_READINGS is None or end + 1 <= WINDOW:
        return np.arange(max(0, end - WINDOW + 1), end + 1)
    recent = RECENT_READINGS
    early = np.unique(np.linspace(0, end - recent, WINDOW - recent).round().astype(int))
    return np.concatenate([early, np.arange(end - recent + 1, end + 1)])


def _windows(steps: np.ndarray, newest: np.ndarray | None = None) -> np.ndarray:
    """The ``WINDOW`` rows the network sees up to each reading from the third (``window_rows``), padded at the
    start."""
    windows = []
    for end in range(MIN_READINGS - 1, len(steps)):
        window = steps[window_rows(end)].copy()
        if newest is not None:
            window[-1, USED] = newest[end]
        if len(window) < WINDOW:
            padding = np.zeros((WINDOW - len(window), *steps.shape[1:]))
            if newest is not None:
                padding[:, -1] = 1.0
            window = np.concatenate([padding, window])
        windows.append(window)
    return np.asarray(windows, dtype=np.float32).reshape(-1, WINDOW, *steps.shape[1:])


def _varying_steps(readings: pd.DataFrame, rates: np.ndarray, gas: np.ndarray, gas_rates: np.ndarray,
                   available: int) -> np.ndarray:
    """(readings, VARIANTS, len(VARYING)) values of the condition-dependent columns for every variant."""
    hours = (readings["Hours"] - readings["Hours"].iloc[0]).to_numpy(dtype=float)
    out = np.zeros((len(readings), VARIANTS, len(VARYING)))
    for variant in range(VARIANTS):
        used = variant & available  # a group never recorded cannot be used
        for column, clock in ((0, rates), (2, gas_rates)):
            gap = np.concatenate([[0.0], np.diff(hours) * clock[:-1, used]])
            out[:, variant, column] = np.log1p(np.cumsum(gap) / 1000)
            out[:, variant, column + 1] = np.log1p(gap / 1000)
        out[:, variant, 4] = gas[:, used]
        for group in range(K):
            out[:, variant, 5 + group] = float(uses(used, group))
    return out


def sequences(readings: pd.DataFrame, measured: tuple[str, ...] | None = None,
              limits: dict | None = None, details: bool = False):
    """One ``WINDOW`` × features array per reading from the third onward, using only past readings.

    Indicators outside ``measured`` (default: those present in every reading) enter as zero
    with their measured flag off. The arrays use every condition group recorded. With ``details``, also
    returns the condition-dependent columns for every variant (windows, WINDOW, VARIANTS, len(VARYING)),
    the rates of both clocks at each reading for every variant (each (readings, VARIANTS)) and the recorded
    variant: ``(x, varying, rates, gas_rates, available)``.
    """
    measured = measured_signals(readings) if measured is None else tuple(measured)
    mask = np.array([signal in measured for signal in SIGNALS], dtype=float)
    past, newest = (np.nan_to_num(values) * mask for values in _network_inputs(readings, limits))
    rates, gas, gas_rates = aging_rates(readings, limits)
    available = available_variant(readings)
    varying = _varying_steps(readings, rates, gas, gas_rates, available)
    steps = np.zeros((len(readings), len(STEP_FEATURES)))
    steps[:, USED], steps[:, MEASURED] = past, mask
    steps[:, LIMIT] = limit_features(limits) * mask
    steps[:, VARYING] = varying[:, available]
    x = _windows(steps, newest)
    if not details:
        return x
    return x, _windows(varying), rates, gas_rates, available


def current_rates(readings: pd.DataFrame, limits: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Both clocks' rates (recorded conditions) at every reading from the third, to turn remaining clock time
    into hours."""
    rates, _, gas_rates = aging_rates(readings, limits)
    variant = available_variant(readings)
    return rates[MIN_READINGS - 1:, variant], gas_rates[MIN_READINGS - 1:, variant]


def variant_of(keep_conditions: np.ndarray) -> np.ndarray:
    """Variant index for (n, K) booleans saying which condition groups (temperature, voltage, rated life) to use."""
    keep_conditions = np.asarray(keep_conditions, dtype=int)
    return sum(keep_conditions[:, group] << (K - 1 - group) for group in range(K))


def hide_indicators(x: np.ndarray, keep: np.ndarray, keep_conditions: np.ndarray | None = None,
                    varying: np.ndarray | None = None) -> np.ndarray:
    """Copy of full-indicator sequences with unkept indicators zeroed and flagged as not measured.

    ``keep`` is (n, len(SIGNALS)) booleans, one row per sequence; ``keep_conditions`` (n, K) says which
    condition groups to use (default: as in ``x``), and then ``varying`` (from ``sequences(details=True)``)
    supplies the condition-dependent columns of each variant.
    """
    hidden = x.copy()
    real = hidden[:, :, -1:] == 0  # padding rows stay all zero
    keep = keep[:, None, :].astype(hidden.dtype)
    hidden[:, :, USED] *= keep
    hidden[:, :, LIMIT] *= keep
    hidden[:, :, MEASURED] = keep * real
    if keep_conditions is not None:
        if varying is None:
            raise ValueError("Hiding operating conditions needs the varying columns of every variant.")
        chosen = variant_of(keep_conditions)
        hidden[:, :, VARYING] = varying[np.arange(len(x)), :, chosen, :]
    return hidden


def no_conditions(n: int) -> np.ndarray:
    return np.zeros((n, K), dtype=bool)


def _random_condition_masks(rng: np.random.Generator, n: int) -> np.ndarray:
    """Training mix: 35% every condition recorded, 30% none, 35% each recorded with probability 1/2."""
    masks = rng.random((n, K)) < 0.5
    choice = rng.random(n)
    masks[choice < 0.35] = True
    masks[(choice >= 0.35) & (choice < 0.65)] = False
    return masks


def _subset_mask(subset) -> np.ndarray:
    return np.array([signal in subset for signal in SIGNALS])


def _random_masks(rng: np.random.Generator, n: int) -> np.ndarray:
    """Training mix: 25% all six, 15% capacitance + ESR + leakage, 60% random non-empty combinations."""
    masks = rng.random((n, len(SIGNALS))) < 0.5
    empty = ~masks.any(axis=1)
    masks[empty, rng.integers(0, len(SIGNALS), empty.sum())] = True
    choice = rng.random(n)
    masks[choice < 0.25] = True
    masks[(choice >= 0.25) & (choice < 0.40)] = _subset_mask(COMMON_SUBSET)
    return masks


class SixRULNet(nn.Module):
    """Two GRU encoders, one per mechanism, each with a head returning ordered 10th, 50th and 90th percentiles
    of log(remaining clock time + offset): wear-out on the aging clock (reading ``WEAR_COLUMNS``) and gas on the
    gas clock (reading every column). Output (n, 2, 3)."""

    def __init__(self, hidden: int = HIDDEN):
        super().__init__()
        self.rnn = nn.GRU(len(WEAR_COLUMNS), hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))
        self.gas_rnn = nn.GRU(len(STEP_FEATURES), hidden, batch_first=True)
        self.gas_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))
        self.register_buffer("wear_columns", torch.from_numpy(WEAR_COLUMNS), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        softplus = nn.functional.softplus
        out = []
        for rnn, head, inputs in ((self.rnn, self.head, x[:, :, self.wear_columns]), (self.gas_rnn, self.gas_head, x)):
            _, state = rnn(inputs)
            median, below, above = head(state[-1]).unbind(-1)
            out.append(torch.stack([median - softplus(below), median, median + softplus(above)], dim=-1))
        return torch.stack(out, dim=1)


class TrajectoryNet(nn.Module):
    """GRU encoder whose head forecasts each indicator's fraction of its limit at ``HORIZON_POINTS``
    points to end of life: 10th, 50th and 90th percentiles, the median never falling."""

    def __init__(self, hidden: int = HIDDEN):
        super().__init__()
        self.rnn = nn.GRU(len(STEP_FEATURES), hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, HORIZON_POINTS * N * 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, state = self.rnn(x)
        raw = self.head(state[-1]).view(-1, HORIZON_POINTS, N, 3)
        softplus = nn.functional.softplus
        anchor = x[:, -1, USED]  # the newest fractions (zero for unmeasured indicators)
        median = anchor[:, None, :] + torch.cumsum(softplus(raw[..., 0]), dim=1)
        return torch.stack([median - softplus(raw[..., 1]), median, median + softplus(raw[..., 2])], dim=-1)


def _future_fractions(frame: pd.DataFrame, when: np.ndarray, hours: np.ndarray, truth: dict,
                      limits: dict) -> np.ndarray:
    """True (noise-free) fractions of each limit at the times ``when``, against the measured baseline."""
    future = pd.DataFrame({signal: np.interp(when.ravel(), hours, truth[signal]) for signal in SIGNALS})
    both = pd.concat([frame.iloc[[0]][list(SIGNALS)], future], ignore_index=True)
    return current_limit_used(both, limits).to_numpy(dtype=float)[1:].reshape(*when.shape, N)


def capacitor_limits(meta: dict) -> dict:
    """A simulated capacitor's end-of-life limits, activation energies and ripple heating, as a user would enter them."""
    limits = {key[len("limit_"):]: value for key, value in meta.items() if key.startswith("limit_")}
    return {**limits, arrhenius.EA_WEAR_KEY: meta["ea_wear_ev"],
            HEATING_KEY: SIMULATED_RIPPLE_HEATING_K}


def mechanism_ends(hours: np.ndarray, truth: dict, limits: dict) -> tuple[tuple[float, bool], tuple[float, bool]]:
    """When the noise-free trajectory first meets a wear-out limit and a gas limit: ``((age, reached), ...)``
    for wear-out and gas; an end not reached within the simulated span gives that span's end, unreached."""
    limits = full_limits(limits)
    tolerance = 1e-9
    base = {name: values[0] for name, values in truth.items()}
    wear = ((100 * (1 - truth["Capacitance_uF"] / base["Capacitance_uF"]) >= limits["capacitance_loss_pct"] - tolerance)
            | (truth["ESR_ohm"] / base["ESR_ohm"] >= limits["esr_ratio"] - tolerance)
            | (truth["Leakage_uA"] / base["Leakage_uA"] >= limits["leakage_ratio"] - tolerance))
    gas = ((truth["Case_Expansion_um"] - base["Case_Expansion_um"] >= limits["expansion_um"] - tolerance)
           | (truth["H2_Generated_mL_STP"] - base["H2_Generated_mL_STP"] >= limits["h2_ml"] - tolerance)
           | (truth["Pressure_Abs_kPa"] >= limits["pressure_abs_kpa"] - tolerance))
    ends = []
    for hit in (wear, gas):
        hit = hit.copy()
        hit[0] = False
        index = np.flatnonzero(hit)
        ends.append((float(hours[index[0]]), True) if index.size else (float(hours[-1]), False))
    return ends[0], ends[1]


def _fleet_data(n: int, seed: int, prefix: str, vary_limits: bool, near_end_share: float = 0.0,
                keep_readings: bool = True) -> dict:
    """Simulated capacitors with network inputs and targets.

    ``x`` uses every condition group, ``varying`` holds the condition-dependent columns of every variant;
    ``y`` is log(remaining real hours + offset); ``y_wear`` and ``y_gas`` (examples, VARIANTS) are
    log(remaining clock time + offset) to the wear-out limits on the aging clock and to the gas limits on the
    gas clock, for each variant; ``reached`` (examples, 2) says whether each was reached in the simulated span
    (else the target is a lower bound); ``rate`` and ``gas_rate`` (examples, VARIANTS) are the clocks' rates
    at the reading, ``path`` the future fractions of each limit, and ``steady`` whether the recorded conditions
    hold until end of life (no change of operating conditions still ahead).
    """
    parts = {"x": [], "varying": [], "y": [], "y_wear": [], "y_gas": [], "reached": [], "rate": [], "gas_rate": [],
             "path": [], "steady": [], "devices": []}

    def collect(frame, meta, hours, truth):
        limits = capacitor_limits(meta)
        x, varying, rates, gas_rates, _ = sequences(frame, SIGNALS, limits, details=True)
        reading_hours = frame["Hours"].to_numpy(dtype=float)
        ages = reading_hours[MIN_READINGS - 1:]
        remaining = meta["eol_h"] - ages
        (wear_end, wear_reached), (gas_end, gas_reached) = mechanism_ends(hours, truth, limits)
        when = ages[:, None] + remaining[:, None] * HORIZON_FRACTIONS[None, :]
        one = {
            "x": x,
            # Half precision: log ages (resolution 0.4% at the oldest), the gas ratio and 0/1 flags need no more,
            # and the condition variants of every window are the largest training array.
            "varying": varying.astype(np.float16),
            "y": np.log(remaining + RUL_OFFSET_H),
            "y_wear": np.log(remaining_dose(reading_hours, rates, ages, wear_end) + RUL_OFFSET_H),
            "y_gas": np.log(remaining_dose(reading_hours, gas_rates, ages, gas_end) + RUL_OFFSET_H),
            "reached": np.tile([wear_reached, gas_reached], (len(ages), 1)),
            "rate": rates[MIN_READINGS - 1:],
            "gas_rate": gas_rates[MIN_READINGS - 1:],
            "path": _future_fractions(frame, when, hours, truth, limits),
            # Whether the conditions recorded at the reading hold until end of life: no change still ahead of it (a
            # change is recorded at the inspection where it happens, so from that reading on it is no longer ahead).
            "steady": ~((meta["change_h"] > ages) & (meta["change_h"] < meta["eol_h"])),
        }
        keep = slice(None)
        if EXAMPLES_PER_CAPACITOR and len(ages) > EXAMPLES_PER_CAPACITOR:
            # A densely inspected capacitor adds an example at only some of its readings (each still sees the
            # readings before it), so it does not outweigh the others; drawn from its name, so reproducibly.
            pick = np.random.default_rng(zlib.crc32(str(meta["Cap_ID"]).encode()))
            keep = np.sort(pick.choice(len(ages), EXAMPLES_PER_CAPACITOR, replace=False))
        count = len(one["y"][keep])
        if EXAMPLES_PER_CAPACITOR:
            # At most EXAMPLES_PER_CAPACITOR rows per capacitor, so each array is allocated once for the whole fleet
            # and filled in place: per-capacitor pieces joined at the end would need twice the memory.
            for key, value in one.items():
                if key not in filled:
                    dtype = np.float32 if key in floats else value.dtype
                    filled[key] = np.empty((n * EXAMPLES_PER_CAPACITOR, *value.shape[1:]), dtype=dtype)
                filled[key][rows[0]:rows[0] + count] = value[keep]
            rows[0] += count
        else:
            for key, value in one.items():
                parts[key].append(value[keep])
        parts["devices"] += [meta["Cap_ID"]] * count

    floats = ("x", "y", "y_wear", "y_gas", "path")
    filled, rows = {}, [0]
    measurements, meta = simulate_fleet(n, seed, prefix=prefix, vary_limits=vary_limits, on_truth=collect,
                                        near_end_share=near_end_share, keep_readings=keep_readings)
    out = {"measurements": measurements, "meta": meta, "devices": np.asarray(parts.pop("devices"))}
    if EXAMPLES_PER_CAPACITOR:
        for key, values in filled.items():
            out[key] = values[:rows[0]]
        return out
    # One array at a time, each list freed as soon as it is joined, so the large ones (the condition variants of
    # every window) never exist in more than two copies.
    for key in ("varying", "x", "y", "y_wear", "y_gas", "reached", "rate", "gas_rate", "path", "steady"):
        pieces = parts.pop(key)
        out[key] = np.concatenate([piece.astype(np.float32, copy=False) for piece in pieces]
                                  if key in floats else pieces)
        del pieces
    _release_memory()
    return out


def _release_memory() -> None:
    """Hand memory freed by the many per-capacitor arrays back to the system (glibc keeps it otherwise)."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _inputs(data: dict, keep: np.ndarray, keep_conditions: np.ndarray | None):
    """Network inputs with these indicators and condition groups, and each example's two clock rates."""
    conditions = np.ones((len(data["x"]), K), bool) if keep_conditions is None else keep_conditions
    variant = variant_of(conditions)
    x = hide_indicators(data["x"], keep, conditions, data["varying"])
    rows = np.arange(len(x))
    return x, data["rate"][rows, variant], data["gas_rate"][rows, variant]


def _real_quantiles(net: nn.Module, data: dict, keep: np.ndarray, keep_conditions: np.ndarray | None = None):
    """Inputs and percentiles of log(remaining real hours + offset) for these indicators and conditions."""
    x, rate, gas_rate = _inputs(data, keep, keep_conditions)
    return x, combine_real(_predict(net, x), rate, gas_rate)


def _pinball(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    levels = torch.tensor(QUANTILES, dtype=prediction.dtype)
    error = target[:, None] - prediction
    return torch.maximum(levels * error, (levels - 1) * error).mean()


def _mechanism_pinball(prediction: torch.Tensor, target: torch.Tensor, keep: torch.Tensor | None = None) -> torch.Tensor:
    """Pinball loss of both mechanisms' percentiles (n, 2, 3) against ``target`` (n, 4): the two clock-time
    targets, then whether each was reached; an unreached one is a lower bound, so only predictions below it
    count."""
    levels = torch.tensor(QUANTILES, dtype=prediction.dtype)
    error = target[:, :2, None] - prediction
    reached = target[:, 2:, None] > 0.5
    loss = torch.where(reached, torch.maximum(levels * error, (levels - 1) * error), levels * torch.relu(error))
    return loss.mean()


def _path_pinball(prediction: torch.Tensor, target: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Pinball loss of path quantiles, counting only the measured indicators."""
    levels = torch.tensor(QUANTILES, dtype=prediction.dtype)
    error = target[..., None] - prediction
    loss = torch.maximum(levels * error, (levels - 1) * error)
    weight = keep[:, None, :, None].to(loss.dtype).expand_as(loss)
    return (loss * weight).sum() / weight.sum()


PREDICT_CHUNK = 32768  # rows per pass: a dense test fleet in one pass needs more memory than the machine has


def _predict(net: nn.Module, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        if len(x) <= PREDICT_CHUNK:
            return net(torch.from_numpy(x)).numpy()
        return np.concatenate([net(torch.from_numpy(x[start:start + PREDICT_CHUNK])).numpy()
                               for start in range(0, len(x), PREDICT_CHUNK)])


def _limits_by_device(meta: pd.DataFrame) -> dict:
    columns = [column for column in meta if column.startswith("limit_")]
    return {row["Cap_ID"]: {column[len("limit_"):]: row[column] for column in columns}
            for row in meta.to_dict("records")}


def _trend_baseline(measurements: pd.DataFrame, meta: pd.DataFrame, subset=SIGNALS) -> np.ndarray:
    """Hours until the first measured indicator reaches its limit, extrapolating the last three readings."""
    columns = [SIGNALS.index(signal) for signal in subset]
    limits = _limits_by_device(meta)
    predictions = []
    for device, readings in measurements.groupby("Cap_ID", sort=False):
        used = limit_used(readings, limits[device]).to_numpy(dtype=float)[:, columns]
        hours = readings["Hours"].to_numpy(dtype=float)
        for end in range(MIN_READINGS - 1, len(readings)):
            recent = slice(end - 2, end + 1)
            slopes = np.polyfit(hours[recent], used[recent], 1)[0]
            current = used[end]
            with np.errstate(divide="ignore", invalid="ignore"):
                remaining = np.where(slopes > 0, (1 - current) / slopes, np.inf)
            remaining = remaining[np.isfinite(remaining)]
            predictions.append(max(float(remaining.min()), 0.0) if remaining.size else np.nan)
    return np.asarray(predictions)


def _metrics(rul: np.ndarray, low: np.ndarray, mid: np.ndarray, high: np.ndarray) -> dict:
    inside = (rul >= low) & (rul <= high)
    return {
        "predictions": int(len(rul)),
        "median_absolute_error_h": round(float(np.median(np.abs(mid - rul))), 1),
        "mean_absolute_error_h": round(float(np.mean(np.abs(mid - rul))), 1),
        "median_relative_error": round(float(np.median(np.abs(mid - rul) / np.maximum(rul, RUL_OFFSET_H))), 4),
        "interval_coverage": round(float(inside.mean()), 4),
        "median_interval_width_h": round(float(np.median(high - low)), 1),
    }


def _to_hours(values: np.ndarray) -> np.ndarray:
    return np.maximum(np.exp(values) - RUL_OFFSET_H, 0.0)


def padded_hours(q: np.ndarray, pad) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """10th, 50th and 90th percentiles in hours, the outer two widened by the calibrated ``pad`` as a factor on the
    hours themselves, so a change of operating conditions scales all three alike."""
    pad = np.asarray(pad, dtype=float)
    return _to_hours(q[:, 0]) * np.exp(-pad), _to_hours(q[:, 1]), _to_hours(q[:, 2]) * np.exp(pad)


def _targets(data: dict, key: str, conditions: np.ndarray) -> np.ndarray:
    """The target for each example. ``"mechanisms"``: both remaining clock times for the condition groups used,
    and whether each was reached (n, 4)."""
    if key == "mechanisms":
        rows, variant = np.arange(len(conditions)), variant_of(conditions)
        return np.column_stack([data["y_wear"][rows, variant], data["y_gas"][rows, variant],
                                data["reached"].astype(np.float32)]).astype(np.float32)
    return data[key]


# Without a recorded temperature, how fast a capacitor ages in real hours is unknown: it may run cool for decades or
# be overstressed for days (real overstress tests end in tens to hundreds of hours, far sooner than any simulated
# capacitor). So in training, this share of the examples with their temperature hidden has its whole time scale
# (ages, gaps and the remaining time) stretched or squeezed by a factor drawn log-uniformly from 10^-2.5 to 10^0.5,
# and the network learns to read the pace from the drift itself, not from how long simulated capacitors live.
TIME_SCALE_SHARE = 0.5
TIME_SCALE_DECADES = (-2.5, 0.5)
TIME_COLUMNS = np.array([0, 1, 2 + 3 * N, 3 + 3 * N])  # log1p(hours / 1000) of both clocks' ages and gaps


def rescale_time(x: np.ndarray, targets: np.ndarray, key: str, conditions: np.ndarray,
                 rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """``x`` and its targets with the time scale of a random ``TIME_SCALE_SHARE`` of the examples without a
    recorded temperature multiplied by a random factor (``TIME_SCALE_DECADES``); changed in place."""
    rows = np.flatnonzero(~conditions[:, 0] & (rng.random(len(x)) < TIME_SCALE_SHARE))
    if not rows.size:
        return x, targets
    scale = (10.0 ** rng.uniform(*TIME_SCALE_DECADES, rows.size)).astype(np.float32)
    times = x[rows][:, :, TIME_COLUMNS]
    x[np.ix_(rows, np.arange(x.shape[1]), TIME_COLUMNS)] = np.log1p(np.expm1(times) * scale[:, None, None])
    if key == "mechanisms":
        remaining = np.exp(targets[rows, :2]) - RUL_OFFSET_H
        targets[rows, :2] = np.log(np.maximum(remaining, 0.0) * scale[:, None] + RUL_OFFSET_H)
    return x, targets


def _training_batch(data: dict, key: str, batch: np.ndarray, keep: np.ndarray, conditions: np.ndarray, rng):
    """Network inputs and targets of these training examples (row numbers ``batch``), with their hidden indicators
    and conditions."""
    part = {name: data[name][batch] for name in ("x", "varying", "y", "y_wear", "y_gas", "reached", "path")}
    x, t = rescale_time(hide_indicators(part["x"], keep[batch], conditions[batch], part["varying"]),
                        _targets(part, key, conditions[batch]).copy(), key, conditions[batch], rng)
    return torch.from_numpy(x), torch.from_numpy(t)


def _fit(net: nn.Module, loss_fn, train_data: dict, val: dict, key: str, rng, epochs: int):
    """Adam with plateau learning-rate decay and early stopping on a fixed validation mix."""
    keep_val = _random_masks(rng, len(val["x"]))
    cond_val = _random_condition_masks(rng, len(val["x"]))
    x_v, t_v = rescale_time(hide_indicators(val["x"], keep_val, cond_val, val["varying"]),
                            _targets(val, key, cond_val).copy(), key, cond_val, rng)
    x_v, t_v, k_v = torch.from_numpy(x_v), torch.from_numpy(t_v), torch.from_numpy(keep_val)
    x_train = train_data["x"]
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=4)
    best, best_state, stale, best_epoch = math.inf, None, 0, 0
    for epoch in range(epochs):
        net.train()
        keep = _random_masks(rng, len(x_train))  # new hidden indicators and conditions every epoch
        conditions = _random_condition_masks(rng, len(x_train))
        for chunk in np.array_split(rng.permutation(len(x_train)), max(1, math.ceil(len(x_train) / TRAINING_CHUNK))):
            # Masked a chunk at a time: a masked copy of the whole training set would double its memory, and
            # masking each batch on its own is about 3x slower. Batches are drawn in the shuffled order.
            chunk = np.sort(chunk)
            x_c, t_c = _training_batch(train_data, key, chunk, keep, conditions, rng)
            k_c = torch.from_numpy(keep[chunk])
            for batch in torch.from_numpy(rng.permutation(len(chunk))).split(512):
                optimizer.zero_grad()
                loss = loss_fn(net(x_c[batch]), t_c[batch], k_c[batch])
                loss.backward()
                optimizer.step()
        net.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(net(x_v), t_v, k_v))
        scheduler.step(val_loss)
        if os.environ.get("CAPLIFE_TRAINING_LOG"):
            print(f"epoch {epoch + 1}: validation {val_loss:.5f}", file=sys.stderr, flush=True)
        if val_loss < best - 1e-5:
            best, best_state, stale, best_epoch = val_loss, {k: v.clone() for k, v in net.state_dict().items()}, 0, epoch + 1
        else:
            stale += 1
            if stale >= 12:
                break
    net.load_state_dict(best_state)
    net.eval()
    return best, best_epoch


def _conformal(scores: np.ndarray) -> float:
    """The split-conformal quantile of nonconformity scores for an ``INTERVAL_MASS`` range."""
    rank = min(math.ceil((len(scores) + 1) * INTERVAL_MASS), len(scores))
    return float(np.sort(scores)[rank - 1])


def _conformal_by_capacitor(scores: np.ndarray, devices: np.ndarray) -> float:
    """The conformal quantile over every reading, each capacitor counting equally.

    One randomly drawn reading per capacitor gives an unbiased quantile too, but which reading is drawn moves
    the 80% range by over a tenth; weighting every reading by 1 / (its capacitor's readings) removes that
    luck. The level is the usual finite-sample one for the number of capacitors."""
    _, index, counts = np.unique(devices, return_inverse=True, return_counts=True)
    weights = 1 / counts[index]
    level = min(1.0, INTERVAL_MASS * (1 + 1 / len(counts)))
    order = np.argsort(scores)
    cumulative = np.cumsum(weights[order]) / weights.sum()
    return float(scores[order][min(np.searchsorted(cumulative, level - 1e-12), len(scores) - 1)])


def _path_metrics(path: np.ndarray, truth: np.ndarray, measured: np.ndarray) -> dict:
    """Accuracy and 80% coverage of forecast paths, in fractions of each limit, per indicator."""
    out = {}
    for index, signal in enumerate(SIGNALS):
        if not measured[index]:
            continue
        low, mid, high = (path[:, :, index, q] for q in range(3))
        target = truth[:, :, index]
        out[signal] = {
            "median_abs_error_halfway": round(float(np.median(np.abs(mid[:, HORIZON_POINTS // 2 - 1]
                                                                  - target[:, HORIZON_POINTS // 2 - 1]))), 4),
            "median_abs_error_at_end_of_life": round(float(np.median(np.abs(mid[:, -1] - target[:, -1]))), 4),
            "interval_coverage": round(float(((target >= low) & (target <= high)).mean()), 4),
        }
    return out


def path_adjustment(path_net: nn.Module, cal: dict, rng: np.random.Generator) -> np.ndarray:
    """One additive range adjustment per forecast point and indicator (split-conformal).

    Every calibration reading is used, with the training mix of measured indicators and recorded
    conditions: one reading per capacitor left too few scores per point for a stable 80% range.
    """
    n = len(cal["x"])
    keep = _random_masks(rng, n)
    predicted = _predict(path_net, hide_indicators(cal["x"], keep, _random_condition_masks(rng, n), cal["varying"]))
    adjust = np.zeros((HORIZON_POINTS, N))
    for index in range(N):
        rows = keep[:, index]
        scores = np.maximum(predicted[rows, :, index, 0] - cal["path"][rows, :, index],
                            cal["path"][rows, :, index] - predicted[rows, :, index, 2])
        level = math.ceil((rows.sum() + 1) * INTERVAL_MASS) / rows.sum()
        adjust[:, index] = np.quantile(scores, min(level, 1.0), axis=0)
    return adjust


def trajectory_metrics(path_net: nn.Module, data: dict, path_adjust: np.ndarray) -> dict:
    """Forecast-path accuracy and coverage on the test fleets, with and without operating conditions."""
    metrics = {}
    for name in ("test", "test_custom"):
        test = data[name]
        for label, subset in (("all six", SIGNALS), ("capacitance, ESR, leakage", COMMON_SUBSET)):
            keep = np.tile(_subset_mask(subset), (len(test["x"]), 1))
            for suffix, conditions in (("", None), (", no operating conditions", no_conditions(len(test["x"])))):
                p = _predict(path_net, _inputs(test, keep, conditions)[0])
                p[..., 0] -= path_adjust
                p[..., 2] += path_adjust
                metrics[f"{name}, {label}{suffix}"] = _path_metrics(p, test["path"], _subset_mask(subset))
    return metrics


def _stage_pad(x: np.ndarray, far, mid, near) -> np.ndarray:
    """Each prediction's 80%-range widening by how close its nearest parameter is to a limit."""
    nearest = x[:, -1, USED].max(axis=1)
    return np.where(nearest >= NEAR_LIMIT, near, np.where(nearest >= MID_LIMIT, mid, far))


def _training_fleets(names) -> dict:
    """The simulated fleets with these names (SPLITS), inspected ``TRAINING_INSPECTIONS_PER_LIFE`` times per life;
    the training and validation fleets give at most ``TRAINING_EXAMPLES_PER_CAPACITOR`` examples per capacitor."""
    global EXAMPLES_PER_CAPACITOR
    saved = six_sim.INSPECTIONS_PER_LIFE, six_sim.INSPECTIONS_BY_RATIO, EXAMPLES_PER_CAPACITOR
    six_sim.INSPECTIONS_PER_LIFE, six_sim.INSPECTIONS_BY_RATIO = TRAINING_INSPECTIONS_PER_LIFE, True
    out = {}
    try:
        for name, (n, fleet_seed, vary, near) in SPLITS.items():
            if name in names:
                # Calibration and test capacitors give an example at every reading, as the app predicts at each.
                EXAMPLES_PER_CAPACITOR = TRAINING_EXAMPLES_PER_CAPACITOR if name in ("train", "validation") else None
                # The training fleet's readings themselves (a gigabyte at this size) are not needed.
                out[name] = _fleet_data(n, fleet_seed, name[:3].upper() + ("C" if name == "test_custom" else ""),
                                        vary, near, keep_readings=name != "train")
        return out
    finally:
        six_sim.INSPECTIONS_PER_LIFE, six_sim.INSPECTIONS_BY_RATIO, EXAMPLES_PER_CAPACITOR = saved


def train(output: Path, seed: int = 7, epochs: int = 80, hidden: int = HIDDEN) -> dict:
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    data = _training_fleets(SPLITS)
    train_data, val = data["train"], data["validation"]
    rng = np.random.default_rng(seed)

    net = SixRULNet(hidden)
    best, best_epoch = _fit(net, _mechanism_pinball, train_data, val, "mechanisms", rng, epochs)
    path_net = TrajectoryNet(hidden)
    path_best, path_epoch = _fit(path_net, _path_pinball, train_data, val, "path", rng, epochs)
    x_train = train_data["x"]
    train_used = x_train[:, :, USED][x_train[:, :, -1] == 0]
    training = {
        "hidden": hidden,
        "model": f"SixRULNet GRU, hidden {hidden}, quantile outputs (10th, 50th, 90th percentile) for two "
                 "mechanisms: remaining time to the wear-out limits on the aging clock (wear-out Arrhenius, 105 °C "
                 "reference, square of the voltage ratio, rated life) and to the gas limits on the gas clock (the same "
                 "Arrhenius and rated life, times the voltage ratio); each over its clock rate, whichever comes "
                 "first; trained with randomly hidden indicators and operating conditions, random end-of-life "
                 "limits and activation energies",
        "trajectory_model": f"TrajectoryNet GRU, hidden {hidden}: 10th, 50th and 90th percentiles of each "
                            f"indicator's fraction of its limit at {HORIZON_POINTS} points to end of life",
        "training_seed": seed, "best_epoch": best_epoch, "validation_pinball": round(best, 5),
        "trajectory_best_epoch": path_epoch, "trajectory_validation_pinball": round(path_best, 5),
        "limit_used_training_range": {
            "min": [round(float(v), 4) for v in train_used.min(axis=0)],
            "max": [round(float(v), 4) for v in train_used.max(axis=0)],
        },
    }
    metadata = calibrate_and_test(net, path_net, data, rng, training)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), output / "model.pt")
    torch.save(path_net.state_dict(), output / "trajectory.pt")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def recalibrate(output: Path, seed: int = 7) -> dict:
    """Calibrate and test the saved networks again (new calibration rules), without retraining them."""
    old = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    net, path_net = SixRULNet(old["hidden"]), TrajectoryNet(old["hidden"])
    net.load_state_dict(torch.load(output / "model.pt", map_location="cpu", weights_only=True))
    path_net.load_state_dict(torch.load(output / "trajectory.pt", map_location="cpu", weights_only=True))
    net.eval()
    path_net.eval()
    configure_window(old)
    data = _training_fleets([name for name in SPLITS if name not in ("train", "validation")])
    keys = ("hidden", "model", "trajectory_model", "training_seed", "best_epoch", "validation_pinball",
            "trajectory_best_epoch", "trajectory_validation_pinball", "limit_used_training_range")
    metadata = calibrate_and_test(net, path_net, data, np.random.default_rng(seed), {key: old[key] for key in keys},
                                  {name: old["fleets"][name] for name in ("train", "validation")})
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def calibrate_and_test(net: nn.Module, path_net: nn.Module, data: dict, rng: np.random.Generator, training: dict,
                       fleets: dict | None = None) -> dict:
    """The 80% ranges' calibration and every test result, as the model's metadata."""
    # Conformalized quantile regression for every combination of measured indicators, separately by how close
    # the nearest parameter is to its limit (below 80%, 80-95%, within 5%), over every calibration reading with
    # each capacitor counting equally (see _conformal_by_capacitor).
    cal = data["calibration"]
    # A prediction is the remaining life if the recorded conditions hold, so the ranges are calibrated and scored on
    # readings whose conditions do hold until end of life. A change nobody planned cannot be foreseen: with the
    # readings that have one still ahead in the mix, the range held a steady capacitor's life about 91% of the time
    # instead of 80% (and an unforeseen change's about 30%); how often it holds then is reported separately.
    steady_cal = cal["steady"]
    # Each capacitor is scored with all operating conditions recorded, with temperature and voltage but no rated
    # life, and with none, and each case has its own calibration (Mondrian by conditions): with a recorded
    # temperature, time runs in equivalent aging hours and the errors differ from those in real hours.
    adjustments, mid_adjustments, near_adjustments = {}, {}, {}
    bare_adjustments, bare_mid_adjustments, bare_near_adjustments = {}, {}, {}
    lifeless_adjustments, lifeless_mid_adjustments, lifeless_near_adjustments = {}, {}, {}
    by_subset, custom_by_subset, bare_by_subset, lifeless_by_subset = {}, {}, {}, {}
    n_cal = len(cal["x"])
    without_life = lambda n: np.tile(np.array([True, True, False]), (n, 1))
    for subset in SUBSETS:
        keep = np.tile(_subset_mask(subset), (n_cal, 1))
        key = subset_key(subset)
        stages = {}
        for case, conditions, stores in (
                ("all", None, (adjustments, mid_adjustments, near_adjustments)),
                ("none", no_conditions(n_cal), (bare_adjustments, bare_mid_adjustments, bare_near_adjustments)),
                ("no_life", without_life(n_cal), (lifeless_adjustments, lifeless_mid_adjustments,
                                                   lifeless_near_adjustments))):
            x_cal, q_cal = _real_quantiles(net, cal, keep, conditions)
            y_cal = cal["y"]
            scores = np.maximum(q_cal[:, 0] - y_cal, y_cal - q_cal[:, 2])
            nearest = x_cal[:, -1, USED].max(axis=1)
            near, mid = nearest >= NEAR_LIMIT, (nearest >= MID_LIMIT) & (nearest < NEAR_LIMIT)
            far = ~near & ~mid & steady_cal
            near, mid = near & steady_cal, mid & steady_cal
            devices = cal["devices"]
            adjustment = _conformal_by_capacitor(scores[far], devices[far])
            mid_adjustment = _conformal_by_capacitor(scores[mid], devices[mid]) if mid.sum() >= 30 else adjustment
            near_adjustment = (_conformal_by_capacitor(scores[near], devices[near]) if near.sum() >= 30
                               else mid_adjustment)
            for store, value in zip(stores, (adjustment, mid_adjustment, near_adjustment)):
                store[key] = round(value, 6)
            stages[case] = (adjustment, mid_adjustment, near_adjustment)
        for name, store, case in (("test", by_subset, "all"), ("test_custom", custom_by_subset, "all"),
                                  ("test", bare_by_subset, "none"), ("test", lifeless_by_subset, "no_life")):
            test = data[name]
            n_test = len(test["x"])
            conditions = {"all": None, "none": no_conditions(n_test), "no_life": without_life(n_test)}[case]
            x_test, q = _real_quantiles(net, test, np.tile(_subset_mask(subset), (n_test, 1)), conditions)
            pad = _stage_pad(x_test, *stages[case])
            steady = test["steady"]
            store[key] = _metrics(np.exp(test["y"][steady]) - RUL_OFFSET_H,
                                  *(hours[steady] for hours in padded_hours(q, pad)))
            if name == "test" and case == "all" and key == subset_key(SIGNALS):
                unplanned = _metrics(np.exp(test["y"][~steady]) - RUL_OFFSET_H,
                                     *(hours[~steady] for hours in padded_hours(q, pad)))

    path_adjust = path_adjustment(path_net, cal, rng)
    path_metrics = trajectory_metrics(path_net, data, path_adjust)

    # Accuracy by how close the nearest parameter already is to its limit (random-limit test capacitors).
    custom = data["test_custom"]
    q = _real_quantiles(net, custom, np.ones((len(custom["x"]), N), bool))[1]
    full = subset_key(SIGNALS)
    nearest = custom["x"][:, -1, USED].max(axis=1)
    adjustment = _stage_pad(custom["x"], adjustments[full], mid_adjustments[full], near_adjustments[full])
    by_closeness = {}
    for low_edge, high_edge in ((0.0, MID_LIMIT), (MID_LIMIT, NEAR_LIMIT), (NEAR_LIMIT, 1.0)):
        rows = (nearest >= low_edge) & (nearest < high_edge) & custom["steady"]
        by_closeness[f"{low_edge:.2f}-{high_edge:.2f}"] = _metrics(
            np.exp(custom["y"][rows]) - RUL_OFFSET_H, *padded_hours(q[rows], adjustment[rows]))

    baselines = {}
    test = data["test"]
    rul = np.exp(test["y"]) - RUL_OFFSET_H
    for subset in BASELINE_SUBSETS:
        trend = _trend_baseline(test["measurements"], test["meta"], subset)
        available = np.isfinite(trend) & test["steady"]  # the same readings the network is scored on
        baselines[subset_key(subset)] = {
            "predictions_with_estimate": int(available.sum()),
            "median_absolute_error_h": round(float(np.median(np.abs(trend[available] - rul[available]))), 1),
        }
    fleet_info = {name: {"capacitors": n, "seed": fleet_seed, "limits": "random" if vary else "default",
                         "near_end_share": near, "predictions": int(len(data[name]["y"]))}
                  for name, (n, fleet_seed, vary, near) in SPLITS.items() if name in data}
    return {
        **{key: training[key] for key in ("hidden", "model")},
        "conditions": list(CONDITIONS), "condition_groups": list(CONDITION_GROUPS),
        "condition_training_ranges": CONDITION_TRAINING_RANGES,
        "rated_life_training_range_h": RATED_LIFE_TRAINING_RANGE,
        "temperature_law": {"kind": "Arrhenius", "wear_reference_c": arrhenius.WEAR_REFERENCE_C,
                            "activation_defaults_ev": arrhenius.ACTIVATION_DEFAULTS,
                            "activation_training_ranges_ev": arrhenius.ACTIVATION_RANGES,
                            "voltage_exponent": arrhenius.VOLTAGE_EXPONENT,
                            "reference_rated_life_h": arrhenius.REFERENCE_LIFE_H,
                            "life_limit_h": {"p10": arrhenius.LIFE_LIMIT_H[0], "median": arrhenius.LIFE_LIMIT_H[1],
                                             "p90": arrhenius.LIFE_LIMIT_H[2]},
                            "mechanisms": {"wear-out": {"limits": list(WEAR_SIGNALS),
                                                        "clock": "wear-out Arrhenius (105 °C reference) x (V/Vr)^2 "
                                                                 "x 4,000 h / rated life"},
                                           "gas": {"limits": list(GAS_SIGNALS),
                                                   "clock": "the same Arrhenius x V/Vr x 4,000 h / rated life"}}},
        "trajectory_model": training["trajectory_model"],
        "training_data": "Simulated capacitors from caplife.six_sim; not real measurements",
        "signals": list(SIGNALS), "step_features": list(STEP_FEATURES), "window": WINDOW, "recent_readings": RECENT_READINGS,
        "training_inspections_per_life": list(TRAINING_INSPECTIONS_PER_LIFE),
        "training_examples_per_capacitor": TRAINING_EXAMPLES_PER_CAPACITOR,
        "min_readings": MIN_READINGS, "rul_offset_h": RUL_OFFSET_H, "horizon_points": HORIZON_POINTS,
        "eol_limits": EOL_LIMITS, "limit_ranges": LIMIT_RANGES, "interval_mass": INTERVAL_MASS,
        "conformal_adjustment_log": adjustments[full],
        "conformal_adjustment_log_by_subset": adjustments,
        "mid_limit_fraction": MID_LIMIT,
        "conformal_adjustment_log_mid_by_subset": mid_adjustments,
        "near_limit_fraction": NEAR_LIMIT,
        "conformal_adjustment_log_near_limit_by_subset": near_adjustments,
        "conformal_adjustment_log_without_conditions_by_subset": bare_adjustments,
        "conformal_adjustment_log_mid_without_conditions_by_subset": bare_mid_adjustments,
        "conformal_adjustment_log_near_limit_without_conditions_by_subset": bare_near_adjustments,
        "conformal_adjustment_log_without_rated_life_by_subset": lifeless_adjustments,
        "conformal_adjustment_log_mid_without_rated_life_by_subset": lifeless_mid_adjustments,
        "conformal_adjustment_log_near_limit_without_rated_life_by_subset": lifeless_near_adjustments,
        "trajectory_conformal_adjustment": np.round(path_adjust, 6).tolist(),
        "fleets": {**(fleets or {}), **fleet_info},
        **{key: training[key] for key in ("training_seed", "best_epoch", "validation_pinball", "trajectory_best_epoch",
                                          "trajectory_validation_pinball", "limit_used_training_range")},
        "test_metrics": {"neural_calibrated": by_subset[full], "trend_baseline": baselines[full],
                         "neural_calibrated_custom_limits": custom_by_subset[full],
                         "neural_calibrated_without_conditions": bare_by_subset[full],
                         "neural_calibrated_without_rated_life": lifeless_by_subset[full],
                         "neural_calibrated_unplanned_change_ahead": unplanned},
        "test_scope": "readings whose recorded operating conditions hold until end of life; "
                      "neural_calibrated_unplanned_change_ahead: the others (a change nobody planned)",
        "test_metrics_by_subset": by_subset,
        "test_metrics_by_subset_without_conditions": bare_by_subset,
        "test_metrics_by_subset_without_rated_life": lifeless_by_subset,
        "test_metrics_by_subset_custom_limits": custom_by_subset,
        "trend_baseline_by_subset": baselines,
        "trajectory_test_metrics": path_metrics,
        "test_metrics_custom_limits_by_closeness_to_limit": by_closeness,
        "end_of_life_causes_in_test_fleet": test["meta"]["eol_cause"].str.split(", ").str[0]
        .value_counts().to_dict(),
    }


class SixRULModel:
    """Loaded models plus the health, remaining-life and trend calculations the app shows."""

    def __init__(self, artifact_dir: Path):
        self.metadata = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
        configure_window(self.metadata)
        hidden = self.metadata.get("hidden", HIDDEN)
        self.net = SixRULNet(hidden)
        self.net.load_state_dict(torch.load(artifact_dir / "model.pt", map_location="cpu", weights_only=True))
        self.net.eval()
        self.path_net = TrajectoryNet(hidden)
        self.path_net.load_state_dict(torch.load(artifact_dir / "trajectory.pt", map_location="cpu",
                                                 weights_only=True))
        self.path_net.eval()
        self.path_adjust = np.asarray(self.metadata["trajectory_conformal_adjustment"])
        self.adjustments = self.metadata["conformal_adjustment_log_by_subset"]
        self.near_adjustments = self.metadata.get("conformal_adjustment_log_near_limit_by_subset", self.adjustments)
        self.near_limit = self.metadata.get("near_limit_fraction", NEAR_LIMIT)
        # Models calibrated before the 80-95% stage had its own widening use the far one there.
        self.mid_adjustments = self.metadata.get("conformal_adjustment_log_mid_by_subset", self.adjustments)
        self.mid_limit = self.metadata.get("mid_limit_fraction", self.near_limit)
        # Separate calibration for histories without operating conditions (older models: the same one).
        self.bare_adjustments = tuple(
            self.metadata.get(f"conformal_adjustment_log{stage}_without_conditions_by_subset", fallback)
            for stage, fallback in (("", self.adjustments), ("_mid", self.mid_adjustments),
                                    ("_near_limit", self.near_adjustments)))
        self.lifeless_adjustments = tuple(
            self.metadata.get(f"conformal_adjustment_log{stage}_without_rated_life_by_subset", fallback)
            for stage, fallback in zip(("", "_mid", "_near_limit"), self.bare_adjustments))
        self.train_max = np.asarray(self.metadata["limit_used_training_range"]["max"])

    def metrics_for(self, measured, with_conditions: bool = True) -> dict:
        """Test-fleet accuracy for this combination of measured indicators, with or without conditions."""
        key = "test_metrics_by_subset" if with_conditions else "test_metrics_by_subset_without_conditions"
        return self.metadata.get(key, self.metadata["test_metrics_by_subset"])[subset_key(measured)]

    @staticmethod
    def _prepare(readings: pd.DataFrame, measured) -> tuple[pd.DataFrame, tuple[str, ...]]:
        readings = readings.sort_values("Hours").reset_index(drop=True)
        measured = measured_signals(readings) if measured is None else tuple(measured)
        if not measured:
            raise ValueError("Supply at least one of the six indicators in every reading.")
        ratio_based = [signal for signal in ("Capacitance_uF", "ESR_ohm", "Leakage_uA") if signal in measured]
        if (readings.loc[0, ratio_based] <= 0).any():
            raise ValueError("The first reading needs positive capacitance, ESR and leakage current "
                             "(where measured) to serve as a baseline.")
        return readings, measured

    def real_quantiles(self, readings: pd.DataFrame, measured, limits) -> np.ndarray:
        """Percentiles of log(remaining real hours + offset) at every reading from the third, before calibration:
        each mechanism's remaining clock time over its Arrhenius clock rate at that reading, whichever is first."""
        configure_window(self.metadata)  # another loaded model may have set a different window
        q = _predict(self.net, sequences(readings, measured, limits))
        return combine_real(q, *current_rates(readings, limits))

    def limit_hours(self, readings: pd.DataFrame, measured, limits: dict | None, finish) -> np.ndarray:
        """Remaining hours (n, 3: the 10th, 50th and 90th percentiles) at every reading from the third for these
        limits, monotone in every end-of-life limit (``limit_envelope``). ``finish(q, nearest)`` turns the
        network's percentiles of log(remaining real hours + offset) and the largest fraction of a limit used
        into hours (calibration): for several limit settings at once, the rows (m, 3) and (m,) setting by
        setting, each setting's rows the readings from the third.

        Wear-out ends at the capacitance, ESR or leakage limit and the gas mechanism at the case-expansion, H2 or
        pressure limit, so each mechanism is predicted with the other's limits at their defaults: the gas
        limits cannot move the time to wear-out, nor the reverse. An end-of-life limit only rescales its
        indicator's fraction of the limit used (cleaning and holding the worst level commute with that) and sets
        the network's limit input, so the inputs for every limit follow from those for the default limits,
        and the network runs once for all of them."""
        configure_window(self.metadata)
        measured = tuple(measured)
        full = full_limits(limits)
        others = {**full, **EOL_LIMITS}  # activation energies and ripple heating stay the user's
        mask = np.array([signal in measured for signal in SIGNALS], dtype=float)
        columns = [SIGNALS.index(signal) for signal in measured]
        default = _allowance(EOL_LIMITS)

        def scale(own: dict) -> np.ndarray:
            given = _allowance(full_limits(own))
            return np.array([default[signal] / given[signal] for signal in SIGNALS], dtype=np.float32)

        def axes_of(signals):
            return [(LIMIT_KEYS[signal], *_limit_axis(LIMIT_KEYS[signal], full[LIMIT_KEYS[signal]]))
                    for signal in signals if signal in measured
                    and not np.isclose(full[LIMIT_KEYS[signal]], EOL_LIMITS[LIMIT_KEYS[signal]])]

        def settings(axes):
            return [{**others, **dict(zip((key for key, _, _ in axes), values))}
                    for values in product(*(points for _, points, _ in axes))]

        wear_axes, gas_axes = axes_of(WEAR_SIGNALS), axes_of(GAS_SIGNALS)
        wear, gas = settings(wear_axes), settings(gas_axes)
        base = sequences(readings, measured, others)
        real = base[:, :, -1:] == 0  # not padding
        x = []
        for own in wear + gas:
            inputs = base.copy()
            inputs[:, :, USED] *= scale(own)
            inputs[:, :, LIMIT] = np.where(real, (limit_features(own) * mask).astype(np.float32), 0.0)
            x.append(inputs)
        q = _predict(self.net, np.concatenate(x)).reshape(len(x), len(base), 2, len(QUANTILES))
        rate, gas_rate = current_rates(readings, others)
        wear_q = [to_real_log(value[:, 0], rate) for value in q[:len(wear)]]
        gas_q = [to_real_log(value[:, 1], gas_rate) for value in q[len(wear):]]
        newest = np.nan_to_num(_network_inputs(readings, others)[1][MIN_READINGS - 1:])

        def nearest(settings, signals):  # (settings, readings): the largest fraction used among ``signals``
            own = [index for index in columns if SIGNALS[index] in signals]
            if not own:
                return np.full((len(settings), len(newest)), -np.inf)
            scales = np.stack([scale(setting) for setting in settings])[:, None, own]
            return (newest[None, :, own] * scales).max(axis=2)

        # Every pairing of a wear-out setting with a gas setting: whichever mechanism ends first.
        q = np.minimum(np.stack(wear_q)[:, None], np.stack(gas_q)[None])
        used = np.maximum(nearest(wear, WEAR_SIGNALS)[:, None], nearest(gas, GAS_SIGNALS)[None])
        values = finish(q.reshape(-1, q.shape[-1]), used.reshape(-1))
        axes = wear_axes + gas_axes
        values = values.reshape(*(len(points) for _, points, _ in axes), len(newest), values.shape[-1])
        return limit_envelope(values, [(points, weight) for _, points, weight in axes])

    def calibrated_hours(self, readings: pd.DataFrame, measured):
        """``finish`` for ``limit_hours``: the calibrated 80% range and median in hours."""
        key = subset_key(measured)
        return lambda q, nearest: np.column_stack(padded_hours(q, self.interval_pad(readings, key, nearest)))

    def interval_pad(self, readings: pd.DataFrame, key: str, nearest: np.ndarray) -> np.ndarray:
        """The calibrated widening of each 80% range in log space, by how close the nearest parameter is to its
        limit and by which operating conditions the history records (with some but not all: the wider)."""
        def stage(far, mid, near):
            return np.where(nearest >= self.near_limit, near[key],
                            np.where(nearest >= self.mid_limit, mid[key], far[key]))
        recorded = stage(self.adjustments, self.mid_adjustments, self.near_adjustments)
        variant = available_variant(readings)
        if variant == ALL_RECORDED:
            return recorded
        lifeless = stage(*self.lifeless_adjustments)
        if variant == NO_RATED_LIFE:
            return lifeless
        bare = stage(*self.bare_adjustments)
        return bare if variant == 0 else np.maximum(np.maximum(recorded, lifeless), bare)

    def assess(self, readings: pd.DataFrame, measured: tuple[str, ...] | None = None,
               limits: dict | None = None, cap: bool = True) -> pd.DataFrame:
        """Health and remaining life at every reading from the third onward, each using only past readings.

        Only the ``measured`` indicators (default: those present in every reading) are used; the
        health columns of the others are NaN. ``limits`` are the user's end-of-life limits
        (defaults for any not given). ``cap=False`` leaves out the age limit, for a caller that applies it
        itself (``operating_conditions.as_if_always``).
        """
        readings, measured = self._prepare(readings, measured)
        used = limit_used(readings, limits)[list(measured)]
        seen = pd.DataFrame(_network_inputs(readings, limits)[1], columns=SIGNALS)[list(measured)]  # newest inputs
        key = subset_key(measured)
        columns = [SIGNALS.index(signal) for signal in measured]
        rows = []
        if len(readings) >= MIN_READINGS:
            # A looser limit never shortens the remaining life, nor a tighter one lengthens it.
            hours = self.limit_hours(readings, measured, limits, self.calibrated_hours(readings, measured))
            low, mid, high = hours[:, 0], hours[:, 1], hours[:, 2]
            if cap:
                low, mid, high = cap_at_life_limit(readings["Hours"].to_numpy(dtype=float)[MIN_READINGS - 1:],
                                                   low, mid, high)
        for index in range(len(readings)):
            fractions = used.iloc[index]
            row = {"Hours": float(readings.loc[index, "Hours"])}
            for signal in SIGNALS:
                row[f"{signal}_health_pct"] = (float(100 * np.clip(1 - fractions[signal], 0, 1))
                                               if signal in measured else np.nan)
            # Until remaining life can be predicted, the lowest parameter health; see below for after.
            row["Overall_health_pct"] = min(row[f"{signal}_health_pct"] for signal in measured)
            row["Limiting_indicator"] = INDICATOR_LABELS[fractions.idxmax()]
            reached = bool((fractions >= 1 - 1e-9).any())
            row["End_of_life_reached"] = reached
            k = index - (MIN_READINGS - 1)
            if k >= 0 and not reached:
                row.update({"RUL_low_h": low[k], "RUL_median_h": mid[k], "RUL_high_h": high[k]})
                row["Outside_training_range"] = bool(
                    (seen.iloc[index].to_numpy() > self.train_max[columns] * 1.1).any())
            elif reached:
                row.update({"RUL_low_h": 0.0, "RUL_median_h": 0.0, "RUL_high_h": 0.0, "Outside_training_range": False})
            if reached:
                row["Overall_health_pct"] = 0.0
            elif "RUL_median_h" in row:
                # The share of the capacitor's whole life still ahead: remaining life over the predicted end-of-life
                # age. Like remaining life, it moves with the operating conditions.
                total = row["Hours"] + row["RUL_median_h"]
                row["Overall_health_pct"] = float(100 * row["RUL_median_h"] / total) if total > 0 else 100.0
            rows.append(row)
        return pd.DataFrame(rows)

    def forecast(self, readings: pd.DataFrame, remaining_h: float, measured: tuple[str, ...] | None = None,
                 limits: dict | None = None) -> pd.DataFrame:
        """Each measured indicator's forecast path from the latest reading to end of life.

        ``remaining_h`` (the predicted median remaining life) sets the time axis: the network gives
        each indicator's value at 10%, 20%, ..., 100% of it, as an 80% range and a median, starting
        from the latest reading's level (the worst level held, since damage does not heal).
        """
        readings, measured = self._prepare(readings, measured)
        if len(readings) < MIN_READINGS:
            raise ValueError(f"A forecast needs at least {MIN_READINGS} readings.")
        configure_window(self.metadata)
        x = sequences(readings, measured, limits)[-1:]
        path = _predict(self.path_net, x)[0]  # (points, indicators, quantiles) in fractions of limits
        path[..., 0] -= self.path_adjust
        path[..., 2] += self.path_adjust
        start = x[0, -1, USED]
        last_h = float(readings["Hours"].iloc[-1])
        hours = np.concatenate([[last_h], last_h + remaining_h * HORIZON_FRACTIONS])
        baseline = readings.iloc[0]
        rows = []
        for signal in measured:
            index = SIGNALS.index(signal)
            low = np.concatenate([[start[index]], np.maximum(path[:, index, 0], start[index])])
            mid = np.concatenate([[start[index]], path[:, index, 1]])
            high = np.concatenate([[start[index]], path[:, index, 2]])
            for when, fractions in zip(hours, zip(low, mid, high)):
                values = [value_at_fraction(signal, baseline, f, limits) for f in fractions]
                rows.append({"Hours": when, "signal": signal, "fraction_median": fractions[1],
                             "low": min(values), "median": values[1], "high": max(values)})
        return pd.DataFrame(rows)


def example_fleet(seed: int = 2027, devices_per_cause: int = 2) -> tuple[pd.DataFrame, dict]:
    """Simulated capacitors observed part of the way to end of life, and their true end-of-life ages.

    Two capacitors per end-of-life cause are taken from a larger simulated fleet (among those that reach end of
    life within the age limit), each cut off at a different stage of its life, so the example shows every failure
    mode and a range of health.
    """
    measurements, meta = simulate_fleet(300, seed, prefix="POOL")  # about 1 in 9 end by gas: enough of each gas cause
    # Only capacitors that wear out within the age limit: the simulator has none, so its cool ones last centuries.
    meta = meta.loc[meta["eol_h"] <= arrhenius.LIFE_LIMIT_H[0]]
    meta = meta.assign(cause=meta["eol_cause"].str.split(", ").str[0])
    chosen = pd.concat([meta.loc[meta["cause"].eq(cause)].head(devices_per_cause)
                        for cause in EOL_CAUSES])
    stages = np.random.default_rng(seed).permutation(np.linspace(0.35, 0.9, len(chosen)))
    kept, truth = [], {}
    for number, (row, stage) in enumerate(zip(chosen.itertuples(index=False), stages), start=1):
        name = f"DEMO_{number:02d}"
        readings = measurements.loc[measurements["Cap_ID"].eq(row.Cap_ID)]
        part = readings.loc[readings["Hours"] <= row.eol_h * stage]
        part = part if len(part) >= MIN_READINGS + 2 else readings.iloc[:MIN_READINGS + 2]
        kept.append(part.assign(Cap_ID=name))
        truth[name] = {"eol_h": row.eol_h, "eol_cause": row.eol_cause}
    return pd.concat(kept, ignore_index=True), truth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("artifacts/six_rul"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--recalibrate", action="store_true",
                        help="calibrate and test the saved networks again, without retraining them")
    args = parser.parse_args()
    metadata = recalibrate(args.output, args.seed) if args.recalibrate else train(args.output, args.seed)
    print(json.dumps(metadata["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
