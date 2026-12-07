"""Operating conditions on the RUL page: what was recorded, how stressful it is, and planned changes.

The RUL networks read the conditions recorded with each reading (see ``caplife.six_rul``) and take
those of the newest reading to hold from then on. A planned change is therefore entered by replacing
the newest reading's conditions; nothing else in the history changes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from caplife import arrhenius
from caplife.six_rul import CONDITION_LABELS, condition_values, conditions_outside_training, full_limits
from caplife.six_sim import CONDITION_COLUMNS, HEATING_KEY, RATED_TEMP_C, frequency_multiplier, ripple_heating

# Inputs for planned conditions: column, label, unit, step.
# What the capacitor runs at, then its datasheet ratings: the page shows them as two rows, each rating under the
# operating value it limits.
PLANNED_INPUTS = (
    ("Ambient_C", "Ambient temperature", "°C", 1.0),
    ("Voltage_V", "Applied voltage", "V", 1.0),
    ("Ripple_A", "Ripple current", "A", 0.05),
    ("Ripple_Hz", "Operating frequency", "Hz", 100.0),
    ("Rated_Temp_C", "Rated temperature", "°C", 5.0),
    ("Rated_V", "Rated voltage", "V", 1.0),
    ("Rated_Ripple_A", "Rated ripple current", "A", 0.05),
    ("Rated_Life_h", "Rated life", "h", 1000.0),
)
PLANNED_ROW = 4  # boxes per row on the page


AMBIENT_ABOVE_RATING = ("Ambient {ambient:.0f} °C{estimated} is above the {rated:.0f} °C rated temperature. A datasheet's "
                        "rated temperature is the air around the capacitor, and no datasheet allows running it in hotter "
                        "air: this is outside the part's specification, not just a shorter life. Aging is therefore taken "
                        f"to speed up far more steeply there: a further 2× for every {arrhenius.ABOVE_RATING_DOUBLING_K:g} °C "
                        f"of ambient above the rating (about {2 ** (1 / arrhenius.ABOVE_RATING_DOUBLING_K):.2f}× per °C), "
                        "here {factor:.1f} times faster than the Arrhenius law alone.")


def rated_temperature(values: pd.Series | dict) -> float:
    """A capacitor's rated temperature from its conditions (the datasheet value), 105 °C if not given."""
    rated = float(values.get("Rated_Temp_C", np.nan))
    return rated if np.isfinite(rated) and rated > 0 else RATED_TEMP_C


def ambient_above_rating(ambient: float, rated: float = RATED_TEMP_C, estimated: bool = False) -> str:
    """The judgement of an ambient temperature above the rating, with the extra aging speed-up it brings."""
    return AMBIENT_ABOVE_RATING.format(ambient=ambient, rated=rated, factor=float(arrhenius.above_rating(ambient, rated)),
                                       estimated=" (estimated from the core temperature)" if estimated else "")


def recorded_columns(readings: pd.DataFrame) -> list[str]:
    """Condition columns with at least one value."""
    return [column for column in CONDITION_COLUMNS if column in readings and readings[column].notna().any()]


def latest(readings: pd.DataFrame) -> pd.Series:
    """Each condition column's latest recorded value (NaN when never recorded)."""
    return pd.Series({column: (pd.to_numeric(readings[column], errors="coerce").dropna().iloc[-1]
                               if column in recorded_columns(readings) else np.nan)
                      for column in CONDITION_COLUMNS})


def _heating(ripple_a: float, rated_a: float, hz: float, heating_k: float) -> float:
    if not all(np.isfinite(value) for value in (ripple_a, rated_a, hz)) or rated_a <= 0:
        return np.nan
    return float(ripple_heating(ripple_a / rated_a, hz, heating_k))


def _heating_k(limits: dict | None) -> float:
    return float(full_limits(limits)[HEATING_KEY])


def planned_core(recorded: pd.Series, planned: dict, limits: dict | None = None) -> float:
    """Core temperature under planned conditions, from the recorded one (NaN if none was recorded).

    The recorded core temperature moves with the ambient temperature and with the change in ripple
    heating (the series' heating at the rated ripple current in ``limits``, default 5 K; less at higher
    frequencies). Where no ambient temperature was recorded, the ambient it ran in is taken as the recorded
    core temperature less its ripple heating, so a planned ambient temperature still moves the core.
    """
    heating_k = _heating_k(limits)
    core = recorded.get("Core_C", np.nan)
    if not np.isfinite(core):
        return np.nan
    value = lambda column: planned.get(column, recorded.get(column, np.nan))
    before = _heating(recorded.get("Ripple_A", np.nan), recorded.get("Rated_Ripple_A", np.nan),
                      recorded.get("Ripple_Hz", np.nan), heating_k)
    after = _heating(value("Ripple_A"), value("Rated_Ripple_A"), value("Ripple_Hz"), heating_k)
    ambient_before = recorded.get("Ambient_C", np.nan)
    if not np.isfinite(ambient_before):
        ambient_before = core - (before if np.isfinite(before) else 0.0)
    ambient_change = value("Ambient_C") - ambient_before
    core = core + (ambient_change if np.isfinite(ambient_change) else 0.0)
    if np.isfinite(before) and np.isfinite(after):
        core += after - before
    return float(core)


def _core_estimate(values: pd.Series | dict, heating_k: float) -> float:
    """Recorded core temperature, else ambient plus ripple heating (or ambient alone)."""
    core = values.get("Core_C", np.nan)
    if np.isfinite(core):
        return float(core)
    ambient = values.get("Ambient_C", np.nan)
    heating = _heating(values.get("Ripple_A", np.nan), values.get("Rated_Ripple_A", np.nan),
                       values.get("Ripple_Hz", np.nan), heating_k)
    return float(ambient + (heating if np.isfinite(heating) else 0.0))


def ambient_estimate(values: pd.Series | dict, limits: dict | None = None) -> tuple[float, bool]:
    """The ambient temperature, and whether it was estimated: recorded, else the recorded core temperature less its
    ripple heating (the core alone without a ripple record). NaN when neither is known."""
    ambient = float(values.get("Ambient_C", np.nan))
    if np.isfinite(ambient):
        return ambient, False
    core = float(values.get("Core_C", np.nan))
    heating = _heating(values.get("Ripple_A", np.nan), values.get("Rated_Ripple_A", np.nan),
                       values.get("Ripple_Hz", np.nan), _heating_k(limits))
    return core - (heating if np.isfinite(heating) else 0.0), np.isfinite(core)


def _wear(core: float, values: pd.Series | dict, limits: dict | None) -> float:
    """Wear-out acceleration at a core temperature: Arrhenius, and the speed-up with the ambient above the rating."""
    return float(arrhenius.wear_acceleration(core, full_limits(limits)[arrhenius.EA_WEAR_KEY],
                                             ambient_estimate(values, limits)[0], rated_temperature(values)))


def _rated_life(values: pd.Series | dict) -> float:
    life = float(values.get("Rated_Life_h", np.nan))
    return life if np.isfinite(life) and life > 0 else np.nan


def aging_rule_factor(recorded: pd.Series, planned: dict, limits: dict | None = None) -> float | None:
    """How much longer remaining life is under planned conditions by the aging law (``arrhenius.wear_rate``).

    Wear-out aging runs at the Arrhenius factor of the core temperature in kelvin, with the wear-out activation
    energy (default 0.72 eV), times the extra speed-up with the ambient above the rated temperature, times
    (V / V_rated)^2 (used only when both are known before and after), scaled by the rated life, plus the seal's own
    aging, which no cooling slows. None when no temperature is known.
    """
    after = {**recorded.to_dict(), **{key: value for key, value in planned.items() if value is not None}}
    core_after = planned_core(recorded, planned, limits)
    if np.isfinite(core_after):
        after["Core_C"] = core_after
    heating_k = _heating_k(limits)
    before_c, after_c = _core_estimate(recorded, heating_k), _core_estimate(after, heating_k)
    if not (np.isfinite(before_c) and np.isfinite(after_c)):
        return None
    ratio = lambda values: values.get("Voltage_V", np.nan) / values.get("Rated_V", np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        v_before, v_after = ratio(recorded), ratio(after)
    if not (np.isfinite(v_before) and np.isfinite(v_after) and v_before > 0 and v_after > 0):
        v_before = v_after = 1.0

    def rate(core, values, v):
        return (_wear(core, values, limits) * float(arrhenius.voltage_factor(v))
                * float(arrhenius.life_factor(_rated_life(values), rated_temperature(values),
                                              full_limits(limits)[arrhenius.EA_WEAR_KEY])) + arrhenius.SEAL_RATE)

    return float(rate(before_c, recorded, v_before) / rate(after_c, after, v_after))


GAS_SIGNALS = {"H2_Generated_mL_STP": 0.0, "Pressure_Abs_kPa": None, "Case_Expansion_um": 0.0}


def _rates(values: pd.DataFrame, use_voltage: bool, limits: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Wear-out aging and gas-generation rates (relative) for rows of conditions in user units.

    Both follow the Arrhenius equation in kelvin, each with its own activation energy: wear-out (relative to a
    105 °C core) grows with the square of applied over rated voltage, scaled by the rated life, plus the seal's
    own aging; gas comes from the leakage current (relative to 25 °C), which grows with the voltage.
    """
    limits = full_limits(limits)
    core = values.apply(_core_estimate, axis=1, heating_k=limits[HEATING_KEY]).to_numpy(dtype=float)
    ratio = (values["Voltage_V"] / values["Rated_V"]).to_numpy(dtype=float) if use_voltage else np.ones(len(values))
    ambient = np.array([ambient_estimate(row, limits)[0] for _, row in values.iterrows()])
    rated = np.array([rated_temperature(row) for _, row in values.iterrows()])
    life = np.array([_rated_life(row) for _, row in values.iterrows()])
    return (arrhenius.wear_rate(core, ratio, limits[arrhenius.EA_WEAR_KEY], ambient, rated, life),
            arrhenius.leakage_factor(core, limits[arrhenius.EA_LEAKAGE_KEY]) * ratio)


def alternative_history(readings: pd.DataFrame, planned: dict, limits: dict | None = None) -> pd.DataFrame | None:
    """The measured history as it would have been had the capacitor always run at the planned conditions.

    Each reading's state is moved to the hour it would have been reached: the time is scaled by the
    wear-out aging rate (capacitance, ESR and leakage keep their values), and each interval's gain
    in generated H₂, pressure above atmospheric and case expansion is scaled by how much faster gas
    forms per unit of wear-out aging. Both rates follow the Arrhenius equation with the series'
    activation energies (``limits``). Conditions recorded with a reading hold until the next one.
    None when a temperature (core or ambient) is missing before or after.
    """
    present = [column for column in CONDITION_COLUMNS if column in readings]
    if not present or readings[present].isna().all().all():
        return None
    readings = readings.sort_values("Hours").reset_index(drop=True)
    recorded = readings[present].reindex(columns=CONDITION_COLUMNS).ffill().bfill()
    latest_values = recorded.iloc[-1]
    after = {**latest_values.to_dict(), **{k: v for k, v in planned.items() if v is not None}}
    core_after = planned_core(latest_values, planned, limits)
    if np.isfinite(core_after):
        after["Core_C"] = core_after
    after = pd.DataFrame([after]).reindex(columns=CONDITION_COLUMNS)
    both = pd.concat([recorded, after], ignore_index=True)
    use_voltage = bool((both["Voltage_V"].notna() & both["Rated_V"].notna()).all())
    elec, gas = _rates(recorded, use_voltage, limits)
    new_elec, new_gas = (float(rate[0]) for rate in _rates(after, use_voltage, limits))
    if not (np.isfinite(elec).all() and np.isfinite(gas).all() and np.isfinite(new_elec) and new_elec > 0):
        return None
    hours = readings["Hours"].to_numpy(dtype=float)
    gaps = np.diff(hours)
    # Conditions recorded with a reading hold until the next reading.
    aging = np.concatenate([[0.0], np.cumsum(gaps * elec[:-1])])
    out = pd.DataFrame({"Hours": hours[0] + aging / new_elec})
    scale = (new_gas / gas[:-1]) / (new_elec / elec[:-1])
    for signal in ("Capacitance_uF", "ESR_ohm", "Leakage_uA", *GAS_SIGNALS):
        if signal not in readings:
            continue
        values = readings[signal].to_numpy(dtype=float)
        if signal in GAS_SIGNALS:
            steps = np.nan_to_num(np.diff(values)) * scale
            values = values[0] + np.concatenate([[0.0], np.cumsum(steps)])
            values[np.isnan(readings[signal].to_numpy(dtype=float))] = np.nan
        out[signal] = values
    for column in CONDITION_COLUMNS:  # the planned conditions throughout, so the model can read this history
        out[column] = after[column].iloc[0]
    return out


def with_planned(readings: pd.DataFrame, planned: dict, limits: dict | None = None) -> pd.DataFrame:
    """The readings with the newest reading's conditions replaced by the planned ones (``limits`` give the series'
    ripple heating, used to move a recorded core temperature when the ripple current changes)."""
    changed = readings.copy()
    recorded = latest(readings)
    values = {column: value for column, value in planned.items() if value is not None and np.isfinite(value)}
    core = planned_core(recorded, values, limits)
    if np.isfinite(core):
        values["Core_C"] = core
    for column, value in values.items():
        if column not in changed:
            changed[column] = np.nan
        changed[column] = changed[column].astype(float)
        changed.loc[changed.index[-1], column] = float(value)
    return changed


def judgements(values: pd.Series, limits: dict | None = None) -> list[tuple[str, str, str]]:
    """(level, short label, message) for one set of conditions in user units; level 'error', 'warning' or 'info'.

    The temperature is judged by the ambient (estimated from the core temperature if not recorded) against the
    capacitor's rated temperature (105 °C if not given), which datasheets give for the surrounding air.
    """
    derived = condition_values(pd.DataFrame([values]))
    ratio = lambda name: float(derived[name].iloc[0])
    notes = []
    voltage = ratio("voltage_ratio")
    if np.isfinite(voltage):
        if voltage > 1.0:
            notes.append(("error", f"Voltage {voltage:.0%} of rated", f"Applied voltage is {voltage:.0%} of the rated voltage: above rating, which "
                                   "shortens life sharply and risks failure."))
        elif voltage > 0.9:
            notes.append(("warning", f"Voltage {voltage:.0%} of rated", f"Applied voltage is {voltage:.0%} of rated, with little derating. Running at "
                                     "80% of rated or less is a common design rule."))
        else:
            notes.append(("info", f"Voltage {voltage:.0%} of rated", f"Applied voltage is {voltage:.0%} of rated, "
                                  "within the common design rule of 80% or less." if voltage <= 0.8 else
                                  f"Applied voltage is {voltage:.0%} of rated."))
    ripple = ratio("ripple_ratio")
    if np.isfinite(ripple):
        hz = float(values.get("Ripple_Hz", np.nan))
        allowed = float(frequency_multiplier(hz)) if np.isfinite(hz) else 1.0
        share = ripple / allowed
        at = f" at {hz:,.0f} Hz" if np.isfinite(hz) else ""
        if share > 1.0:
            notes.append(("error", f"Ripple {ripple:.0%} of rated", f"Ripple current is {ripple:.0%} of the rated ripple current{at}, above what the "
                                   "capacitor is rated for; ripple heating speeds up aging."))
        elif share > 0.8:
            notes.append(("warning", f"Ripple {ripple:.0%} of rated", f"Ripple current is {ripple:.0%} of the rated ripple current{at}, close to "
                                     "the rating."))
        else:
            notes.append(("info", f"Ripple {ripple:.0%} of rated", f"Ripple current is {ripple:.0%} of the rated ripple "
                                  f"current{at}."))
    ambient, estimated = ambient_estimate(values, limits)
    rated = rated_temperature(values)
    core = float(values.get("Core_C", np.nan))
    if np.isfinite(core):
        notes.append(("info", f"Core {core:.0f} °C", f"Core temperature {core:.0f} °C, as recorded or planned."))
    if np.isfinite(ambient):
        short = f"Ambient {ambient:.0f} °C" + (" (est.)" if estimated else "")
        said = f"Ambient temperature {ambient:.0f} °C" + (" (estimated from the core temperature)" if estimated else "")
        if ambient > rated:
            notes.append(("error", short, ambient_above_rating(ambient, rated, estimated)))
        elif ambient > rated - 10:
            notes.append(("warning", short, f"{said} is within 10 °C of the {rated:.0f} °C rated temperature; by the "
                                            f"Arrhenius law running 10 °C cooler lengthens wear-out life about "
                                            f"{arrhenius.per_10c(ambient - 10):.1f}-fold."))
        else:
            notes.append(("info", short, f"{said} is at least 10 °C below the {rated:.0f} °C rated temperature."))
    outside = conditions_outside_training(derived.iloc[0])
    if outside:
        notes.append(("warning", "Outside training range", "Outside the conditions the model was trained on, so its prediction is an "
                                 f"extrapolation: {', '.join(outside)}."))
    return notes


def stress_notes(values: pd.Series, limits: dict | None = None) -> list[tuple[str, str]]:
    """(level, message) judgements of one set of conditions in user units: 'error', 'warning' or 'info'."""
    return [(level, message) for level, _, message in judgements(values, limits)]


def summary_columns(readings: pd.DataFrame) -> dict:
    """Latest core (or ambient) temperature, and voltage and ripple as % of rated, for the fleet table."""
    derived = condition_values(readings).iloc[-1] if len(readings) else pd.Series(dtype=float)
    core = derived.get("core_temperature", np.nan)
    return {"Temperature (°C)": core if np.isfinite(core) else derived.get("ambient_temperature", np.nan),
            "Voltage / Rated": 100 * derived.get("voltage_ratio", np.nan),
            "Ripple / Rated": 100 * derived.get("ripple_ratio", np.nan)}


def describe(values: pd.Series) -> str:
    """One line listing recorded conditions in user units."""
    parts = []
    units = {"Ambient_C": "°C ambient", "Core_C": "°C core", "Voltage_V": "V applied", "Rated_V": "V rated",
             "Ripple_A": "A ripple", "Rated_Ripple_A": "A rated ripple", "Ripple_Hz": "Hz"}
    for column, unit in units.items():
        value = values.get(column, np.nan)
        if np.isfinite(value):
            parts.append(f"{value:,.4g} {unit}")
    return ", ".join(parts)


__all__ = ["CONDITION_LABELS", "PLANNED_INPUTS", "aging_rule_factor", "describe", "latest", "planned_core",
           "judgements", "recorded_columns", "stress_notes", "summary_columns", "with_planned"]
