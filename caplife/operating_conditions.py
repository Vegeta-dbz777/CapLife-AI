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
from caplife.six_sim import (CONDITION_COLUMNS, HEATING_KEY, RATED_TEMP_C,
                             frequency_multiplier, ripple_heating)

# Inputs for planned conditions: column, label, unit, step. Only what the capacitor runs at can be changed.
PLANNED_INPUTS = (
    ("Ambient_C", "Ambient temperature", "°C", 1.0),
    ("Voltage_V", "Applied voltage", "V", 1.0),
    ("Ripple_A", "Applied ripple", "A", 0.05),
    ("Ripple_Hz", "Operating frequency", "Hz", 100.0),
)
PLANNED_ROW = 2  # boxes per row on the page: two rows of two
# The datasheet ratings: set by the manufacturer, so the page shows them from the file and never lets them change.
RATING_INPUTS = (
    ("Rated_Temp_C", "Rated temperature", "°C"),
    ("Rated_V", "Rated voltage", "V"),
    ("Rated_Ripple_A", "Rated ripple current", "A"),
    ("Rated_Life_h", "Rated life", "h"),
)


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
    (V / V_rated)^2 (used only when both are known before and after), scaled by the rated life. None when no
    temperature is known.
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
                                              full_limits(limits)[arrhenius.EA_WEAR_KEY])))

    return float(rate(before_c, recorded, v_before) / rate(after_c, after, v_after))


GAS_SIGNALS = {"H2_Generated_mL_STP": 0.0, "Pressure_Abs_kPa": None, "Case_Expansion_um": 0.0}


def _rates(values: pd.DataFrame, use_voltage: bool, limits: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Wear-out aging and gas-generation rates (relative) for rows of conditions in user units.

    Both follow the same Arrhenius factor in kelvin (relative to a 105 °C core) and rated-life scaling: wear-out
    grows with the square of applied over rated voltage, gas generation with the voltage ratio itself.
    """
    limits = full_limits(limits)
    core = values.apply(_core_estimate, axis=1, heating_k=limits[HEATING_KEY]).to_numpy(dtype=float)
    ratio = (values["Voltage_V"] / values["Rated_V"]).to_numpy(dtype=float) if use_voltage else np.ones(len(values))
    ambient = np.array([ambient_estimate(row, limits)[0] for _, row in values.iterrows()])
    rated = np.array([rated_temperature(row) for _, row in values.iterrows()])
    life = np.array([_rated_life(row) for _, row in values.iterrows()])
    return (arrhenius.wear_rate(core, ratio, limits[arrhenius.EA_WEAR_KEY], ambient, rated, life),
            arrhenius.gas_rate(core, ratio, limits[arrhenius.EA_WEAR_KEY], ambient, rated, life))


def _recorded(readings: pd.DataFrame) -> pd.DataFrame | None:
    """The conditions in effect at each reading (in time order), carried both ways; None when none are recorded."""
    present = [column for column in CONDITION_COLUMNS if column in readings]
    if not present or readings[present].isna().all().all():
        return None
    readings = readings.sort_values("Hours").reset_index(drop=True)
    return readings[present].reindex(columns=CONDITION_COLUMNS).ffill().bfill()


def _planned_row(latest_values: pd.Series, planned: dict, limits: dict | None = None) -> pd.DataFrame:
    """The newest recorded conditions with the planned ones in their place (and the core temperature they give)."""
    after = {**latest_values.to_dict(), **{k: v for k, v in planned.items() if v is not None}}
    core_after = planned_core(latest_values, planned, limits)
    if np.isfinite(core_after):
        after["Core_C"] = core_after
    return pd.DataFrame([after]).reindex(columns=CONDITION_COLUMNS)


def _use_voltage(*frames: pd.DataFrame) -> bool:
    """Whether the voltage ratio is known in every row (else the aging law leaves voltage out throughout)."""
    both = pd.concat(frames, ignore_index=True)
    return bool((both["Voltage_V"].notna() & both["Rated_V"].notna()).all())


def alternative_history(readings: pd.DataFrame, planned: dict, limits: dict | None = None) -> pd.DataFrame | None:
    """The measured history as it would have been had the capacitor always run at the planned conditions.

    Each reading's state is moved to the hour it would have been reached: the time is scaled by the
    wear-out aging rate (capacitance, ESR and leakage keep their values), and each interval's gain
    in generated H₂, pressure above atmospheric and case expansion is scaled by how much faster gas
    forms per unit of wear-out aging. Both rates follow the Arrhenius equation with the series'
    activation energies (``limits``). Conditions recorded with a reading hold until the next one.
    None when a temperature (core or ambient) is missing before or after.
    """
    recorded = _recorded(readings)
    if recorded is None:
        return None
    readings = readings.sort_values("Hours").reset_index(drop=True)
    after = _planned_row(recorded.iloc[-1], planned, limits)
    use_voltage = _use_voltage(recorded, after)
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


def equivalent_ages(readings: pd.DataFrame, planned: dict, limits: dict | None = None) -> np.ndarray | None:
    """At each reading (in time order), the age at which the capacitor would have reached that reading's state had it
    always run at the planned conditions (``alternative_history``); None when that needs a missing temperature."""
    alternative = alternative_history(readings, planned, limits)
    return None if alternative is None else alternative["Hours"].to_numpy(dtype=float)


def as_if_always(assessment: pd.DataFrame, ages) -> pd.DataFrame:
    """Remaining life as if the capacitor had always run at the conditions its predictions assume.

    ``assessment`` is uncapped (``assess(..., cap=False)``) and ``ages`` gives, per row, the age at which that row's
    state would have been reached at those conditions (``equivalent_ages``; the row's own age where nothing changed).
    The whole life then scales by the aging law: each end-of-life percentile is that age plus the remaining life
    predicted from the state, capped by the age limit (``arrhenius.LIFE_LIMIT_H``), and remaining life is that
    end-of-life age less the capacitor's actual age (0 if it would already be past it). With conditions that age it
    twice as fast, the predicted end-of-life age halves. The end-of-life ages are kept as ``EOL_low_h``,
    ``EOL_median_h`` and ``EOL_high_h``, since they can lie before the capacitor's age. Overall health follows.
    """
    table = assessment.copy()
    if "RUL_median_h" not in table:
        return table
    hours = table["Hours"].to_numpy(dtype=float)
    ages = np.asarray(ages, dtype=float)
    live = table["RUL_median_h"].notna().to_numpy() & ~table["End_of_life_reached"].to_numpy(dtype=bool)
    for column, limit in zip(("RUL_low_h", "RUL_median_h", "RUL_high_h"), arrhenius.LIFE_LIMIT_H):
        remaining = table[column].to_numpy(dtype=float)
        end = np.minimum(ages + remaining, limit)
        # The end-of-life age itself, kept: it can lie before the capacitor's age, where remaining life is 0.
        table[column.replace("RUL_", "EOL_")] = np.where(live, end, hours + remaining)
        # Written so a row whose age is its own (nothing changed) keeps exactly the model's value, age-capped.
        moved = np.maximum(np.minimum(remaining + (ages - hours), limit - hours), 0.0)
        table.loc[live, column] = moved[live]
    total = hours + table["RUL_median_h"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        health = np.where(total > 0, 100 * table["RUL_median_h"].to_numpy(dtype=float) / total, 100.0)
    table.loc[live, "Overall_health_pct"] = health[live]
    return table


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


AMBIENT_COLUMN = "Ambient Temperature (°C)"
RATED_TEMP_COLUMN = "Rated Temperature (°C)"
VOLTAGE_COLUMN, RATED_VOLTAGE_COLUMN = "Applied Voltage (V)", "Rated Voltage (V)"
RIPPLE_COLUMN, RATED_RIPPLE_COLUMN = "Applied Ripple (A)", "Rated Ripple (A)"
FREQUENCY_COLUMN = "Operating Frequency (Hz)"
# The fleet table's condition columns, in order: each applied value beside its rating.
SUMMARY_COLUMNS = (AMBIENT_COLUMN, RATED_TEMP_COLUMN, VOLTAGE_COLUMN, RATED_VOLTAGE_COLUMN, RIPPLE_COLUMN,
                   RATED_RIPPLE_COLUMN, FREQUENCY_COLUMN)


def summary_columns(readings: pd.DataFrame, limits: dict | None = None) -> dict:
    """For the fleet table, at the latest reading: the ambient temperature (the air around the capacitor; estimated
    from the core temperature where only that was recorded) and the rated temperature (105 °C where not given), then
    the applied voltage and ripple current, each beside its rating, and the operating frequency. With changed
    conditions, ``readings`` carry them, so the applied values are the changed ones."""
    values = latest(readings) if len(readings) else pd.Series(dtype=float)
    ambient = ambient_estimate(values, limits)[0] if len(readings) else np.nan
    value = lambda column: float(values.get(column, np.nan))
    return {AMBIENT_COLUMN: ambient,
            RATED_TEMP_COLUMN: (rated_temperature(values)
                                if np.isfinite(ambient) or np.isfinite(value("Rated_Temp_C")) else np.nan),
            VOLTAGE_COLUMN: value("Voltage_V"), RATED_VOLTAGE_COLUMN: value("Rated_V"),
            RIPPLE_COLUMN: value("Ripple_A"), RATED_RIPPLE_COLUMN: value("Rated_Ripple_A"),
            FREQUENCY_COLUMN: value("Ripple_Hz")}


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


__all__ = ["AMBIENT_COLUMN", "CONDITION_LABELS", "PLANNED_INPUTS", "RATED_TEMP_COLUMN", "RATING_INPUTS",
           "SUMMARY_COLUMNS",
           "aging_rule_factor", "as_if_always", "describe", "equivalent_ages", "latest", "planned_core", "judgements",
           "recorded_columns", "stress_notes", "summary_columns", "with_planned"]
