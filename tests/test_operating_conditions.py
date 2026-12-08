from pathlib import Path

import numpy as np
import pandas as pd

from caplife import operating_conditions as conditions
from caplife.file_reader import _LOOKUP, _key
from caplife import arrhenius
from caplife.six_rul import COND_KNOWN, GAS, K, SixRULModel, condition_values, hide_indicators, sequences
from caplife.six_sim import CONDITION_COLUMNS, SIGNALS, simulate_fleet

ARTIFACT = Path(__file__).resolve().parents[1] / "artifacts" / "six_rul"


def _history(**conditions_by_column):
    frame = pd.DataFrame({"Cap_ID": "A", "Hours": [0.0, 1000.0, 2000.0, 3000.0, 4000.0],
                          "Capacitance_uF": [1000, 990, 978, 965, 950], "ESR_ohm": [0.08, 0.083, 0.087, 0.092, 0.098],
                          "Leakage_uA": [8, 8.6, 9.4, 10.5, 11.9]})
    for column, values in conditions_by_column.items():
        frame[column] = values
    return frame


def test_headers_for_operating_conditions_are_recognised():
    for header, column in (("Operating frequency (Hz)", "Ripple_Hz"), ("Rated ripple current (A)", "Rated_Ripple_A"),
                           ("Applied voltage (V)", "Voltage_V"), ("Rated voltage", "Rated_V"),
                           ("Ripple current (A)", "Ripple_A"), ("Core temperature (°C)", "Core_C")):
        assert _LOOKUP[_key(header)] == column


def test_simulated_readings_record_conditions_and_some_change():
    measurements, meta = simulate_fleet(40, seed=11)
    assert set(CONDITION_COLUMNS) <= set(measurements.columns)
    assert (measurements["Voltage_V"] <= measurements["Rated_V"] + 1e-9).all()
    changed = meta["change_h"] < meta["eol_h"]
    assert 0 < changed.mean() < 1
    device = meta.loc[changed, "Cap_ID"].iloc[0]
    assert measurements.loc[measurements["Cap_ID"] == device, "Ambient_C"].round().nunique() > 1


def test_condition_features_are_ratios_carried_forward_and_flagged():
    frame = _history(Voltage_V=[40, np.nan, 40, 40, 45], Rated_V=50, Ripple_A=1.0, Rated_Ripple_A=2.0,
                     Ripple_Hz=10_000, Ambient_C=85)
    values = condition_values(frame)
    assert values["voltage_ratio"].tolist() == [0.8, 0.8, 0.8, 0.8, 0.9]  # the gap carries forward
    assert values["ripple_ratio"].eq(0.5).all() and values["core_temperature"].isna().all()
    x, varying, rates, gas_rates, available = sequences(frame, ("Capacitance_uF", "ESR_ohm", "Leakage_uA"),
                                                        details=True)
    # Temperature is known from the ambient plus ripple heating; voltage from applied over rated; no rated life.
    assert x[-1, -1, COND_KNOWN].tolist() == [1, 1, 0] and available == 6
    hidden = hide_indicators(x, np.ones((len(x), len(SIGNALS)), bool), np.zeros((len(x), K), bool), varying)
    assert not hidden[:, :, COND_KNOWN].any() and not hidden[:, :, GAS].any()
    # Without conditions, time is in real hours (log1p of hours / 1000).
    assert np.isclose(hidden[-1, -1, 0], np.log1p(4.0))


def test_planned_conditions_replace_only_the_newest_reading():
    frame = _history(Ambient_C=70.0, Core_C=80.0, Ripple_A=1.0, Rated_Ripple_A=1.0, Ripple_Hz=120.0)
    planned = conditions.with_planned(frame, {"Ambient_C": 90.0})
    assert planned["Ambient_C"].tolist()[:-1] == frame["Ambient_C"].tolist()[:-1]
    assert planned["Ambient_C"].iloc[-1] == 90.0 and planned["Core_C"].iloc[-1] == 100.0  # core follows ambient
    halved = conditions.with_planned(frame, {"Ripple_A": 0.5})
    assert np.isclose(halved["Core_C"].iloc[-1], 80.0 - 5 * (1 - 0.25))  # less ripple heating (default 5 K)
    halved = conditions.with_planned(frame, {"Ripple_A": 0.5}, {"ripple_heating_k": 12.0})
    assert np.isclose(halved["Core_C"].iloc[-1], 80.0 - 12 * (1 - 0.25))


def test_stress_notes_judge_voltage_ripple_and_temperature():
    notes = conditions.stress_notes(pd.Series({"Voltage_V": 55.0, "Rated_V": 50.0, "Ripple_A": 0.5,
                                               "Rated_Ripple_A": 1.0, "Ripple_Hz": 120.0, "Core_C": 112.0}))
    levels = [level for level, _ in notes]
    assert levels[0] == "error" and "above rating" in notes[0][1]
    assert levels[1] == "info"
    assert levels[2] == "info" and "112 °C" in notes[2][1]  # the core is shown
    # No ambient recorded: 112 °C core less 1.25 K ripple heating is about 111 °C, above the 105 °C rating.
    assert levels[3] == "error" and "above the 105 °C rated temperature" in notes[3][1]


def test_model_predicts_shorter_life_under_harsher_planned_conditions():
    model = SixRULModel(ARTIFACT)
    measurements, _ = simulate_fleet(6, seed=31)
    shorter = 0
    for _, readings in measurements.groupby("Cap_ID"):
        readings = readings.iloc[:8].reset_index(drop=True)
        base = model.assess(readings).iloc[-1]["RUL_median_h"]
        recorded = conditions.latest(readings)
        hot = conditions.with_planned(readings, {"Ambient_C": recorded["Ambient_C"] + 20,
                                                 "Voltage_V": recorded["Rated_V"]})
        shorter += model.assess(hot).iloc[-1]["RUL_median_h"] < base
    assert shorter >= 5


def test_a_temperature_change_below_the_rating_scales_remaining_life_by_exactly_the_arrhenius_factor():
    # Whichever way the life would end (wear-out or gas), as long as the age limit does not cap it.
    model = SixRULModel(ARTIFACT)
    measurements, _ = simulate_fleet(24, seed=41)
    checked = 0
    for _, readings in measurements.groupby("Cap_ID"):
        readings = readings.iloc[:8].reset_index(drop=True)
        recorded = conditions.latest(readings)
        if not 60.0 <= recorded["Ambient_C"] <= 100.0:
            continue
        for change in (-10.0, +5.0):
            planned = {"Ambient_C": float(recorded["Ambient_C"]) + change}
            factor = conditions.aging_rule_factor(recorded, planned)
            assert np.isclose(factor, float(arrhenius.acceleration(recorded["Core_C"], 0.72,
                                                                   recorded["Core_C"] + change)), rtol=1e-3)
            base = model.assess(readings).iloc[-1]
            moved = model.assess(conditions.with_planned(readings, planned)).iloc[-1]
            if moved["Hours"] + max(base["RUL_high_h"], moved["RUL_high_h"]) >= arrhenius.LIFE_LIMIT_H[0]:
                continue
            for column in ("RUL_low_h", "RUL_median_h", "RUL_high_h"):
                assert np.isclose(moved[column], base[column] * factor, rtol=1e-3), (column, change)
            checked += 1
    assert checked >= 4


def test_as_if_always_scales_the_whole_life_by_exactly_the_arrhenius_factor():
    """With constant recorded conditions, had the capacitor always run 10 °C hotter its predicted end-of-life age is
    exactly the recorded one times the Arrhenius factor; remaining life is that less its age, health follows (the
    network's prediction; the page then weighs in the datasheet, see below)."""
    model = SixRULModel(ARTIFACT)
    measurements, _ = simulate_fleet(12, seed=41)
    checked = 0
    for _, readings in measurements.groupby("Cap_ID"):
        readings = readings.iloc[:8].reset_index(drop=True)
        held = conditions.latest(readings)
        if not 60.0 <= held["Ambient_C"] <= 90.0:
            continue
        readings = readings.assign(**{column: held[column] for column in CONDITION_COLUMNS if column in readings})
        planned = {"Ambient_C": float(held["Ambient_C"]) + 10.0}
        factor = conditions.aging_rule_factor(held, planned)
        assert 0.45 < factor < 0.56  # about half for 10 °C
        ages = conditions.equivalent_ages(readings, planned)
        assert np.allclose(ages, readings["Hours"] * factor)
        base = model.assess(readings, cap=False).iloc[-1]
        if not base["Hours"] + base["RUL_high_h"] < arrhenius.LIFE_LIMIT_H[0]:
            continue
        table = model.assess(conditions.with_planned(readings, planned), cap=False)
        always = conditions.as_if_always(table, [*table["Hours"].iloc[:-1], ages[-1]]).iloc[-1]
        for column in ("RUL_low_h", "RUL_median_h", "RUL_high_h"):
            end = always["Hours"] + always[column]
            expected = (base["Hours"] + base[column]) * factor
            assert np.isclose(end, expected, rtol=1e-3) or (always[column] == 0 and expected <= base["Hours"])
        assert np.isclose(always["Overall_health_pct"],
                          100 * always["RUL_median_h"] / (always["Hours"] + always["RUL_median_h"]))
        checked += 1
    assert checked >= 3


def test_as_if_always_caps_at_the_age_limit_and_floors_at_zero():
    table = pd.DataFrame({"Hours": [50_000.0, 50_000.0], "End_of_life_reached": [False, False],
                          "RUL_low_h": [200_000.0, 1_000.0], "RUL_median_h": [300_000.0, 2_000.0],
                          "RUL_high_h": [400_000.0, 3_000.0], "Overall_health_pct": [80.0, 80.0]})
    # Row 0: a cool capacitor whose state was reached at 60,000 h: capped at 14/15/16 years.
    # Row 1: a hot one whose state would have been reached at 20,000 h: its whole life would end before 50,000 h.
    out = conditions.as_if_always(table, [60_000.0, 20_000.0])
    assert np.allclose(out.loc[0, ["RUL_low_h", "RUL_median_h", "RUL_high_h"]].to_numpy(dtype=float),
                       np.array(arrhenius.LIFE_LIMIT_H) - 50_000.0)
    assert (out.loc[1, ["RUL_low_h", "RUL_median_h", "RUL_high_h"]] == 0).all() and out.loc[1, "Overall_health_pct"] == 0
    # Its end-of-life ages are kept, before its present age: 20,000 h plus the remaining life from its state.
    assert out.loc[1, ["EOL_low_h", "EOL_median_h", "EOL_high_h"]].tolist() == [21_000.0, 22_000.0, 23_000.0]
    # Its own age where nothing changed: only the age limit applies.
    same = conditions.as_if_always(table, table["Hours"])
    assert same.loc[1, "RUL_median_h"] == 2_000.0


def _rule(core_before, core_after, voltage_before=1.0, voltage_after=1.0, ea=0.72, extra_after=1.0):
    """The aging law's factor: Arrhenius x (V/V_rated)^2, before over after."""
    rate = lambda core, v, extra=1.0: float(arrhenius.acceleration(core, ea, 105.0)) * extra * v ** 2
    return rate(core_before, voltage_before) / rate(core_after, voltage_after, extra_after)


def test_aging_rule_factor_follows_arrhenius_and_voltage_rules():
    recorded = pd.Series({"Ambient_C": 80.0, "Core_C": 90.0, "Voltage_V": 40.0, "Rated_V": 50.0})
    # 90 -> 80 °C core with Ea = 0.72 eV: exactly the Arrhenius factor, about 1.9x.
    expected = _rule(90.0, 80.0, 0.8, 0.8)
    assert np.isclose(conditions.aging_rule_factor(recorded, {"Ambient_C": 70.0}), expected)
    assert np.isclose(expected, float(arrhenius.acceleration(90.0, 0.72, 80.0))) and 1.85 < expected < 1.95
    assert np.isclose(conditions.aging_rule_factor(recorded, {"Ambient_C": 70.0}, {"ea_wear_ev": 0.6}),
                      _rule(90.0, 80.0, 0.8, 0.8, ea=0.6))
    # Half the voltage: 4x (the square).
    halved = conditions.aging_rule_factor(recorded, {"Voltage_V": 20.0})
    assert np.isclose(halved, _rule(90.0, 90.0, 0.8, 0.4)) and np.isclose(halved, 4.0)
    assert conditions.aging_rule_factor(pd.Series({"Voltage_V": 40.0, "Rated_V": 50.0}), {"Voltage_V": 20.0}) is None


def test_changed_conditions_reach_the_assessment_of_that_capacitor_only():
    import json
    from caplife import six_rul_page as page
    measurements, _ = simulate_fleet(3, seed=31)
    measurements = measurements.groupby("Cap_ID").head(8)
    first, second = sorted(measurements["Cap_ID"].unique())[:2]
    recorded = conditions.latest(measurements.loc[measurements["Cap_ID"] == first])
    planned = {first: {"Ambient_C": float(recorded["Ambient_C"]) + 20}}
    base = page._assess_cached(measurements, json.dumps({}), json.dumps({}), "t")
    hot = page._assess_cached(measurements, json.dumps({}), json.dumps(planned), "t")
    assert hot[first][0]["Ambient_C"].iloc[-1] == planned[first]["Ambient_C"]
    assert hot[first][1]["RUL_median_h"].iloc[-1] < base[first][1]["RUL_median_h"].iloc[-1]
    assert hot[first][1]["RUL_median_h"].iloc[:-1].equals(base[first][1]["RUL_median_h"].iloc[:-1])  # history unchanged
    assert hot[second][1].equals(base[second][1])


def test_judgements_have_short_labels_for_badges():
    found = conditions.judgements(pd.Series({"Voltage_V": 24.5, "Rated_V": 25.0, "Core_C": 70.0}))
    assert [(level, short) for level, short, _ in found] == [("warning", "Voltage 98% of rated"), ("info", "Core 70 °C"),
                                                             ("info", "Ambient 70 °C (est.)")]


def test_alternative_history_matches_the_simulator_had_it_always_run_cooler():
    import caplife.six_sim as sim
    rng = np.random.default_rng(3)
    device = sim._device(rng)
    while np.isfinite(device["change_h"]):
        device = sim._device(rng)
    # Its aging speed is anchored to its datasheet rated life, and the app's aging law describes it exactly.
    acceleration = float(sim.operating_stress(device["ambient_C"], device["voltage_ratio"], device["ripple_ratio"],
                                              device["ripple_Hz"], device["ea_wear_ev"])[1])
    device["tau_h"] = device["tau2_h"] = sim._tau(acceleration, device["tau_rated_h"])
    hours = np.linspace(0, 0.8 * device["tau_h"], 12)
    state = sim._state(device, hours)
    conditions_now = sim.conditions_at(device, hours)
    readings = pd.DataFrame({"Cap_ID": "A", "Hours": hours, **state,
                             **{column: conditions_now[column] for column in CONDITION_COLUMNS}})
    planned = {"Ambient_C": device["ambient_C"] - 15, "Voltage_V": 0.6 * device["rated_V"],
               "Ripple_A": 0.5 * device["rated_ripple_A"]}
    limits = {"ea_wear_ev": device["ea_wear_ev"], sim.HEATING_KEY: sim.SIMULATED_RIPPLE_HEATING_K}  # the simulated capacitor's own ripple heating
    estimate = conditions.alternative_history(readings, planned, limits)
    # The truth: the same capacitor run at the planned conditions from the start.
    ratio = (planned["Voltage_V"] / device["rated_V"], planned["Ripple_A"] / device["rated_ripple_A"])
    core, acceleration = (float(v) for v in sim.operating_stress(planned["Ambient_C"], *ratio, device["ripple_Hz"],
                                                                 device["ea_wear_ev"]))
    tau = sim._tau(acceleration, device["tau_rated_h"])
    other = {**device, "ambient_C": planned["Ambient_C"], "voltage_ratio": ratio[0], "ripple_ratio": ratio[1],
             "core_C": core, "ambient2_C": planned["Ambient_C"], "voltage2_ratio": ratio[0], "ripple2_ratio": ratio[1],
             "core2_C": core, "tau_h": tau, "tau2_h": tau}
    truth = sim._state(other, estimate["Hours"].to_numpy())
    assert estimate["Hours"].iloc[-1] > hours[-1]  # milder conditions: the same aging takes longer
    for signal in SIGNALS:
        assert np.allclose(estimate[signal], truth[signal], rtol=2e-3, atol=1e-6), signal
    # Without any recorded temperature there is nothing to scale from.
    assert conditions.alternative_history(readings.drop(columns=["Core_C", "Ambient_C"]), planned, limits) is None


def test_core_heating_at_rated_ripple_is_a_series_setting_with_a_5_k_default():
    from caplife.six_rul import aging_rates, capacitor_limits, core_temperature, full_limits
    from caplife.six_sim import HEATING_KEY, SIMULATED_RIPPLE_HEATING_K
    assert full_limits()[HEATING_KEY] == 5.0
    # Without a recorded core: ambient plus heating x (ripple / rated)^2; half the rated ripple at 120 Hz is a quarter.
    readings = pd.DataFrame({"Hours": [0.0, 100.0], "Ambient_C": [80.0, 80.0], "Voltage_V": [40.0, 40.0],
                             "Rated_V": [50.0, 50.0], "Ripple_A": [1.0, 1.0], "Rated_Ripple_A": [2.0, 2.0],
                             "Ripple_Hz": [120.0, 120.0]})
    values = condition_values(readings)
    assert np.allclose(core_temperature(values), 80 + 5 * 0.25)
    assert np.allclose(core_temperature(values, 12.0), 80 + 12 * 0.25)
    cooler, hotter = aging_rates(readings)[0][:, 6], aging_rates(readings, {HEATING_KEY: 12.0})[0][:, 6]
    assert np.allclose(hotter / cooler, _rule(83.0, 81.25, 0.8, 0.8))
    # A recorded core temperature is used as it is, whatever the setting.
    recorded = readings.assign(Core_C=90.0)
    assert np.allclose(aging_rates(recorded)[0], aging_rates(recorded, {HEATING_KEY: 12.0})[0])
    # Simulated training capacitors carry their own 12 K, so the model's training data are unchanged.
    meta = {"limit_capacitance_loss_pct": 20.0, "ea_wear_ev": 0.9}
    assert capacitor_limits(meta)[HEATING_KEY] == SIMULATED_RIPPLE_HEATING_K


def test_planned_ripple_change_moves_the_core_by_the_series_heating():
    from caplife.six_sim import HEATING_KEY
    recorded = pd.Series({"Ambient_C": 95.0, "Core_C": 100.0, "Ripple_A": 1.0, "Rated_Ripple_A": 2.0,
                          "Ripple_Hz": 120.0, "Voltage_V": 40.0, "Rated_V": 50.0})
    # Ripple 1 A -> 2 A of a rated 2 A: heating goes from a quarter to all of the setting.
    assert np.isclose(conditions.planned_core(recorded, {"Ripple_A": 2.0}), 100 + 5 * 0.75)
    assert np.isclose(conditions.planned_core(recorded, {"Ripple_A": 2.0}, {HEATING_KEY: 12.0}), 100 + 12 * 0.75)
    changed = conditions.with_planned(pd.DataFrame([recorded.to_dict()]).assign(Hours=0.0), {"Ripple_A": 2.0},
                                      {HEATING_KEY: 8.0})
    assert np.isclose(changed["Core_C"].iloc[-1], 100 + 8 * 0.75)
    # The aging law uses the same core: 100 -> 103.75 °C.
    assert np.isclose(conditions.aging_rule_factor(recorded, {"Ripple_A": 2.0}), _rule(100.0, 103.75, 0.8, 0.8))


def test_planned_ambient_moves_a_recorded_core_when_no_ambient_was_recorded():
    from caplife.six_sim import HEATING_KEY
    # A charger logs its own core temperature and ripple current, but not the air around it.
    recorded = pd.Series({"Ambient_C": np.nan, "Core_C": 80.0, "Ripple_A": 1.0, "Rated_Ripple_A": 2.0,
                          "Ripple_Hz": 120.0, "Voltage_V": 40.0, "Rated_V": 50.0})
    # It ran in 80 - 12 * 0.25 = 77 °C, so a planned 97 °C ambient puts the core at 100 °C.
    assert np.isclose(conditions.planned_core(recorded, {"Ambient_C": 97.0}, {HEATING_KEY: 12.0}), 100.0)
    # With a ripple change too, the core is the planned ambient plus the new heating.
    assert np.isclose(conditions.planned_core(recorded, {"Ambient_C": 97.0, "Ripple_A": 2.0}, {HEATING_KEY: 12.0}),
                      97.0 + 12.0)
    assert conditions.aging_rule_factor(recorded, {"Ambient_C": 97.0}, {HEATING_KEY: 12.0}) < 0.4
    readings = pd.DataFrame([recorded.to_dict()] * 3).assign(Hours=[0.0, 500.0, 1000.0])
    changed = conditions.with_planned(readings, {"Ambient_C": 97.0}, {HEATING_KEY: 12.0})
    assert np.isclose(changed["Core_C"].iloc[-1], 100.0) and (changed["Core_C"].iloc[:-1] == 80.0).all()
    # Without any ripple record, the recorded core is taken as the ambient it ran in.
    bare = recorded.drop(["Ripple_A", "Rated_Ripple_A", "Ripple_Hz"])
    assert np.isclose(conditions.planned_core(bare, {"Ambient_C": 90.0}), 90.0)


def test_ambient_is_estimated_from_the_core_when_not_recorded():
    assert conditions.ambient_estimate(pd.Series({"Ambient_C": 60.0, "Core_C": 90.0})) == (60.0, False)
    # Core less its ripple heating: 5 K at the rated ripple current and 120 Hz.
    ambient, estimated = conditions.ambient_estimate(pd.Series({"Core_C": 90.0, "Ripple_A": 2.0, "Rated_Ripple_A": 2.0,
                                                                "Ripple_Hz": 120.0}))
    assert np.isclose(ambient, 85.0) and estimated
    assert conditions.ambient_estimate(pd.Series({"Core_C": 90.0})) == (90.0, True)  # no ripple record: the core
    assert not np.isfinite(conditions.ambient_estimate(pd.Series({"Voltage_V": 10.0}))[0])


def test_planned_conditions_above_the_rating_shorten_life_far_more_steeply():
    recorded = pd.Series({"Ambient_C": 75.0, "Core_C": 78.0, "Voltage_V": 50.0, "Rated_V": 63.0})
    to_95 = conditions.aging_rule_factor(recorded, {"Ambient_C": 95.0})
    to_125 = conditions.aging_rule_factor(recorded, {"Ambient_C": 125.0})
    v = 50.0 / 63.0
    assert np.isclose(to_95, _rule(78.0, 98.0, v, v))  # below the rating: Arrhenius alone
    # A 125 °C ambient is 20 °C above the 105 °C rating, outside the specification: a further 2 ** (20 / 3) = 102
    # times faster than Arrhenius alone.
    assert np.isclose(to_125, _rule(78.0, 128.0, v, v, extra_after=2 ** (20 / 3)))
    # A 125 °C-rated part in that 125 °C ambient is within its rating: the Arrhenius law alone.
    rated_125 = conditions.aging_rule_factor(recorded, {"Ambient_C": 125.0, "Rated_Temp_C": 125.0})
    assert np.isclose(rated_125, _rule(78.0, 128.0, v, v))


def test_an_ambient_above_the_rating_is_flagged_as_outside_the_datasheet():
    found = conditions.judgements(pd.Series({"Ambient_C": 110.0, "Core_C": 113.0}))
    ambient = [(level, message) for level, short, message in found if short == "Ambient 110 °C"]
    assert ambient and ambient[0][0] == "error" and "outside the part's specification" in ambient[0][1]
    assert "3.2 times faster" in ambient[0][1] and "1.26× per °C" in ambient[0][1]
    # The ambient is judged, not the core, which is shown for information.
    assert {short: level for level, short, _ in found}["Core 113 °C"] == "info"
    levels = lambda values: {short: level for level, short, _ in conditions.judgements(pd.Series(values))}
    assert levels({"Ambient_C": 100.0, "Core_C": 105.0})["Ambient 100 °C"] == "warning"  # within 10 °C of the rating
    assert levels({"Ambient_C": 80.0})["Ambient 80 °C"] == "info"
    assert levels({"Ambient_C": 118.0, "Rated_Temp_C": 125.0})["Ambient 118 °C"] == "warning"  # a 125 °C part


def _rated_planned(readings):
    latest = conditions.latest(readings)
    return {"Ambient_C": float(latest["Rated_Temp_C"]), "Voltage_V": float(latest["Rated_V"]),
            "Ripple_A": float(latest["Rated_Ripple_A"]), "Ripple_Hz": 120.0}


def test_as_if_always_at_the_datasheet_test_conditions_gives_the_datasheet_life():
    """On the datasheet endurance test every simulated capacitor lasts 1.0-1.15 times its rated life, so had it
    always run there, its predicted end-of-life age is that, from the datasheet, whatever its readings."""
    from caplife.six_rul_page import _as_if_always
    model = SixRULModel(ARTIFACT)
    measurements, _ = simulate_fleet(12, seed=43)
    checked = 0
    for _, readings in measurements.groupby("Cap_ID"):
        readings = readings.sort_values("Hours").iloc[:8].reset_index(drop=True)
        planned = _rated_planned(readings)
        life = float(readings["Rated_Life_h"].iloc[-1])
        if conditions.equivalent_ages(readings, planned)[-1] >= life:  # already past the rated life by the law
            continue
        last = _as_if_always(model, readings, conditions.with_planned(readings, planned), planned, None).iloc[-1]
        ends = [last[column] for column in ("EOL_low_h", "EOL_median_h", "EOL_high_h")]
        assert ends == sorted(ends)
        assert 0.98 * life <= ends[0] and ends[2] <= 1.2 * life, (ends, life)
        assert 1.0 * life <= ends[1] <= 1.15 * life
        checked += 1
    assert checked >= 6


def test_the_datasheet_is_weighed_in_only_away_from_the_recorded_conditions_with_a_rating_and_default_limits():
    measurements, _ = simulate_fleet(1, seed=44)
    readings = measurements.iloc[:8].reset_index(drop=True)
    recorded = conditions.latest(readings)
    remaining = (20000.0, 25000.0, 30000.0)
    age = float(readings["Hours"].iloc[-1])
    same = {"Ambient_C": float(recorded["Ambient_C"])}
    assert conditions.datasheet_anchor(readings, remaining, age, same) == remaining  # the readings alone there
    # A voltage change alone carries no temperature uncertainty: the readings alone too.
    assert conditions.datasheet_anchor(readings, remaining, age, {"Voltage_V": 0.8 * float(recorded["Rated_V"])}) \
        == remaining
    rated = _rated_planned(readings)
    weighed = conditions.datasheet_anchor(readings, remaining, age, rated)
    assert weighed != remaining and list(weighed) == sorted(weighed) and min(weighed) + age >= 0
    assert conditions.datasheet_anchor(readings.assign(Rated_Life_h=np.nan), remaining, age, rated) == remaining
    assert conditions.datasheet_anchor(readings, remaining, age, rated, {"capacitance_loss_pct": 15.0}) == remaining


def test_the_datasheet_life_at_the_test_conditions_is_1_to_1_15_times_the_rated_life():
    measurements, _ = simulate_fleet(1, seed=45)
    readings = measurements.iloc[:6].reset_index(drop=True)
    life = float(readings["Rated_Life_h"].iloc[-1])
    low, high = conditions.datasheet_life(readings, _rated_planned(readings))
    assert np.isclose(low, life) and np.isclose(high, 1.15 * life)
    # 10 °C cooler air: the core (rated ripple heats it 5 K) at 100 instead of 110 °C, so about twice as long.
    cooler = {**_rated_planned(readings), "Ambient_C": float(readings["Rated_Temp_C"].iloc[-1]) - 10.0}
    assert np.isclose(conditions.datasheet_life(readings, cooler)[0] / low,
                      float(arrhenius.acceleration(110.0, 0.72, 100.0)), rtol=1e-3)

