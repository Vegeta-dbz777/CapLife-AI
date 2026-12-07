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
    # Temperature is known from the ambient plus ripple heating; voltage from applied over rated.
    assert x[-1, -1, COND_KNOWN].tolist() == [1, 1] and available == 3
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
    assert levels[2] == "error" and "112 °C" in notes[2][1]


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


def test_aging_rule_factor_follows_arrhenius_and_voltage_rules():
    recorded = pd.Series({"Ambient_C": 80.0, "Core_C": 90.0, "Voltage_V": 40.0, "Rated_V": 50.0})
    # 90 -> 80 °C core with Ea = 0.88 eV: exp(Ea/k_B (1/353.15 K - 1/363.15 K)) = 2.22, more than 2x below 105 °C.
    expected = np.exp(0.88 / 8.617333262e-5 * (1 / 353.15 - 1 / 363.15))
    assert np.isclose(conditions.aging_rule_factor(recorded, {"Ambient_C": 70.0}), expected)
    assert 2.2 < expected < 2.3
    assert np.isclose(conditions.aging_rule_factor(recorded, {"Ambient_C": 70.0}, {"ea_wear_ev": 0.6}),
                      np.exp(0.6 / 8.617333262e-5 * (1 / 353.15 - 1 / 363.15)))
    assert np.isclose(conditions.aging_rule_factor(recorded, {"Voltage_V": 20.0}), 8.0)  # half the voltage: 2³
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
    assert [(level, short) for level, short, _ in found] == [("warning", "Voltage 98% of rated"), ("info", "Core 70 °C")]


def test_alternative_history_matches_the_simulator_had_it_always_run_cooler():
    import caplife.six_sim as sim
    rng = np.random.default_rng(3)
    device = sim._device(rng)
    while np.isfinite(device["change_h"]):
        device = sim._device(rng)
    hours = np.linspace(0, 0.8 * device["tau_h"], 12)
    state = sim._state(device, hours)
    conditions_now = sim.conditions_at(device, hours)
    readings = pd.DataFrame({"Cap_ID": "A", "Hours": hours, **state,
                             **{column: conditions_now[column] for column in CONDITION_COLUMNS}})
    planned = {"Ambient_C": device["ambient_C"] - 15, "Voltage_V": 0.6 * device["rated_V"],
               "Ripple_A": 0.5 * device["rated_ripple_A"]}
    limits = {"ea_wear_ev": device["ea_wear_ev"], "ea_leakage_ev": device["ea_leakage_ev"],
              sim.HEATING_KEY: sim.SIMULATED_RIPPLE_HEATING_K}  # the simulated capacitor's own ripple heating
    estimate = conditions.alternative_history(readings, planned, limits)
    # The truth: the same capacitor run at the planned conditions from the start.
    ratio = (planned["Voltage_V"] / device["rated_V"], planned["Ripple_A"] / device["rated_ripple_A"])
    core, acceleration = (float(v) for v in sim.operating_stress(planned["Ambient_C"], *ratio, device["ripple_Hz"],
                                                                 device["ea_wear_ev"]))
    tau_rated = device["tau_h"] * float(sim.operating_stress(device["ambient_C"], device["voltage_ratio"],
                                                             device["ripple_ratio"], device["ripple_Hz"],
                                                             device["ea_wear_ev"])[1])
    other = {**device, "ambient_C": planned["Ambient_C"], "voltage_ratio": ratio[0], "ripple_ratio": ratio[1],
             "core_C": core, "ambient2_C": planned["Ambient_C"], "voltage2_ratio": ratio[0], "ripple2_ratio": ratio[1],
             "core2_C": core, "tau_h": tau_rated / acceleration, "tau2_h": tau_rated / acceleration}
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
    cooler, hotter = aging_rates(readings)[0][:, 3], aging_rates(readings, {HEATING_KEY: 12.0})[0][:, 3]
    assert np.allclose(hotter / cooler, arrhenius.acceleration(83.0, 0.88, 81.25))
    # A recorded core temperature is used as it is, whatever the setting.
    recorded = readings.assign(Core_C=90.0)
    assert np.allclose(aging_rates(recorded)[0], aging_rates(recorded, {HEATING_KEY: 12.0})[0])
    # Simulated training capacitors carry their own 12 K, so the model's training data are unchanged.
    meta = {"limit_capacitance_loss_pct": 20.0, "ea_wear_ev": 0.9, "ea_leakage_ev": 0.3}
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
    # The Arrhenius rule uses the same core: 100 -> 103.75 °C at 0.88 eV.
    assert np.isclose(conditions.aging_rule_factor(recorded, {"Ripple_A": 2.0}),
                      float(arrhenius.acceleration(100.0, 0.88, 103.75)))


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
    assert conditions.aging_rule_factor(recorded, {"Ambient_C": 97.0}, {HEATING_KEY: 12.0}) < 0.3
    readings = pd.DataFrame([recorded.to_dict()] * 3).assign(Hours=[0.0, 500.0, 1000.0])
    changed = conditions.with_planned(readings, {"Ambient_C": 97.0}, {HEATING_KEY: 12.0})
    assert np.isclose(changed["Core_C"].iloc[-1], 100.0) and (changed["Core_C"].iloc[:-1] == 80.0).all()
    assert conditions.ripple_heating_used(readings, {"Ambient_C": 97.0})  # the setting sets the ambient it ran in
    # Without any ripple record, the recorded core is taken as the ambient it ran in.
    bare = recorded.drop(["Ripple_A", "Rated_Ripple_A", "Ripple_Hz"])
    assert np.isclose(conditions.planned_core(bare, {"Ambient_C": 90.0}), 90.0)


def test_core_heating_setting_is_used_only_where_it_can_change_a_core_temperature():
    readings = pd.DataFrame({"Hours": [0.0, 500.0, 1000.0], "Ambient_C": 95.0, "Core_C": 98.0, "Voltage_V": 40.0,
                             "Rated_V": 50.0, "Ripple_A": 1.0, "Rated_Ripple_A": 2.0, "Ripple_Hz": 120.0})
    assert not conditions.ripple_heating_used(readings)  # a recorded core already includes the ripple heating
    assert not conditions.ripple_heating_used(readings, {"Ambient_C": 85.0, "Voltage_V": 30.0})
    assert conditions.ripple_heating_used(readings, {"Ripple_A": 2.0})  # moves the recorded core
    assert conditions.ripple_heating_used(readings, {"Ripple_Hz": 10_000.0})
    estimated = readings.drop(columns="Core_C")
    assert conditions.ripple_heating_used(estimated)  # core estimated from ambient plus ripple heating
    assert not conditions.ripple_heating_used(estimated.drop(columns="Ripple_A"))  # no ripple, nothing to heat
    assert not conditions.ripple_heating_used(estimated.assign(Ripple_A=0.0))
    assert conditions.ripple_heating_used(estimated.drop(columns="Ripple_A"), {"Ripple_A": 1.0})


def test_planned_conditions_above_the_rating_shorten_life_twice_as_steeply():
    recorded = pd.Series({"Ambient_C": 75.0, "Core_C": 78.0, "Voltage_V": 50.0, "Rated_V": 63.0})
    to_95 = conditions.aging_rule_factor(recorded, {"Ambient_C": 95.0})
    to_125 = conditions.aging_rule_factor(recorded, {"Ambient_C": 125.0})
    assert np.isclose(to_95, float(arrhenius.acceleration(78.0, 0.88, 98.0)))  # below the rating: Arrhenius alone
    # A 125 °C ambient is 20 °C above the 105 °C rating, outside the specification: a further 2 ** (20 / 5) = 16
    # times shorter than Arrhenius alone (more than the core rule's 2 ** 1.8 for its 128 °C core).
    assert np.isclose(to_125, float(arrhenius.acceleration(78.0, 0.88, 128.0)) / 16)
    message = next(m for level, _, m in conditions.judgements(pd.Series({"Core_C": 128.0})) if level == "error")
    assert "No datasheet life applies above the rating" in message and "110 °C core of the rated-life test" in message
    # With 12 K of heating the rated-test core is 117 °C: a 112 °C core is close to it but not above.
    levels = {short: level for level, short, _ in conditions.judgements(pd.Series({"Core_C": 112.0}),
                                                                         {"ripple_heating_k": 12.0})}
    assert levels["Core 112 °C"] == "warning"


def test_an_ambient_above_the_rating_is_flagged_as_outside_the_datasheet():
    found = conditions.judgements(pd.Series({"Ambient_C": 110.0, "Core_C": 113.0}), {"ripple_heating_k": 12.0})
    ambient = [(level, message) for level, short, message in found if short == "Ambient 110 °C"]
    assert ambient and ambient[0][0] == "error" and "outside the part's specification" in ambient[0][1]
    # The core is below its 117 °C rated-test core, so only the ambient is an error.
    assert {short: level for level, short, _ in found}["Core 113 °C"] == "warning"
    assert not any(short.startswith("Ambient") for _, short, _ in
                   conditions.judgements(pd.Series({"Ambient_C": 100.0, "Core_C": 105.0})))
