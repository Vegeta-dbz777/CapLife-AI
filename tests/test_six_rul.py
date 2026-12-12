import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from caplife.six_rul import MIN_READINGS, SixRULModel, example_fleet, limit_used, sequences
from caplife.six_sim import EOL_LIMITS, SIGNALS, end_of_life_causes, simulate_fleet

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts" / "six_rul"


@pytest.fixture(scope="module")
def model():
    return SixRULModel(ARTIFACTS)


def test_simulator_is_reproducible_and_stops_before_end_of_life():
    first, meta = simulate_fleet(20, seed=5)
    again, _ = simulate_fleet(20, seed=5)
    pd.testing.assert_frame_equal(first, again)
    last_hours = first.groupby("Cap_ID")["Hours"].max()
    assert (last_hours < meta.set_index("Cap_ID")["eol_h"]).all()
    for _, readings in first.groupby("Cap_ID"):
        assert readings["H2_Generated_mL_STP"].is_monotonic_increasing
        assert readings["Case_Expansion_um"].iloc[0] == 0
        assert readings["Case_Expansion_um"].min() > -1.5  # small negatives are sensor noise only
    assert set(meta["eol_cause"].str.split(", ").str[0]) <= {"capacitance", "ESR", "leakage", "expansion", "H2",
                                                             "pressure"}


def test_end_of_life_rules_match_the_documented_limits():
    base = {"Capacitance_uF": 100, "ESR_ohm": 0.1, "Leakage_uA": 10, "Case_Expansion_um": 0.0,
            "H2_Generated_mL_STP": 0.0, "Pressure_Abs_kPa": 101.3}
    assert end_of_life_causes(base, base) == []
    assert end_of_life_causes(base, {**base, "Case_Expansion_um": EOL_LIMITS["expansion_um"]}) == ["expansion"]
    assert end_of_life_causes(base, {**base, "H2_Generated_mL_STP": EOL_LIMITS["h2_ml"]}) == ["H2"]
    assert end_of_life_causes(base, {**base, "Capacitance_uF": 100 - EOL_LIMITS["capacitance_loss_pct"]}) == ["capacitance"]
    assert end_of_life_causes(base, {**base, "ESR_ohm": 0.2, "Pressure_Abs_kPa": 250}) == ["ESR", "pressure"]


def test_a_prediction_uses_only_readings_up_to_its_age(model):
    measurements, _ = example_fleet()
    readings = measurements.loc[measurements["Cap_ID"].eq("DEMO_03")].reset_index(drop=True)
    edited = readings.copy()
    edited.loc[8:, "Capacitance_uF"] *= 0.9
    original, changed = model.assess(readings), model.assess(edited)
    columns = ["RUL_low_h", "RUL_median_h", "RUL_high_h"]
    pd.testing.assert_frame_equal(original.loc[:7, columns], changed.loc[:7, columns])
    assert not original.loc[8:, columns].equals(changed.loc[8:, columns])
    assert len(sequences(readings)) == len(readings) - MIN_READINGS + 1


def test_assessment_returns_ordered_ranges_and_bounded_health(model):
    measurements, truth = example_fleet()
    for device, readings in measurements.groupby("Cap_ID"):
        result = model.assess(readings)
        predicted = result.dropna(subset=["RUL_median_h"])
        assert len(predicted) == len(readings) - MIN_READINGS + 1
        assert (predicted["RUL_low_h"] <= predicted["RUL_median_h"]).all()
        assert (predicted["RUL_median_h"] <= predicted["RUL_high_h"]).all()
        health = result.filter(like="_health_pct")
        assert ((health >= 0) & (health <= 100)).all().all()
        assert truth[device]["eol_h"] > readings["Hours"].max()


def test_too_few_readings_give_health_but_no_remaining_life(model):
    measurements, _ = example_fleet()
    readings = measurements.loc[measurements["Cap_ID"].eq("DEMO_01")].head(MIN_READINGS - 1)
    result = model.assess(readings)
    assert "RUL_median_h" not in result
    assert result["Overall_health_pct"].between(0, 100).all()


def test_met_limit_reports_end_of_life_and_zero_remaining_life(model):
    measurements, _ = example_fleet()
    readings = measurements.loc[measurements["Cap_ID"].eq("DEMO_01")].reset_index(drop=True)
    readings.loc[len(readings) - 1, "ESR_ohm"] = readings.loc[0, "ESR_ohm"] * EOL_LIMITS["esr_ratio"]
    last = model.assess(readings).iloc[-1]
    assert last["End_of_life_reached"] and last["RUL_median_h"] == 0
    assert last["ESR_ohm_health_pct"] == 0
    assert limit_used(readings)["ESR_ohm"].iloc[-1] == pytest.approx(1.0)


def test_saved_model_beats_the_trend_baseline_and_is_calibrated():
    metrics = json.loads((ARTIFACTS / "metadata.json").read_text())["test_metrics"]
    neural = metrics["neural_calibrated"]
    assert 0.75 <= neural["interval_coverage"] <= 0.90  # about 77% with the default limits
    assert neural["median_absolute_error_h"] < metrics["trend_baseline"]["median_absolute_error_h"]
    assert np.isfinite(neural["median_interval_width_h"])
    assert list(json.loads((ARTIFACTS / "metadata.json").read_text())["signals"]) == list(SIGNALS)


def test_zero_baseline_leakage_is_refused_rather_than_reported_as_end_of_life(model):
    measurements, _ = example_fleet()
    readings = measurements.loc[measurements["Cap_ID"].eq("DEMO_01")].reset_index(drop=True)
    readings.loc[0, "Leakage_uA"] = 0.0
    with pytest.raises(ValueError, match="baseline"):
        model.assess(readings)


def test_sparkline_draws_rising_flat_and_too_short_series():
    import base64
    from caplife.six_rul_page import _sparkline

    def drawing(html):
        return base64.b64decode(html.split("base64,")[1].split('"')[0]).decode()

    rising = _sparkline(pd.Series([0, 10, 20]), pd.Series([1.0, 2.0, 3.0]), "ESR", "watch")
    assert rising.startswith('<img class="caplife-spark"') and 'alt="ESR trend over 3 readings"' in rising
    svg = drawing(rising)
    points = svg.split('<polyline points="')[1].split('"')[0].split()
    ys = [float(point.split(",")[1]) for point in points]
    assert ys[0] > ys[-1]  # higher values are drawn higher up
    assert "#d4881a" in svg  # the Watch colour
    assert "4.0,20.0" in drawing(_sparkline(pd.Series([0, 10]), pd.Series([5.0, 5.0]), "H2"))  # flat: middle
    assert _sparkline(pd.Series([0]), pd.Series([1.0]), "C") == ""


def test_saved_times_follow_the_viewers_time_zone():
    from datetime import datetime
    from caplife.accounts import local_time
    assert local_time(datetime(2026, 11, 22, 20, 24), "Europe/Copenhagen") == "2026-11-22 21:24"
    assert local_time(datetime(2026, 11, 22, 20, 24), None) == "2026-11-22 20:24 UTC"
    assert local_time(datetime(2026, 11, 22, 20, 24), "Not/AZone") == "2026-11-22 20:24 UTC"


def test_simulated_gas_readings_start_at_atmosphere_and_accumulate():
    # Regression: cumulative H2 was once integrated over an unsorted time array, which pulled
    # pressure below atmospheric and held H2 at zero for long-lived capacitors.
    from caplife.six_sim import ATMOSPHERE_KPA
    measurements, _ = simulate_fleet(60, seed=2027)
    first = measurements.groupby("Cap_ID").first()
    assert (first["Pressure_Abs_kPa"] - ATMOSPHERE_KPA).abs().max() < 2.5  # measurement noise only
    final_h2 = measurements.groupby("Cap_ID")["H2_Generated_mL_STP"].last()
    assert (final_h2 > 0).all()
    for _, readings in measurements.groupby("Cap_ID"):
        assert readings["Pressure_Abs_kPa"].iloc[-1] > readings["Pressure_Abs_kPa"].iloc[0]


def test_chart_axis_fits_small_trends_and_reports_far_limits():
    from caplife.six_rul_page import _chart_domain
    # H2 rising 0 -> 0.15 mL with a 6 mL limit: axis fits the data, limit reported above.
    low, high, where = _chart_domain(pd.Series([0.0, 0.05, 0.15]), 6.0, 2)
    assert where == "above" and high < 1.0 and low < 0.0
    # Capacitance 1000 -> 985 uF with an 800 uF limit far below.
    assert _chart_domain(pd.Series([1000.0, 985.0]), 800.0, 1)[2] == "below"
    # A limit close to the readings is kept on the chart.
    low, high, where = _chart_domain(pd.Series([100.0, 180.0]), 250.0, 1)
    assert where is None and high >= 250.0


def test_three_parameter_histories_get_health_and_remaining_life(model):
    from caplife.six_rul import COMMON_SUBSET
    measurements, _ = example_fleet()
    readings = measurements.loc[measurements["Cap_ID"].eq("DEMO_02"), ["Cap_ID", "Hours", *COMMON_SUBSET]]
    result = model.assess(readings)
    last = result.iloc[-1]
    assert pd.notna(last["RUL_median_h"]) and last["RUL_low_h"] <= last["RUL_median_h"] <= last["RUL_high_h"]
    assert np.isnan(last["Pressure_Abs_kPa_health_pct"]) and not np.isnan(last["ESR_ohm_health_pct"])
    # Overall health is the share of the whole life still ahead: remaining life over predicted end-of-life age.
    assert np.isclose(last["Overall_health_pct"], 100 * last["RUL_median_h"] / (last["Hours"] + last["RUL_median_h"]))
    assert model.metrics_for(COMMON_SUBSET)["predictions"] > 0


def test_hidden_indicators_in_training_match_a_real_partial_file():
    from caplife.six_rul import COMMON_SUBSET, _subset_mask, hide_indicators, no_conditions
    from caplife.six_sim import CONDITION_COLUMNS
    measurements, _ = example_fleet()
    readings = measurements.loc[measurements["Cap_ID"].eq("DEMO_03")]
    full, varying, _, _, _ = sequences(readings, SIGNALS, details=True)
    keep = np.tile(_subset_mask(COMMON_SUBSET), (len(full), 1))
    # Hidden indicators, conditions kept: a file with three parameters and the operating conditions.
    assert np.allclose(hide_indicators(full, keep),
                       sequences(readings[["Cap_ID", "Hours", *COMMON_SUBSET, *CONDITION_COLUMNS]]))
    # Conditions hidden as well: a file with the three parameters only (time in real hours).
    assert np.allclose(hide_indicators(full, keep, no_conditions(len(full)), varying),
                       sequences(readings[["Cap_ID", "Hours", *COMMON_SUBSET]]))


def test_every_parameter_combination_is_calibrated_and_tested():
    metadata = json.loads((ARTIFACTS / "metadata.json").read_text())
    by_subset = metadata["test_metrics_by_subset"]
    assert len(by_subset) == 63 == len(metadata["conformal_adjustment_log_by_subset"])
    # Ranges are calibrated on capacitors with a mix of user limits (each capacitor counting equally); on the
    # default-limit test fleet, scored per reading, they hold the true value 75-81% of the time with
    # conditions recorded. Separate calibration for default limits reached only 78% at 12% wider ranges.
    assert all(0.75 <= metrics["interval_coverage"] <= 0.93 for metrics in by_subset.values())
    bare = metadata["test_metrics_by_subset_without_conditions"]
    assert len(bare) == 63 and all(0.77 <= m["interval_coverage"] <= 0.93 for m in bare.values())
    custom = metadata["test_metrics_by_subset_custom_limits"]
    assert len(custom) == 63 and all(0.74 <= m["interval_coverage"] <= 0.88 for m in custom.values())
    # Fewer parameters must not look more precise than all six.
    full = by_subset["+".join(SIGNALS)]["median_absolute_error_h"]
    assert by_subset["Capacitance_uF"]["median_absolute_error_h"] > full


def test_parameter_lists_keep_abbreviations_capitalised():
    from caplife.six_rul_page import _names
    assert _names(("Capacitance_uF", "ESR_ohm", "Leakage_uA")) == "capacitance, ESR and leakage current"
    assert _names(("H2_Generated_mL_STP",)) == "H₂ generated"


def test_capacitor_past_its_limit_from_the_start_gets_a_clear_message_not_a_flat_chart(model):
    from caplife.measurement_review import nasa_reference_to_caplife
    from caplife.six_rul_page import _always_at_end_of_life, _end_of_life_message
    nasa = nasa_reference_to_caplife(pd.read_csv(Path(__file__).resolve().parents[1] / "sample_data"
                                                 / "nasa_es14_reference.csv", dtype={"Cap_ID": str}))
    readings = nasa.loc[nasa["Cap_ID"].eq("ES14C1"), ["Cap_ID", "Hours", "Capacitance_uF", "ESR_ohm"]]
    assessment = model.assess(readings)
    # ES14C1's ESR doubled within 2 h of electrical overstress, and it lost over 20% of its
    # capacitance within the first day.
    assert _always_at_end_of_life(assessment)
    assert _end_of_life_message(assessment) == ("End-of-life limit first met at 2 h (ESR) and still met at "
                                                "the latest reading, 5,106 h (Capacitance).")
    healthy = model.assess(example_fleet()[0].query("Cap_ID == 'DEMO_01'"))
    assert not _always_at_end_of_life(healthy)


def test_aging_damage_does_not_heal_but_a_single_outlier_is_ignored():
    from caplife.six_rul import current_limit_used
    readings = pd.DataFrame({"Cap_ID": "X", "Hours": [0, 10, 20, 30, 40, 50, 60],
                             "ESR_ohm": [0.10, 0.19, 0.19, 0.19, 0.15, 0.14, 0.14]})
    held = limit_used(readings)["ESR_ohm"]
    assert held.is_monotonic_increasing and held.iloc[-1] == pytest.approx(0.9)  # ESR held at 1.9x
    assert current_limit_used(readings)["ESR_ohm"].iloc[-1] == pytest.approx(0.4)
    spike = readings.assign(ESR_ohm=[0.10, 0.11, 0.30, 0.11, 0.12, 0.12, 0.12])
    assert limit_used(spike)["ESR_ohm"].iloc[-1] < 0.25  # one 3x reading is not lasting damage
    assert limit_used(spike)["ESR_ohm"].iloc[2] >= 1  # but that reading itself meets the limit


def test_nasa_overstress_capacitors_stay_at_end_of_life_once_a_limit_is_held():
    from caplife.measurement_review import nasa_reference_to_caplife
    from caplife.six_rul_page import _status
    model = SixRULModel(ARTIFACTS)
    nasa = nasa_reference_to_caplife(pd.read_csv(Path(__file__).resolve().parents[1] / "sample_data"
                                                 / "nasa_es14_reference.csv", dtype={"Cap_ID": str}))
    for _, readings in nasa.groupby("Cap_ID"):
        reached = model.assess(readings[["Cap_ID", "Hours", "Capacitance_uF", "ESR_ohm"]])["End_of_life_reached"]
        flags = reached.to_numpy()
        held = next(i for i in range(len(flags) - 1) if flags[i] and flags[i + 1])
        assert flags[held:].all()  # once a limit is held, the capacitor stays at end of life
    assert _status(53, False) == "Watch"  # ESR up 47% of the way to its limit is not "Good"
    assert _status(75, False) == "Good" and _status(30, False) == "Critical"


def test_one_faulty_reading_only_affects_its_own_prediction(model):
    measurements, _ = example_fleet()
    readings = measurements.loc[measurements["Cap_ID"].eq("DEMO_03")].reset_index(drop=True)
    spiked = readings.copy()
    middle = len(readings) // 2
    spiked.loc[middle, "ESR_ohm"] = readings.loc[0, "ESR_ohm"] * 2.3  # one reading past the ESR limit
    clean, faulty = model.assess(readings), model.assess(spiked)
    assert faulty.loc[middle, "End_of_life_reached"] and faulty.loc[middle, "RUL_median_h"] == 0
    after = slice(middle + 1, None)
    assert not faulty.loc[after, "End_of_life_reached"].any()
    ratio = faulty.loc[after, "RUL_median_h"] / clean.loc[after, "RUL_median_h"]
    # Later predictions are not dragged down by the spike. The spiked reading is replaced by the median of it and
    # its neighbours, here the next (genuine, higher) ESR reading, so the next couple of predictions may move a
    # little; the larger network follows that real change more closely.
    assert ratio.between(0.85, 1.15).all()


def test_every_indicator_can_end_a_capacitors_life(model):
    measurements, truth = example_fleet()
    assert {cause.split(", ")[0] for cause in (t["eol_cause"] for t in truth.values())} == {
        "capacitance", "ESR", "leakage", "expansion", "H2", "pressure"}
    readings = measurements.loc[measurements["Cap_ID"].eq("DEMO_01")].reset_index(drop=True)
    for signal, past in (("Case_Expansion_um", EOL_LIMITS["expansion_um"] + 1),
                         ("H2_Generated_mL_STP", EOL_LIMITS["h2_ml"] + 0.1)):
        bulged = readings.copy()
        bulged.loc[len(bulged) - 3:, signal] = past  # held over the last three readings
        last = model.assess(bulged).iloc[-1]
        assert last["End_of_life_reached"] and last[f"{signal}_health_pct"] == 0


def test_user_limits_decide_end_of_life_and_health(model):
    measurements, _ = example_fleet()
    readings = measurements.loc[measurements["Cap_ID"].eq("DEMO_01")].reset_index(drop=True)
    loss = 100 * (1 - readings["Capacitance_uF"].iloc[-3:].max() / readings["Capacitance_uF"].iloc[0])
    strict = {"capacitance_loss_pct": max(5.0, loss * 0.8)}  # already passed for the last three readings
    loose = {"capacitance_loss_pct": 40.0}
    tight_last = model.assess(readings, limits=strict).iloc[-1]
    loose_last = model.assess(readings, limits=loose).iloc[-1]
    default_last = model.assess(readings).iloc[-1]
    if loss * 0.8 >= 5.0:
        assert tight_last["End_of_life_reached"] and tight_last["Limiting_indicator"] == "Capacitance"
    assert loose_last["Capacitance_uF_health_pct"] > default_last["Capacitance_uF_health_pct"]
    assert loose_last["RUL_median_h"] >= default_last["RUL_median_h"]


def test_a_looser_limit_never_shortens_and_a_tighter_never_lengthens_remaining_life(model):
    measurements, _ = example_fleet()
    readings = measurements.loc[measurements["Cap_ID"].eq("DEMO_02")].reset_index(drop=True)
    columns = ["RUL_low_h", "RUL_median_h", "RUL_high_h"]

    def hours(limits):
        hours = model.assess(readings, limits=limits, cap=False)[columns].to_numpy()[MIN_READINGS - 1:]
        assert not np.isnan(hours).any()
        return hours

    for key, values in [("capacitance_loss_pct", (12.0, 15.0, 17.5, 20.0, 27.5, 35.0, 40.0)),
                        ("esr_ratio", (1.3, 1.6, 2.0, 2.7, 3.5)),
                        ("expansion_um", (25.0, 40.0, 52.0, 70.0, 100.0))]:
        sweep = [hours({key: value}) for value in values]
        for tighter, looser in zip(sweep, sweep[1:]):
            assert (looser >= tighter - 1e-6).all(), key
    # several limits at once: loosening any one of them, or all of them, never shortens the life
    both = {"capacitance_loss_pct": 25.0, "esr_ratio": 2.5}
    base = hours(both)
    assert (hours({**both, "capacitance_loss_pct": 32.0}) >= base - 1e-6).all()
    assert (hours({**both, "esr_ratio": 3.2}) >= base - 1e-6).all()
    assert (hours({"capacitance_loss_pct": 32.0, "esr_ratio": 3.2}) >= base - 1e-6).all()
    assert (hours({**both, "capacitance_loss_pct": 15.0}) <= base + 1e-6).all()
    # the default limits give the same answer whether or not they are given
    assert np.allclose(hours(dict(EOL_LIMITS)), hours(None))


def test_limits_outside_the_trained_ranges_are_reported():
    from caplife.six_rul import limits_outside_training
    assert limits_outside_training(None) == []
    assert limits_outside_training({"capacitance_loss_pct": 60.0, "esr_ratio": 1.1}) == [
        "capacitance_loss_pct", "esr_ratio"]


def test_trend_forecast_rises_from_the_latest_reading_to_the_limit_at_end_of_life(model):
    measurements, _ = example_fleet()
    readings = measurements.loc[measurements["Cap_ID"].eq("DEMO_02")].reset_index(drop=True)
    last = model.assess(readings).iloc[-1]
    forecast = model.forecast(readings, last["RUL_median_h"])
    assert len(forecast) == len(SIGNALS) * 11  # the latest reading plus ten points to end of life
    assert forecast["Hours"].min() == readings["Hours"].iloc[-1]
    assert forecast["Hours"].max() == pytest.approx(readings["Hours"].iloc[-1] + last["RUL_median_h"])
    for _, path in forecast.groupby("signal"):
        assert path["fraction_median"].is_monotonic_increasing  # damage does not heal
        assert (path["low"] <= path["median"] + 1e-9).all() and (path["median"] <= path["high"] + 1e-9).all()
    end = forecast.loc[forecast["Hours"].eq(forecast["Hours"].max()), "fraction_median"]
    assert 0.7 < end.max() < 1.4  # the first parameter reaches about its limit at the predicted end of life


def test_models_are_calibrated_for_user_limits_and_trends():
    metadata = json.loads((ARTIFACTS / "metadata.json").read_text())
    custom = metadata["test_metrics"]["neural_calibrated_custom_limits"]
    assert 0.74 <= custom["interval_coverage"] <= 0.87
    for name, by_signal in metadata["trajectory_test_metrics"].items():
        for signal, metrics in by_signal.items():
            assert 0.7 <= metrics["interval_coverage"] <= 0.92, (name, signal)


def test_near_limit_ranges_are_calibrated_separately():
    metadata = json.loads((ARTIFACTS / "metadata.json").read_text())
    assert len(metadata["conformal_adjustment_log_near_limit_by_subset"]) == 63
    by_closeness = metadata["test_metrics_custom_limits_by_closeness_to_limit"]
    for closeness, metrics in by_closeness.items():
        assert 0.72 <= metrics["interval_coverage"] <= 0.9, closeness


def test_each_capacitor_is_assessed_with_its_own_parameters():
    import json
    from caplife import six_rul_page as page
    measurements, _ = example_fleet()
    mixed = measurements.copy()
    own = {"DEMO_01": SIGNALS, "DEMO_02": ("Capacitance_uF", "ESR_ohm"),
           "DEMO_03": ("Capacitance_uF", "Pressure_Abs_kPa", "Leakage_uA"), "DEMO_04": ("ESR_ohm",)}
    mixed = mixed.loc[mixed["Cap_ID"].isin(own)]
    for device, signals in own.items():
        mixed.loc[mixed["Cap_ID"].eq(device), [s for s in SIGNALS if s not in signals]] = np.nan
    # One reading of DEMO_02 lacks its ESR: only that reading is left out.
    gap = mixed.index[mixed["Cap_ID"].eq("DEMO_02")][3]
    mixed.loc[gap, "ESR_ohm"] = np.nan
    parsed, _ = page._parse(mixed.to_csv(index=False).encode(), "mixed", save=False)
    assert sorted(parsed["Cap_ID"].unique()) == sorted(own)  # nobody is dropped for lacking other parameters
    assert len(parsed) == len(mixed) - 1
    results = page._assess_cached(parsed, json.dumps({}), json.dumps({}), "test")
    for device, signals in own.items():
        readings, assessment = results[device]
        assert page._measured(readings) == tuple(s for s in SIGNALS if s in signals)
        health = assessment.iloc[-1].filter(like="_health_pct").drop("Overall_health_pct")
        assert health.notna().sum() == len(signals)
    fleet = page._fleet_table(results)
    assert fleet.set_index("Capacitor").loc["DEMO_02", "Parameters"] == "2 of 6"


def test_real_capacitor_check_belongs_to_this_model_and_reports_it_honestly():
    from caplife.real_capacitor_check import stored

    result = stored(ARTIFACTS)
    assert result is not None, "Rerun python -m caplife.real_capacitor_check after retraining the built-in model."
    studies = {study["study"]: study for study in result["studies"]}
    assert set(studies) == {"NASA EOS-2", "PoFINN", "NASA ES14"}
    for study in studies.values():
        assert study["crossed"] >= 6 and study["predictions"] >= 30
        assert 0 <= study["interval_coverage"] <= 1


def test_real_capacitor_crossing_is_interpolated_between_readings():
    from caplife.real_capacitor_check import crossing_h, trend_h

    history = pd.DataFrame({"Hours": [0.0, 10.0, 20.0, 30.0], "Capacitance_uF": [1000.0, 960.0, 920.0, 880.0]})
    assert crossing_h(history, 10) == pytest.approx(25.0)
    assert crossing_h(history, 20) is None
    assert trend_h(history, 20) == pytest.approx(20.0)


def test_actual_failure_ages_are_checked_against_the_predicted_range():
    from caplife import six_rul_page as page
    raw = pd.DataFrame({"Cap_ID": ["A", "A", "B", "B", "C", "C"], "Hours": [0, 100, 0, 100, 0, 100],
                        "Actual_failure_h": [500, 500, np.nan, np.nan, 300, np.nan]})
    assert page._actual_failures(raw) == {"A": 500.0, "C": 300.0}  # blank where unknown
    with pytest.raises(ValueError, match="same on every row"):
        page._actual_failures(raw.assign(Actual_failure_h=[500, 600, np.nan, np.nan, 300, 300]))
    with pytest.raises(ValueError, match="before its last reading"):
        page._actual_failures(raw.assign(Actual_failure_h=[50, 50, np.nan, np.nan, 300, 300]))
    last = pd.Series({"Hours": 1000.0, "RUL_low_h": 100.0, "RUL_high_h": 300.0, "End_of_life_reached": False})
    assert page._failure_check(1200.0, last) == "Inside"
    assert page._failure_check(1307.0, last) == "Outside: 7 h after"
    assert page._failure_check(1050.0, last) == "Outside: 50 h before"
    assert page._failure_check(None, last) == ""
    last["End_of_life_reached"] = True
    assert page._failure_check(1010.0, last) == page.LIMIT_MET


def test_a_capacitor_past_its_limit_gets_plain_words_on_the_remaining_life_chart():
    import json
    from caplife import six_rul_page as page
    hours = [0.0, 100.0, 200.0]
    assessment = pd.DataFrame({"Hours": hours, "RUL_low_h": [300.0, 100.0, 0.0], "RUL_median_h": [400.0, 150.0, 0.0],
                               "RUL_high_h": [500.0, 200.0, 0.0], "End_of_life_reached": [False, False, True]})
    spec = json.dumps(page._rul_chart(assessment, 212.0).to_dict())
    assert "Limit Met at Latest Reading" in spec and "200 (limit already met)" in spec
    assert "Not checked" in spec and "Limit Met at (h)" in spec
    assert "200 \\u2013 200" not in spec and "0 \\u2013 0" not in spec  # no empty ranges
