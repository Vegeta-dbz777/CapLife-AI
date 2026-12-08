import numpy as np
import pandas as pd

from caplife import arrhenius
from caplife.six_rul import aging_rates, remaining_dose, to_real_log, RUL_OFFSET_H


def test_acceleration_is_the_arrhenius_equation_in_kelvin():
    k = 8.617333262e-5
    assert np.isclose(arrhenius.acceleration(95.0, 0.88, 105.0), np.exp(0.88 / k * (1 / 378.15 - 1 / 368.15)))
    assert np.isclose(arrhenius.acceleration(105.0, 0.88, 105.0), 1.0)
    # The default Ea reproduces the datasheet "2x per 10 °C" across 40-105 °C.
    assert 1.75 < arrhenius.per_10c(95.0) < 1.9 and 2.1 < arrhenius.per_10c(45.0) < 2.3
    assert np.isclose(float(arrhenius.wear_acceleration(105.0) / arrhenius.wear_acceleration(45.0)), 2 ** 6, rtol=0.05)


def test_below_its_rated_temperature_wear_out_follows_arrhenius_alone():
    # Ambient at or below the capacitor's rating (or unknown): the Arrhenius law on the core temperature, nothing more.
    for core, ambient in ((40.0, 35.0), (85.0, 80.0), (110.0, 105.0), (120.0, np.nan)):
        assert np.isclose(arrhenius.wear_acceleration(core, 0.88, ambient), arrhenius.acceleration(core, 0.88, 105.0))
    assert np.isclose(arrhenius.above_rating(105.0), 1.0) and np.isclose(arrhenius.above_rating(np.nan), 1.0)
    assert np.isclose(arrhenius.above_rating(120.0, 125.0), 1.0)  # a 125 °C part at 120 °C is within its rating
    # Gas generation follows exactly the same law (times the voltage ratio, not its square).
    for core, ambient in ((40.0, 35.0), (85.0, 80.0), (118.0, 110.0)):
        assert np.isclose(arrhenius.gas_rate(core, 0.8, 0.8, ambient), arrhenius.wear_acceleration(core, 0.8, ambient) * 0.8)


def test_wear_rate_is_strictly_arrhenius_times_voltage_squared():
    assert np.isclose(arrhenius.wear_rate(105.0, 1.0), 1.0)
    assert np.isclose(arrhenius.wear_rate(105.0, 0.5), 0.25)  # square of the voltage ratio
    # Below the rating, any temperature change scales both rates by exactly the Arrhenius factor, however cool.
    for hot, cool in ((95.0, 85.0), (60.0, 40.0), (40.0, 20.0)):
        factor = arrhenius.acceleration(hot, 0.72, cool)
        assert np.isclose(arrhenius.wear_rate(hot, 0.7) / arrhenius.wear_rate(cool, 0.7), factor)
        assert np.isclose(arrhenius.gas_rate(hot, 0.7) / arrhenius.gas_rate(cool, 0.7), factor)


def test_datasheet_rated_life_and_life_limit():
    # A capacitor rated for 8,000 h ages half as fast as a 4,000 h one; unknown counts as 4,000 h.
    assert np.isclose(arrhenius.life_factor(8000.0), 0.5) and np.isclose(arrhenius.life_factor(np.nan), 1.0)
    # The rated life is quoted at the rated temperature: 3,000 h at 125 °C is far more than 3,000 h at 105 °C.
    assert np.isclose(arrhenius.life_factor(3000.0, 125.0), 4000.0 / (3000.0 * arrhenius.acceleration(125.0, 0.72, 105.0)))
    # Both clocks scale with the rated life alike.
    assert np.isclose(arrhenius.gas_rate(85.0, 0.8, rated_life_h=8000.0), arrhenius.gas_rate(85.0, 0.8) * 0.5)
    # The age limit: median 15 years, 80% range 14-16 years, and the spread that draws it.
    low, mid, high = (h / 8760 for h in arrhenius.LIFE_LIMIT_H)
    assert np.allclose([low, mid, high], [14.0, 15.0, 16.0])
    assert np.isclose(15.0 * np.exp(1.2816 * arrhenius.LIFE_LIMIT_SPREAD), 16.0, rtol=0.005)
    assert np.isclose(15.0 * np.exp(-1.2816 * arrhenius.LIFE_LIMIT_SPREAD), 14.0, rtol=0.005)


def test_life_limit_caps_each_percentile_less_the_age():
    from caplife.six_rul import cap_at_life_limit
    age = np.array([0.0, 50_000.0, 200_000.0])
    big = np.full(3, 1e7)
    low, mid, high = cap_at_life_limit(age, big, big, big)
    assert np.allclose(mid, np.maximum(arrhenius.LIFE_LIMIT_H[1] - age, 0))
    assert (low <= mid).all() and (mid <= high).all() and high[-1] == 0.0
    # Lives well inside the limit are untouched.
    small = np.full(3, 1000.0)
    assert np.allclose(cap_at_life_limit(age[:2], small[:2], small[:2], small[:2])[1], 1000.0)


def test_aging_rates_use_core_temperature_and_activation_energies():
    frame = pd.DataFrame({"Hours": [0.0, 100.0, 200.0], "Core_C": [95.0, 115.0, 85.0], "Voltage_V": 40.0, "Rated_V": 50.0})
    rates, gas, gas_rates = aging_rates(frame, {"ea_wear_ev": 0.7})
    # Variant 4 t + 2 v + r: temperature, voltage, rated life (not recorded here, so r changes nothing).
    assert np.allclose(rates[:, 0], 1.0)  # no group used
    assert np.allclose(rates[:, 2], 0.8 ** 2)  # voltage only
    # No ambient or ripple recorded: the ambient is taken as the core, so 115 °C is 10 °C over the 105 °C rating.
    heat = arrhenius.acceleration(frame["Core_C"], 0.7, 105.0) * [1.0, 2 ** (10 / 3), 1.0]
    assert np.allclose(rates[:, 4], heat)
    # A 125 °C part is within its rating there.
    rated = aging_rates(frame.assign(Rated_Temp_C=125.0), {"ea_wear_ev": 0.7})[0]
    assert np.allclose(rated[:, 4], arrhenius.acceleration(frame["Core_C"], 0.7, 105.0))
    assert np.allclose(rates[:, 6], heat * 0.8 ** 2)
    assert np.allclose(rates[:, 7], rates[:, 6])
    # With the rated life recorded, a 10,000 h part ages 4,000 / 10,000 as fast.
    life, _, life_gas = aging_rates(frame.assign(Rated_Life_h=10000.0), {"ea_wear_ev": 0.7})
    assert np.allclose(life[:, 7], heat * 0.8 ** 2 * 0.4) and np.allclose(life[:, 6], rates[:, 6])
    assert np.allclose(life_gas[:, 7], heat * 0.8 * 0.4)
    # The gas clock: the same Arrhenius factor x the voltage ratio; gas over aging depends on the voltage alone.
    assert np.allclose(gas_rates[:, 0], 1.0) and np.allclose(gas_rates[:, 2], 0.8)
    assert np.allclose(gas_rates[:, 6], heat * 0.8)
    assert np.allclose(gas[:, 0], 0.0) and np.allclose(gas[:, 6], np.log10(1 / 0.8))


def test_remaining_life_is_whichever_mechanism_comes_first_each_on_its_own_clock():
    from caplife.six_rul import combine_real
    # Wear-out: 8,000 aging hours left at aging rate 4 -> 2,000 h; gas: 9,000 gas-clock hours at rate 3 -> 3,000 h.
    q = np.log(np.array([[[8000.0] * 3, [9000.0] * 3]]) + RUL_OFFSET_H)
    real = np.exp(combine_real(q, np.array([4.0]), np.array([3.0]))) - RUL_OFFSET_H
    assert np.allclose(real, 2000.0)
    # 20 °C cooler: both clocks slow by the same Arrhenius factor, so remaining life grows by exactly that factor.
    factor = float(arrhenius.acceleration(95.0, 0.72, 75.0))
    real = np.exp(combine_real(q, np.array([4.0 / factor]), np.array([3.0 / factor]))) - RUL_OFFSET_H
    assert np.allclose(real, 2000.0 * factor)


def test_remaining_dose_integrates_each_readings_rate_until_the_next():
    hours = np.array([0.0, 100.0, 300.0])
    rates = np.array([1.0, 2.0, 0.5])
    # From 100 h to 500 h: 200 h at 2, then 200 h at 0.5 -> 500 equivalent hours.
    assert np.allclose(remaining_dose(hours, rates, np.array([100.0, 300.0]), 500.0), [500.0, 100.0])
    two = np.column_stack([rates, rates * 3])
    assert np.allclose(remaining_dose(hours, two, np.array([100.0]), 500.0), [[500.0, 1500.0]])


def test_remaining_aging_becomes_real_hours_by_the_aging_rate():
    q = np.log(np.array([[1000.0, 2000.0, 4000.0]]) + RUL_OFFSET_H)
    real = np.exp(to_real_log(q, np.array([2.0]))) - RUL_OFFSET_H
    assert np.allclose(real, [[500.0, 1000.0, 2000.0]])


def test_an_ambient_above_the_rating_speeds_wear_out_up_far_more_steeply():
    # Above the rated temperature: a further 2x per 3 °C of ambient over it, per degree (2 ** (1/3) = 1.26x per °C).
    assert np.isclose(arrhenius.above_rating(106.0), 2 ** (1 / 3)) and np.isclose(arrhenius.above_rating(108.0), 2.0)
    assert np.isclose(arrhenius.above_rating(111.0), 4.0) and np.isclose(arrhenius.above_rating(125.0), 2 ** (20 / 3))
    assert np.isclose(arrhenius.above_rating(91.0, 85.0), 4.0)  # an 85 °C part at 91 °C
    assert np.isclose(arrhenius.wear_rate(130.0, 1.0, 0.88, 125.0),
                      arrhenius.acceleration(130.0, 0.88, 105.0) * 2 ** (20 / 3))
    assert np.isclose(arrhenius.wear_rate(130.0, 0.5, 0.88, 125.0), arrhenius.wear_rate(130.0, 1.0, 0.88, 125.0) / 4)


def test_an_ambient_entered_later_is_not_carried_back_into_the_aging_clock():
    # Core logged by the equipment, ambient written down only at the last reading.
    frame = pd.DataFrame({"Hours": [0.0, 100.0, 200.0], "Core_C": [100.0, 100.0, 112.0],
                          "Ambient_C": [np.nan, np.nan, 110.0]})
    rates = aging_rates(frame, {"ea_wear_ev": 0.88})[0][:, 4]
    assert np.allclose(rates[:2], arrhenius.acceleration(100.0, 0.88, 105.0))  # earlier readings: no ambient rule
    assert np.isclose(rates[2], arrhenius.acceleration(112.0, 0.88, 105.0) * 2 ** (5 / 3))  # 110 °C ambient


def _life_on_the_datasheet_test(six_sim, device) -> float:
    """Hours to the first default limit at the rated temperature (ambient), rated voltage and rated ripple current."""
    core = six_sim.RATED_TEMP_C + six_sim.SIMULATED_RIPPLE_HEATING_K
    tau = device["tau_rated_h"] / float(arrhenius.wear_acceleration(core, device["ea_wear_ev"], six_sim.RATED_TEMP_C,
                                                                    six_sim.RATED_TEMP_C))
    test = {**device, "change_h": np.inf, "tau_h": tau, "tau2_h": tau}
    for suffix in ("", "2"):
        test.update({f"ambient{suffix}_C": six_sim.RATED_TEMP_C, f"core{suffix}_C": core,
                     f"voltage{suffix}_ratio": 1.0, f"ripple{suffix}_ratio": 1.0})
    hours = np.linspace(0, 8 * device["series_life_h"], 16001)
    truth = six_sim._state(test, hours)
    base = {k: v[0] for k, v in truth.items()}
    ended = lambda i: bool(six_sim.end_of_life_causes(base, {k: v[i] for k, v in truth.items()}))
    low, high = 0, len(hours) - 1
    assert ended(high)
    while high - low > 1:  # every indicator only moves toward its limit
        middle = (low + high) // 2
        low, high = (low, middle) if ended(middle) else (middle, high)
    return float(hours[high])


def test_simulated_lives_come_from_chemistry_and_fall_early_or_late_around_the_rated_life():
    """On the datasheet test a simulated capacitor's life is not tied to its rated life: its series, electrolyte
    fill, seal and own drift traits move it, so about half end before the rated life and half after, with the same
    spread by ratio either way (a 5,000 h part: 80% within about 3,200-7,600 h), and some far from it either way."""
    from caplife import six_sim
    rng = np.random.default_rng(5)
    ratios = []
    for _ in range(400):
        device = six_sim._device(rng)
        ratios.append(_life_on_the_datasheet_test(six_sim, device) / device["rated_life_h"])
    ratios = np.log(ratios)
    assert 0.4 <= np.mean(ratios < 0) <= 0.6  # as likely early as late
    p10, median, p90 = np.percentile(ratios, [10, 50, 90])
    assert abs(median) < 0.05
    assert np.log(0.55) < p10 < np.log(0.75) and np.log(1.3) < p90 < np.log(1.8)
    assert 0.75 < (p90 - median) / (median - p10) < 1.33  # about the same factor either way
    assert (ratios < np.log(0.6)).any() and (ratios > np.log(1.6)).any()


def test_dry_out_takes_the_electrolyte_over_the_rate_it_escapes():
    from caplife import six_sim
    base = six_sim.dry_out_tau(5000.0, 0.72)
    assert np.isclose(six_sim.dry_out_tau(10000.0, 0.72), 2 * base)  # a series that lives twice as long
    assert np.isclose(six_sim.dry_out_tau(5000.0, 0.72, fill=1.1), 1.1 * base)  # more electrolyte
    assert np.isclose(six_sim.dry_out_tau(5000.0, 0.72, seal_leak=1.25), base / 1.25)  # a leakier seal
    # The typical capacitor of the series lasts about its series' life on the endurance test, whatever its
    # activation energy: the median capacitor lasts exactly that (``UNIT_MEDIAN_CENTRING``).
    for ea in (0.6, 0.72, 0.85):
        device = {**six_sim.NOMINAL_TRAITS, "ea_wear_ev": ea, "rated_life_h": 5000.0, "series_life_h": 5000.0,
                  "rated_temp_c": six_sim.RATED_TEMP_C, "rated_V": 1.0, "rated_ripple_A": 1.0, "ripple_Hz": 120.0,
                  "tau_rated_h": six_sim.dry_out_tau(5000.0, ea)}
        life = _life_on_the_datasheet_test(six_sim, device)
        assert np.isclose(life, 5000.0 * six_sim.UNIT_MEDIAN_CENTRING, rtol=0.01), (ea, life)
