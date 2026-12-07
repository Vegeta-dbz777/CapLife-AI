import numpy as np
import pandas as pd

from caplife import arrhenius
from caplife.six_rul import aging_rates, remaining_dose, to_real_log, RUL_OFFSET_H


def test_acceleration_is_the_arrhenius_equation_in_kelvin():
    k = 8.617333262e-5
    assert np.isclose(arrhenius.acceleration(95.0, 0.88, 105.0), np.exp(0.88 / k * (1 / 378.15 - 1 / 368.15)))
    assert np.isclose(arrhenius.acceleration(105.0, 0.88, 105.0), 1.0)
    # The default Ea reproduces the datasheet "2x per 10 °C" up to the 105 °C rating, and more at lower temperatures.
    assert abs(arrhenius.per_10c(95.0) - 2.08) < 0.01
    assert arrhenius.per_10c(60.0) > 2.3 and arrhenius.per_10c(40.0) > arrhenius.per_10c(60.0)


def test_wear_out_speeds_up_twice_as_steeply_above_the_rated_temperature():
    # At or below the 105 °C rating wear-out follows Arrhenius alone.
    for core in (40.0, 85.0, 105.0):
        assert np.isclose(arrhenius.wear_acceleration(core), arrhenius.acceleration(core, 0.88, 105.0))
    # Above it, a further 2x per 10 °C: life halves about every 5 °C.
    assert np.isclose(arrhenius.above_rating(115.0), 2.0) and np.isclose(arrhenius.above_rating(125.0), 4.0)
    assert np.isclose(arrhenius.wear_acceleration(125.0), arrhenius.acceleration(125.0, 0.88, 105.0) * 4.0)
    assert np.isclose(arrhenius.wear_rate(125.0, 0.5), arrhenius.wear_acceleration(125.0) * 0.125)
    assert abs(arrhenius.per_10c(105.0) - 4.0) < 0.05
    assert 15 < arrhenius.wear_acceleration(125.0) < 16  # Arrhenius alone: 3.9
    # Leakage current, and with it gas, keeps its plain Arrhenius law.
    assert np.isclose(arrhenius.leakage_factor(125.0), arrhenius.acceleration(125.0, 0.30, 25.0))


def test_wear_and_leakage_have_their_own_activation_energies():
    assert np.isclose(arrhenius.wear_rate(105.0, 1.0), 1.0)
    assert np.isclose(arrhenius.wear_rate(105.0, 0.5), 0.125)  # cube of the voltage ratio
    assert np.isclose(arrhenius.leakage_factor(25.0), 1.0)
    # Leakage (0.30 eV) rises less with temperature than wear-out (0.88 eV).
    assert arrhenius.leakage_factor(95.0) / arrhenius.leakage_factor(85.0) < arrhenius.wear_rate(95.0, 1) / arrhenius.wear_rate(85.0, 1)


def test_aging_rates_use_core_temperature_and_activation_energies():
    frame = pd.DataFrame({"Hours": [0.0, 100.0, 200.0], "Core_C": [95.0, 115.0, 85.0], "Voltage_V": 40.0, "Rated_V": 50.0})
    rates, gas, gas_rates = aging_rates(frame, {"ea_wear_ev": 0.7, "ea_leakage_ev": 0.4})
    assert np.allclose(rates[:, 0], 1.0)  # neither group used
    assert np.allclose(rates[:, 1], 0.8 ** 3)  # voltage only
    # 115 °C is 5 °C above the 110 °C core of the rated-life test (105 °C ambient + the default 5 K ripple heating).
    assert np.allclose(rates[:, 2], arrhenius.acceleration(frame["Core_C"], 0.7, 105.0) * [1.0, 2 ** 0.5, 1.0])
    no_heating = aging_rates(frame, {"ea_wear_ev": 0.7, "ea_leakage_ev": 0.4, "ripple_heating_k": 0.0})[0]
    assert np.allclose(no_heating[:, 2], arrhenius.acceleration(frame["Core_C"], 0.7, 105.0) * [1.0, 2.0, 1.0])
    assert np.allclose(rates[:, 3], rates[:, 2] * 0.8 ** 3)
    assert (gas[:, 0] == 0).all() and (gas[:, 2] != 0).all()
    # The gas clock: leakage current's Arrhenius factor (its own activation energy, 25 °C reference) x voltage ratio.
    assert np.allclose(gas_rates[:, 0], 1.0) and np.allclose(gas_rates[:, 1], 0.8)
    assert np.allclose(gas_rates[:, 3], arrhenius.acceleration(frame["Core_C"], 0.4, 25.0) * 0.8)


def test_remaining_life_is_whichever_mechanism_comes_first_each_on_its_own_clock():
    from caplife.six_rul import combine_real
    # Wear-out: 8,000 aging hours left at aging rate 4 -> 2,000 h; gas: 9,000 gas-clock hours at rate 3 -> 3,000 h.
    q = np.log(np.array([[[8000.0] * 3, [9000.0] * 3]]) + RUL_OFFSET_H)
    real = np.exp(combine_real(q, np.array([4.0]), np.array([3.0]))) - RUL_OFFSET_H
    assert np.allclose(real, 2000.0)
    # 20 °C cooler at the 0.88 / 0.30 eV defaults: wear-out slows far more, so gas now comes first.
    slow_wear = 4.0 / float(arrhenius.acceleration(95.0, 0.88, 75.0))
    slow_gas = 3.0 / float(arrhenius.acceleration(95.0, 0.30, 75.0))
    real = np.exp(combine_real(q, np.array([slow_wear]), np.array([slow_gas]))) - RUL_OFFSET_H
    assert np.allclose(real, 9000.0 / slow_gas)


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
    # Ambient above 105 °C: a further 2x per 5 °C (4x at 115 °C, 16x at 125 °C), however cool the core reads.
    assert np.isclose(arrhenius.above_rating(111.0, 117.0, 115.0), 4.0)
    assert np.isclose(arrhenius.above_rating(130.0, 110.0, 125.0), 16.0)
    # Ambient within the rating or unknown: the core rule (2x per 10 °C above the rated-test core) alone.
    assert np.isclose(arrhenius.above_rating(128.0, 110.0, 100.0), 2 ** 1.8)
    assert np.isclose(arrhenius.above_rating(128.0, 110.0), 2 ** 1.8)
    # The larger of the two applies, never both.
    assert np.isclose(arrhenius.above_rating(140.0, 110.0, 107.0), 8.0)
    assert np.isclose(arrhenius.wear_rate(125.0, 1.0, 0.88, 110.0, 125.0),
                      arrhenius.acceleration(125.0, 0.88, 105.0) * 16.0)


def test_an_ambient_entered_later_is_not_carried_back_into_the_aging_clock():
    # Core logged by the equipment, ambient written down only at the last reading.
    frame = pd.DataFrame({"Hours": [0.0, 100.0, 200.0], "Core_C": [100.0, 100.0, 112.0],
                          "Ambient_C": [np.nan, np.nan, 110.0]})
    rates = aging_rates(frame, {"ea_wear_ev": 0.88})[0][:, 2]
    assert np.allclose(rates[:2], arrhenius.acceleration(100.0, 0.88, 105.0))  # earlier readings: no ambient rule
    assert np.isclose(rates[2], arrhenius.acceleration(112.0, 0.88, 105.0) * 2.0)  # 110 °C ambient: 2x
