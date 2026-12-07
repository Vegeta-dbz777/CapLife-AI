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
    # Leakage current, and with it gas, keeps its plain Arrhenius law.
    assert np.isclose(arrhenius.leakage_factor(125.0), arrhenius.acceleration(125.0, 0.30, 25.0))


def test_wear_and_leakage_have_their_own_activation_energies():
    seal = arrhenius.SEAL_RATE
    assert np.isclose(arrhenius.wear_rate(105.0, 1.0), 1.0 + seal)
    assert np.isclose(arrhenius.wear_rate(105.0, 0.5), 0.25 + seal)  # square of the voltage ratio
    assert np.isclose(arrhenius.leakage_factor(25.0), 1.0)
    # Leakage (0.30 eV) rises less with temperature than wear-out (0.88 eV).
    assert arrhenius.leakage_factor(95.0) / arrhenius.leakage_factor(85.0) < arrhenius.wear_rate(95.0, 1) / arrhenius.wear_rate(85.0, 1)


def test_datasheet_rated_life_and_seal_aging():
    # A capacitor rated for 8,000 h ages half as fast as a 4,000 h one; unknown counts as 4,000 h.
    assert np.isclose(arrhenius.life_factor(8000.0), 0.5) and np.isclose(arrhenius.life_factor(np.nan), 1.0)
    # The rated life is quoted at the rated temperature: 3,000 h at 125 °C is far more than 3,000 h at 105 °C.
    assert np.isclose(arrhenius.life_factor(3000.0, 125.0), 4000.0 / (3000.0 * arrhenius.acceleration(125.0, 0.72, 105.0)))
    # However cool, the seal keeps aging: life never stretches beyond 1 / SEAL_RATE times the 105 °C value.
    assert arrhenius.wear_rate(20.0, 0.5) > arrhenius.SEAL_RATE
    assert arrhenius.wear_rate(105.0, 1.0) / arrhenius.wear_rate(20.0, 0.5) < 1.05 / arrhenius.SEAL_RATE


def test_aging_rates_use_core_temperature_and_activation_energies():
    frame = pd.DataFrame({"Hours": [0.0, 100.0, 200.0], "Core_C": [95.0, 115.0, 85.0], "Voltage_V": 40.0, "Rated_V": 50.0})
    rates, gas, gas_rates = aging_rates(frame, {"ea_wear_ev": 0.7, "ea_leakage_ev": 0.4})
    seal = arrhenius.SEAL_RATE
    # Variant 4 t + 2 v + r: temperature, voltage, rated life (not recorded here, so r changes nothing).
    assert np.allclose(rates[:, 0], 1.0 + seal)  # no group used
    assert np.allclose(rates[:, 2], 0.8 ** 2 + seal)  # voltage only
    # No ambient or ripple recorded: the ambient is taken as the core, so 115 °C is 10 °C over the 105 °C rating.
    heat = arrhenius.acceleration(frame["Core_C"], 0.7, 105.0) * [1.0, 2 ** (10 / 3), 1.0]
    assert np.allclose(rates[:, 4], heat + seal)
    # A 125 °C part is within its rating there.
    rated = aging_rates(frame.assign(Rated_Temp_C=125.0), {"ea_wear_ev": 0.7, "ea_leakage_ev": 0.4})[0]
    assert np.allclose(rated[:, 4], arrhenius.acceleration(frame["Core_C"], 0.7, 105.0) + seal)
    assert np.allclose(rates[:, 6], heat * 0.8 ** 2 + seal)
    assert np.allclose(rates[:, 7], rates[:, 6])
    # With the rated life recorded, a 10,000 h part ages 4,000 / 10,000 as fast (before the seal's own aging).
    life = aging_rates(frame.assign(Rated_Life_h=10000.0), {"ea_wear_ev": 0.7, "ea_leakage_ev": 0.4})[0]
    assert np.allclose(life[:, 7], heat * 0.8 ** 2 * 0.4 + seal) and np.allclose(life[:, 6], rates[:, 6])
    assert (gas[:, 0] == 0).all() and (gas[:, 4] != 0).all()
    # The gas clock: leakage current's Arrhenius factor (its own activation energy, 25 °C reference) x voltage ratio.
    assert np.allclose(gas_rates[:, 0], 1.0) and np.allclose(gas_rates[:, 2], 0.8)
    assert np.allclose(gas_rates[:, 6], arrhenius.acceleration(frame["Core_C"], 0.4, 25.0) * 0.8)


def test_remaining_life_is_whichever_mechanism_comes_first_each_on_its_own_clock():
    from caplife.six_rul import combine_real
    # Wear-out: 8,000 aging hours left at aging rate 4 -> 2,000 h; gas: 9,000 gas-clock hours at rate 3 -> 3,000 h.
    q = np.log(np.array([[[8000.0] * 3, [9000.0] * 3]]) + RUL_OFFSET_H)
    real = np.exp(combine_real(q, np.array([4.0]), np.array([3.0]))) - RUL_OFFSET_H
    assert np.allclose(real, 2000.0)
    # 20 °C cooler at the 0.72 / 0.30 eV defaults: wear-out slows far more, so gas now comes first.
    slow_wear = 4.0 / float(arrhenius.acceleration(95.0, 0.72, 75.0))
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
    # Above the rated temperature: a further 2x per 3 °C of ambient over it, per degree (2 ** (1/3) = 1.26x per °C).
    assert np.isclose(arrhenius.above_rating(106.0), 2 ** (1 / 3)) and np.isclose(arrhenius.above_rating(108.0), 2.0)
    assert np.isclose(arrhenius.above_rating(111.0), 4.0) and np.isclose(arrhenius.above_rating(125.0), 2 ** (20 / 3))
    assert np.isclose(arrhenius.above_rating(91.0, 85.0), 4.0)  # an 85 °C part at 91 °C
    seal = arrhenius.SEAL_RATE
    assert np.isclose(arrhenius.wear_rate(130.0, 1.0, 0.88, 125.0),
                      arrhenius.acceleration(130.0, 0.88, 105.0) * 2 ** (20 / 3) + seal)
    assert np.isclose(arrhenius.wear_rate(130.0, 0.5, 0.88, 125.0) - seal,
                      (arrhenius.wear_rate(130.0, 1.0, 0.88, 125.0) - seal) / 4)


def test_an_ambient_entered_later_is_not_carried_back_into_the_aging_clock():
    # Core logged by the equipment, ambient written down only at the last reading.
    frame = pd.DataFrame({"Hours": [0.0, 100.0, 200.0], "Core_C": [100.0, 100.0, 112.0],
                          "Ambient_C": [np.nan, np.nan, 110.0]})
    rates = aging_rates(frame, {"ea_wear_ev": 0.88})[0][:, 4] - arrhenius.SEAL_RATE
    assert np.allclose(rates[:2], arrhenius.acceleration(100.0, 0.88, 105.0))  # earlier readings: no ambient rule
    assert np.isclose(rates[2], arrhenius.acceleration(112.0, 0.88, 105.0) * 2 ** (5 / 3))  # 110 °C ambient
