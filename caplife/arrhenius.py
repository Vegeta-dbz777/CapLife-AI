"""Arrhenius temperature dependence of capacitor aging, shared by the simulator, the networks and the pages.

A thermally activated process runs at a rate proportional to exp(-Ea / (k_B T)), with T the absolute
temperature in kelvin. Relative to a reference temperature the acceleration factor is

    AF(T) = exp( Ea / k_B * (1 / T_ref - 1 / T) ),

so a process with activation energy Ea runs AF times faster at T than at T_ref. Two processes with
their own activation energies are used:

- **Wear-out** (electrolyte loss and the oxide degradation that comes with it): it lowers capacitance
  and raises ESR and leakage current. Reference: the rated temperature (105 °C) at rated voltage, where
  the aging rate is 1. The rate also grows with the cube of applied over rated voltage. The default
  Ea = 0.88 eV gives the familiar "2x per 10 °C" at 105 °C; at lower temperatures the same Ea speeds
  aging up more per 10 °C (about 2.4x at 60 °C), as Arrhenius requires.
- **Leakage current** at the operating temperature, which drives gas (H2) generation, and through it
  internal pressure and case expansion. Reference: 25 °C, where leakage is measured.

Users set both activation energies for their capacitor series; the defaults apply otherwise.

**Above the rated temperature** no datasheet life applies: manufacturers rate life only up to it, and above it
the seal, the electrolyte's vapour pressure and gas generation get worse faster than the Arrhenius law alone
predicts, so capacitors run there fail much sooner (often suddenly). Wear-out aging above the rating therefore
gets an extra factor of 2 for every 10 °C of core temperature above it, on top of Arrhenius: with the default
activation energy, life halves about every 5 °C above the rating instead of every 10 °C. This is a conservative
engineering assumption, not a measured law.
"""
from __future__ import annotations

import numpy as np

BOLTZMANN_EV_PER_K = 8.617333262e-5
KELVIN_OFFSET = 273.15
WEAR_REFERENCE_C = 105.0  # rated temperature: wear-out aging rate 1 at rated voltage
LEAKAGE_REFERENCE_C = 25.0  # leakage current is measured at 25 °C

DEFAULT_EA_WEAR_EV = 0.88
DEFAULT_EA_LEAKAGE_EV = 0.30
# Ranges the simulated training capacitors cover; users can enter values inside them.
EA_WEAR_RANGE_EV = (0.6, 1.1)
EA_LEAKAGE_RANGE_EV = (0.2, 0.45)
# Keys under which a capacitor's activation energies travel with its end-of-life limits.
EA_WEAR_KEY = "ea_wear_ev"
EA_LEAKAGE_KEY = "ea_leakage_ev"
ACTIVATION_DEFAULTS = {EA_WEAR_KEY: DEFAULT_EA_WEAR_EV, EA_LEAKAGE_KEY: DEFAULT_EA_LEAKAGE_EV}
ACTIVATION_RANGES = {EA_WEAR_KEY: EA_WEAR_RANGE_EV, EA_LEAKAGE_KEY: EA_LEAKAGE_RANGE_EV}
ACTIVATION_LABELS = {EA_WEAR_KEY: "Activation energy, wear-out", EA_LEAKAGE_KEY: "Activation energy, leakage current"}
# Above the rated temperature wear-out speeds up by a further 2x per this many °C of core temperature.
ABOVE_RATING_DOUBLING_K = 10.0


def acceleration(temperature_c, ea_ev, reference_c):
    """Arrhenius acceleration factor at ``temperature_c`` relative to ``reference_c`` (both in °C)."""
    t = np.asarray(temperature_c, dtype=float) + KELVIN_OFFSET
    return np.exp(np.asarray(ea_ev, dtype=float) / BOLTZMANN_EV_PER_K * (1 / (reference_c + KELVIN_OFFSET) - 1 / t))


def above_rating(core_c):
    """Extra wear-out speed-up above the rated temperature: 2 per ``ABOVE_RATING_DOUBLING_K`` of core temperature
    above it (1 at or below the rating)."""
    excess = np.maximum(np.asarray(core_c, dtype=float) - WEAR_REFERENCE_C, 0.0)
    return 2.0 ** (excess / ABOVE_RATING_DOUBLING_K)


def wear_acceleration(core_c, ea_ev=DEFAULT_EA_WEAR_EV):
    """Wear-out aging speed at the core temperature relative to the rated temperature: Arrhenius, times the extra
    speed-up above the rating."""
    return acceleration(core_c, ea_ev, WEAR_REFERENCE_C) * above_rating(core_c)


def wear_rate(core_c, voltage_ratio, ea_ev=DEFAULT_EA_WEAR_EV):
    """Wear-out aging rate relative to rated temperature and voltage: the wear-out acceleration times
    (V / V_rated)^3."""
    return wear_acceleration(core_c, ea_ev) * np.asarray(voltage_ratio, dtype=float) ** 3


def leakage_factor(core_c, ea_ev=DEFAULT_EA_LEAKAGE_EV):
    """Leakage current at the operating core temperature relative to its 25 °C value."""
    return acceleration(core_c, ea_ev, LEAKAGE_REFERENCE_C)


def per_10c(temperature_c, ea_ev=DEFAULT_EA_WEAR_EV) -> float:
    """How many times faster wear-out runs 10 °C above ``temperature_c`` (for explanations)."""
    return float(wear_acceleration(temperature_c + 10, ea_ev) / wear_acceleration(temperature_c, ea_ev))
