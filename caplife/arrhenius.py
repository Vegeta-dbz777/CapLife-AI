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

The app uses the default activation energies in the background (0.88 eV matches the datasheets' "life doubles every
10 °C cooler" rule); the simulated training capacitors carry their own.

**Above the rated temperature** (the ambient a datasheet rates the capacitor for, usually 105 °C, given per
capacitor in the data) no datasheet life applies: the part is outside its specification, and the seal, the
electrolyte's vapour pressure and gas generation get worse far faster than the Arrhenius law alone predicts. So
with the ambient above the rating, wear-out speeds up a further 2x for every 3 °C of ambient above it, worked
out per degree (about 1.26x per °C: 3.2x at 5 °C over, 10x at 10 °C, 102x at 20 °C), on top of Arrhenius. At or below the rating the Arrhenius law applies
alone. This is a conservative engineering assumption, not a measured law. The simulated training capacitors run
at ambients up to their 105 °C rating, so it never changes their data.
"""
from __future__ import annotations

import numpy as np

BOLTZMANN_EV_PER_K = 8.617333262e-5
KELVIN_OFFSET = 273.15
WEAR_REFERENCE_C = 105.0  # wear-out aging rate 1 at this core temperature and rated voltage
DEFAULT_RATED_TEMP_C = 105.0  # a datasheet's rated (upper category) temperature: the ambient of its life test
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
# With the ambient above the rated temperature wear-out speeds up by a further 2x per this many °C of ambient.
ABOVE_RATING_DOUBLING_K = 3.0  # a further 2x per 3 °C over the rating: about 1.26x per °C


def acceleration(temperature_c, ea_ev, reference_c):
    """Arrhenius acceleration factor at ``temperature_c`` relative to ``reference_c`` (both in °C)."""
    t = np.asarray(temperature_c, dtype=float) + KELVIN_OFFSET
    return np.exp(np.asarray(ea_ev, dtype=float) / BOLTZMANN_EV_PER_K * (1 / (reference_c + KELVIN_OFFSET) - 1 / t))


def above_rating(ambient_c, rated_temp_c=DEFAULT_RATED_TEMP_C):
    """Extra wear-out speed-up with the ambient above the rated temperature: 2 per ``ABOVE_RATING_DOUBLING_K`` of
    ambient above it; 1 at or below it, or where the ambient is unknown (NaN)."""
    excess = np.asarray(ambient_c, dtype=float) - np.asarray(rated_temp_c, dtype=float)
    return 2.0 ** (np.maximum(np.nan_to_num(excess, nan=0.0), 0.0) / ABOVE_RATING_DOUBLING_K)


def wear_acceleration(core_c, ea_ev=DEFAULT_EA_WEAR_EV, ambient_c=np.nan, rated_temp_c=DEFAULT_RATED_TEMP_C):
    """Wear-out aging speed relative to a 105 °C core: Arrhenius on the core temperature, times the extra speed-up
    when the ambient is above the rated temperature (see ``above_rating``)."""
    return acceleration(core_c, ea_ev, WEAR_REFERENCE_C) * above_rating(ambient_c, rated_temp_c)


def wear_rate(core_c, voltage_ratio, ea_ev=DEFAULT_EA_WEAR_EV, ambient_c=np.nan, rated_temp_c=DEFAULT_RATED_TEMP_C):
    """Wear-out aging rate relative to a 105 °C core at rated voltage: the wear-out acceleration times
    (V / V_rated)^3."""
    return wear_acceleration(core_c, ea_ev, ambient_c, rated_temp_c) * np.asarray(voltage_ratio, dtype=float) ** 3


def leakage_factor(core_c, ea_ev=DEFAULT_EA_LEAKAGE_EV):
    """Leakage current at the operating core temperature relative to its 25 °C value."""
    return acceleration(core_c, ea_ev, LEAKAGE_REFERENCE_C)


def per_10c(temperature_c, ea_ev=DEFAULT_EA_WEAR_EV) -> float:
    """How many times faster wear-out runs 10 °C above ``temperature_c`` by the Arrhenius law (for explanations)."""
    return float(wear_acceleration(temperature_c + 10, ea_ev) / wear_acceleration(temperature_c, ea_ev))
