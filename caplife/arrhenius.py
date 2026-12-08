"""Arrhenius temperature dependence of capacitor aging, shared by the simulator, the networks and the pages.

A thermally activated process runs at a rate proportional to exp(-Ea / (k_B T)), with T the absolute
temperature in kelvin. Relative to a reference temperature the acceleration factor is

    AF(T) = exp( Ea / k_B * (1 / T_ref - 1 / T) ),

so a process with activation energy Ea runs AF times faster at T than at T_ref. Two processes with
their own activation energies are used:

Temperature acts on every way a capacitor's life ends through one Arrhenius factor, so below the rated
temperature a temperature change scales remaining life by exactly that factor:

- **Wear-out** (electrolyte loss and the oxide degradation that comes with it): it lowers capacitance
  and raises ESR and leakage current. Reference: a 105 °C core at rated voltage, where a capacitor rated for
  4,000 h ages at rate 1. The default Ea = 0.72 eV gives the manufacturers' "life doubles every 10 °C cooler"
  rule across 40-105 °C (1.8x per 10 °C near 100 °C, 2.2x near 50 °C).
  Applied voltage below the rating lengthens life by (V_rated / V)^2 (a datasheet-style voltage factor:
  about 1.4x at 85% of the rated voltage, 2.8x at 60%), and a capacitor rated for more hours ages
  proportionally slower (rate times 4,000 h over its rated life).
- **Gas** (hydrogen from the leakage current, and through it internal pressure and case expansion): it speeds up
  with temperature by the same Arrhenius factor, and with the voltage ratio.

**Life limit.** However cool and lightly loaded, no capacitor lasts for ever: the seal and electrolyte age
whatever the temperature, and makers cap their own life estimates (Chemi-Con at 15 years). Total life is therefore
capped at 15 years (``LIFE_LIMIT_H``: 14, 15 and 16 years for the 10th, 50th and 90th percentiles), applied on
top of the Arrhenius
prediction; it only matters where the Arrhenius law alone would give longer.

The app uses the default activation energy in the background; the simulated training capacitors carry their
own.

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

DEFAULT_EA_WEAR_EV = 0.72  # doubles life per 10 °C cooler across 40-105 °C, as datasheets state
DEFAULT_EA_LEAKAGE_EV = 0.30  # leakage current's own temperature law, used only to size gas generation at 105 °C
# Ranges the simulated training capacitors cover.
EA_WEAR_RANGE_EV = (0.6, 0.85)
# Key under which a capacitor's activation energy travels with its end-of-life limits.
EA_WEAR_KEY = "ea_wear_ev"
ACTIVATION_DEFAULTS = {EA_WEAR_KEY: DEFAULT_EA_WEAR_EV}
ACTIVATION_RANGES = {EA_WEAR_KEY: EA_WEAR_RANGE_EV}
ACTIVATION_LABELS = {EA_WEAR_KEY: "Activation energy"}
# With the ambient above the rated temperature wear-out speeds up by a further 2x per this many °C of ambient.
ABOVE_RATING_DOUBLING_K = 3.0  # a further 2x per 3 °C over the rating: about 1.26x per °C
# Applied voltage below the rating: life times (V_rated / V) ** VOLTAGE_EXPONENT.
VOLTAGE_EXPONENT = 2.0
# Datasheet rated life (h at the rated temperature, rated voltage and rated ripple). The wear-out clock runs in hours
# of a 4,000 h capacitor; a capacitor rated for more hours ages proportionally slower. Unknown: 4,000 h.
REFERENCE_LIFE_H = 4000.0
DEFAULT_RATED_LIFE_H = REFERENCE_LIFE_H
# The life limit: total life (h) at which a capacitor ages out whatever its conditions, as 10th, 50th and 90th
# percentiles: median 15 years (Chemi-Con's cap on its life estimates), log spread 0.15.
LIFE_LIMIT_MEDIAN_H = 15 * 8760.0
# 10th, 50th and 90th percentiles of the age limit: 14, 15 and 16 years.
LIFE_LIMIT_H = (14 * 8760.0, LIFE_LIMIT_MEDIAN_H, 16 * 8760.0)
# The lognormal spread (log space) that puts 80% of capacitors between 14 and 16 years.
LIFE_LIMIT_SPREAD = float(np.log(16 / 14) / (2 * 1.2816))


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


def voltage_factor(voltage_ratio):
    """Wear-out speed at applied over rated voltage ``voltage_ratio``: (V / V_rated) ** VOLTAGE_EXPONENT."""
    return np.asarray(voltage_ratio, dtype=float) ** VOLTAGE_EXPONENT


def life_factor(rated_life_h=np.nan, rated_temp_c=DEFAULT_RATED_TEMP_C, ea_ev=DEFAULT_EA_WEAR_EV):
    """Wear-out speed of a capacitor rated for ``rated_life_h`` at ``rated_temp_c`` relative to one rated for
    4,000 h at 105 °C (1 when the rated life is unknown). A datasheet states the life at the rated temperature, so a
    125 °C part's hours count as that many times the Arrhenius factor from 125 °C down to 105 °C."""
    life = np.asarray(rated_life_h, dtype=float)
    known = np.isfinite(life) & (life > 0)
    rated = np.nan_to_num(np.asarray(rated_temp_c, dtype=float), nan=DEFAULT_RATED_TEMP_C)
    at_105 = np.where(known, life, DEFAULT_RATED_LIFE_H) * acceleration(rated, ea_ev, WEAR_REFERENCE_C)
    return np.where(known, REFERENCE_LIFE_H / at_105, 1.0)


def wear_rate(core_c, voltage_ratio, ea_ev=DEFAULT_EA_WEAR_EV, ambient_c=np.nan, rated_temp_c=DEFAULT_RATED_TEMP_C,
              rated_life_h=np.nan):
    """Wear-out aging rate, in hours of a 4,000 h capacitor at a 105 °C core and rated voltage per hour: the
    wear-out acceleration times the voltage factor, scaled by the rated life."""
    return (wear_acceleration(core_c, ea_ev, ambient_c, rated_temp_c) * voltage_factor(voltage_ratio)
            * life_factor(rated_life_h, rated_temp_c, ea_ev))


def gas_rate(core_c, voltage_ratio, ea_ev=DEFAULT_EA_WEAR_EV, ambient_c=np.nan, rated_temp_c=DEFAULT_RATED_TEMP_C,
             rated_life_h=np.nan):
    """Gas-generation rate relative to a 4,000 h capacitor at a 105 °C core and rated voltage: the same Arrhenius
    factor (and speed-up above the rating) and rated-life scaling as wear-out, times the voltage ratio."""
    return (wear_acceleration(core_c, ea_ev, ambient_c, rated_temp_c) * np.asarray(voltage_ratio, dtype=float)
            * life_factor(rated_life_h, rated_temp_c, ea_ev))


def leakage_factor(core_c, ea_ev=DEFAULT_EA_LEAKAGE_EV):
    """Leakage current at the operating core temperature relative to its 25 °C value."""
    return acceleration(core_c, ea_ev, LEAKAGE_REFERENCE_C)


def per_10c(temperature_c, ea_ev=DEFAULT_EA_WEAR_EV) -> float:
    """How many times faster wear-out runs 10 °C above ``temperature_c`` by the Arrhenius law (for explanations)."""
    return float(wear_acceleration(temperature_c + 10, ea_ev) / wear_acceleration(temperature_c, ea_ev))
