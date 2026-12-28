"""Two textbook formulas that are right on paper and wrong in floats."""

import numpy as np

LIGHT = 299_792_458.0  # metres per second


def kinetic_energy(mass, speed):
    """Relativistic kinetic energy in joules."""
    gamma = 1 / np.sqrt(1 - (speed / LIGHT) ** 2)
    return (gamma - 1) * mass * LIGHT**2


def variance(values):
    return np.mean(values**2) - np.mean(values) ** 2


def kinetic_energy_fixed(mass, speed):
    """The same formula, rewritten so that nothing close to 1 is subtracted."""
    ratio = (speed / LIGHT) ** 2
    root = np.sqrt(1 - ratio)
    return mass * speed**2 / (root * (1 + root))
