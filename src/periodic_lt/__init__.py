"""Numerical study of the Lieb-Thirring inequality for periodic potentials.

Companion code of R. L. Frank, D. Gontier and M. Lewin, "The periodic Lieb-Thirring
inequality", 2021, https://arxiv.org/abs/2010.02981. Equation numbers refer to it.
"""

from periodic_lt.bloch import BlochGrid
from periodic_lt.constants import one_bound_state_constant, semiclassical_constant
from periodic_lt.critical import critical_exponent, crossing_exponent
from periodic_lt.crystals import CRYSTALS, Crystal
from periodic_lt.optimization import (
    Guess,
    PeriodicState,
    guess_from_potential,
    initial_guess,
    optimize_potential,
    optimize_with_diagonalization,
)

__all__ = [
    "CRYSTALS",
    "BlochGrid",
    "Crystal",
    "Guess",
    "PeriodicState",
    "critical_exponent",
    "crossing_exponent",
    "guess_from_potential",
    "initial_guess",
    "one_bound_state_constant",
    "optimize_potential",
    "optimize_with_diagonalization",
    "semiclassical_constant",
]

__version__ = "1.0.0"
