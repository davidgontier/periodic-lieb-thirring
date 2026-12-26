"""Exponents at which the semiclassical constant is reached."""

import numpy as np
from scipy.optimize import brentq, root_scalar

from periodic_lt.bloch import BlochGrid
from periodic_lt.constants import one_bound_state_constant, semiclassical_constant
from periodic_lt.crystals import Crystal
from periodic_lt.optimization import PeriodicState, initial_guess, optimize_potential


def crossing_exponent(d: int) -> float:
    """The exponent where the one-bound-state and semiclassical constants are equal.

    It exists for d <= 7. It is equal to 3/2 for d = 1.
    """
    if not 1 <= d <= 7:
        raise ValueError("The two constants cross only for 1 <= d <= 7.")

    def gap(gamma):
        ratio = one_bound_state_constant(gamma, d) / semiclassical_constant(gamma, d)
        return ratio - 1

    lower = {1: 1.0, 2: 0.5}.get(d, 0.02)
    return brentq(gap, lower, 1.6, xtol=1e-11)


def critical_exponent(
    crystal: Crystal, grid: BlochGrid, near: float | None = None
) -> tuple[float, PeriodicState]:
    """The exponent where the best potential of a crystal has a ratio equal to one.

    Below this exponent, this potential is better than all the constant ones. We use
    the secant method, starting from ``near``, which is by default the exponent given
    by :func:`crossing_exponent`. Returns the exponent and the optimal potential.
    """
    if near is None:
        near = crossing_exponent(crystal.dim)
    states = [optimize_potential(grid, near, initial_guess(grid, crystal))]

    def log_ratio(gamma):
        if gamma != states[-1].gamma:
            states.append(optimize_potential(grid, gamma, states[-1]))
        return np.log(states[-1].ratio)

    solution = root_scalar(
        log_ratio, x0=near, x1=near + 2e-5, method="secant", xtol=1e-10, maxiter=20
    )
    if not solution.converged:
        raise RuntimeError(f"No critical exponent found for {crystal.name}.")
    return float(solution.root), states[-1]
