"""Semiclassical and one-bound-state constants."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import gamma as gamma_function


def semiclassical_constant(gamma: float, d: int) -> float:
    """Semiclassical constant ``L^sc``, given by constant potentials."""
    numerator = gamma_function(gamma + 1)
    return numerator / (2**d * np.pi ** (d / 2) * gamma_function(gamma + d / 2 + 1))


def _shoot(initial_value, exponent, d, r_max=80.0):
    """Integrate the radial NLS equation until ``Q`` vanishes or starts to increase.

    Returns whether ``Q`` vanished, and the integral of ``r^(d-1) Q^exponent``.
    """

    def equation(r, y):
        q, dq, _ = y
        nonlinearity = abs(q) ** (exponent - 2) * q
        integrand = abs(q) ** exponent * r ** (d - 1)
        return [dq, -(d - 1) / r * dq - nonlinearity + q, integrand]

    def vanishes(r, y):
        return y[0]

    def increases(r, y):
        return y[1]

    vanishes.terminal = increases.terminal = True
    increases.direction = 1

    # Taylor expansion at the origin, where the equation is singular.
    r_0 = 1e-6
    curvature = (initial_value - initial_value ** (exponent - 1)) / d
    start = [
        initial_value + curvature * r_0**2 / 2,
        curvature * r_0,
        initial_value**exponent * r_0**d / d,
    ]
    solution = solve_ivp(
        equation,
        [r_0, r_max],
        start,
        events=[vanishes, increases],
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    return solution.t_events[0].size > 0, solution.y[2, -1]


def one_bound_state_constant(gamma: float, d: int) -> float:
    """Best constant ``L^(1)`` when only the first eigenvalue is retained.

    The optimal potential is ``V = -Q^(2p - 2)``, where ``p = (gamma + d/2)'`` is the
    dual exponent, and ``Q`` is the positive radial solution of the NLS equation
    ``-Laplacian Q - Q^(2p - 1) + Q = 0``. The first eigenvalue is ``-1``, so the
    constant is the inverse of the integral of ``Q^(2p)``. We find ``Q(0)`` with a
    shooting method.
    """
    q = gamma + d / 2
    if q <= 1:
        raise ValueError("We need gamma + d/2 > 1.")
    exponent = 2 * q / (q - 1)
    # If Q(0) is too large, then Q vanishes. If it is too small, Q oscillates around 1.
    low, high = 1.0 + 1e-9, 2.0
    while not _shoot(high, exponent, d)[0]:
        low, high = high, 2 * high
        if high > 1e3:
            raise RuntimeError(f"No solution found for gamma = {gamma} and d = {d}.")
    while (middle := (low + high) / 2) not in (low, high):
        if _shoot(middle, exponent, d)[0]:
            high = middle
        else:
            low = middle
    sphere_area = 2 * np.pi ** (d / 2) / gamma_function(d / 2)
    return 1 / (sphere_area * _shoot(low, exponent, d)[1])
