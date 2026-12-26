"""The Lame potentials of Theorem 2.1, for d = 1 and gamma = 3/2."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import ellipj, ellipk


def lame_potential(x: np.ndarray, k: float) -> np.ndarray:
    """The potential ``V_k(x) = 2 k^2 sn(x|k)^2 - 1 - k^2``, of period ``2 K(k)``."""
    # SciPy uses the parameter m = k^2.
    sn, _, _, _ = ellipj(x, k**2)
    return 2 * k**2 * sn**2 - 1 - k**2


def lame_period(k: float) -> float:
    """Minimal period ``2 K(k)`` of the Lame potential."""
    return float(2 * ellipk(k**2))


def rescaled_lame_potential(n_points: int, norm: float) -> np.ndarray:
    """The Lame potential of period one with a given norm ``I`` in ``L^2``.

    There is one such potential for each ``norm > pi^2``. The values are given on a
    regular grid of [0, 1), and the minimum is at the origin.
    """
    if norm <= np.pi**2:
        raise ValueError("The norm must be larger than pi^2.")
    x = np.arange(n_points) / n_points

    def rescaled(k):
        period = lame_period(k)
        return period**2 * lame_potential(period * x, k)

    def gap(log_complement):
        # The modulus k is exponentially close to 1 when the norm is large.
        k = np.sqrt(-np.expm1(log_complement))
        return np.sqrt(np.mean(rescaled(k) ** 2)) - norm

    solution = brentq(gap, np.log(1e-14), -1e-9, xtol=1e-13)
    return rescaled(np.sqrt(-np.expm1(solution)))
