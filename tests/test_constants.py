import numpy as np
import pytest

from periodic_lt import (
    crossing_exponent,
    one_bound_state_constant,
    semiclassical_constant,
)


def test_semiclassical_constant():
    assert semiclassical_constant(1.5, 1) == pytest.approx(3 / 16)
    assert semiclassical_constant(1, 2) == pytest.approx(1 / (8 * np.pi))


@pytest.mark.parametrize("gamma", [0.75, 1.0, 1.5, 2.0])
def test_one_bound_state_in_dimension_one(gamma):
    """Explicit constant of Keller, and of Lieb and Thirring, for d = 1."""
    from scipy.special import gamma as gamma_function

    base = (gamma - 1 / 2) / (gamma + 1 / 2)
    expected = base ** (gamma - 1 / 2) * gamma_function(gamma + 1)
    expected /= np.sqrt(np.pi) * (gamma + 1 / 2) * gamma_function(gamma + 1 / 2)
    assert one_bound_state_constant(gamma, 1) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize(("d", "expected"), [(1, 1.5), (2, 1.165378), (3, 0.862689)])
def test_crossing_exponents_of_the_article(d, expected):
    assert crossing_exponent(d) == pytest.approx(expected, abs=1e-6)


def test_invalid_arguments():
    with pytest.raises(ValueError, match="gamma"):
        one_bound_state_constant(0.5, 1)
    with pytest.raises(ValueError, match="cross"):
        crossing_exponent(8)
