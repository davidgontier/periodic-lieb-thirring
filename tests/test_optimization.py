import numpy as np
import pytest

from periodic_lt import (
    CRYSTALS,
    BlochGrid,
    critical_exponent,
    initial_guess,
    one_bound_state_constant,
    optimize_potential,
    optimize_with_diagonalization,
    semiclassical_constant,
)
from periodic_lt.lame import rescaled_lame_potential
from periodic_lt.optimization import _Objective


def optimize(name, gamma, n_points, n_momenta, norm=None):
    crystal = CRYSTALS[name]
    grid = BlochGrid(crystal.vectors, n_points, n_momenta)
    guess = initial_guess(grid, crystal)
    return grid, optimize_potential(grid, gamma, guess, norm=norm)


@pytest.mark.parametrize("norm", [None, 50.0])
def test_gradient_with_two_bands(norm):
    crystal = CRYSTALS["honeycomb"]
    grid = BlochGrid(crystal.vectors, 10, 2)
    objective = _Objective(grid, 1.2, initial_guess(grid, crystal), norm)
    rng = np.random.default_rng(0)
    z = objective.pack(initial_guess(grid, crystal))
    z = z + 0.01 * rng.normal(size=z.size)
    z[: grid.size] = np.abs(z[: grid.size])
    direction = rng.normal(size=z.size)
    direction /= np.linalg.norm(direction)
    step = 1e-5
    slope = objective(z + step * direction)[0] - objective(z - step * direction)[0]
    assert slope / (2 * step) == pytest.approx(objective(z)[1] @ direction, rel=1e-6)


def optimize_line(gamma, norm, n_points, n_momenta):
    grid = BlochGrid(CRYSTALS["line"].vectors, n_points, n_momenta)
    x = np.arange(n_points) / n_points
    potential = norm * (1 + np.cos(2 * np.pi * x) / 2)
    return optimize_with_diagonalization(grid, gamma, potential, 1, norm=norm)


@pytest.mark.parametrize("norm", [15.0, 20.0, 40.0])
def test_lame_potentials_are_optimal(norm):
    """Theorem 2.1: for d = 1 and gamma = 3/2 the ratio is one, for each period."""
    state = optimize_line(1.5, norm, 64, 32)
    assert state.ratio == pytest.approx(1, abs=1e-8)
    assert state.norm == pytest.approx(norm, rel=1e-12)
    expected = -rescaled_lame_potential(64, norm)
    np.testing.assert_allclose(state.potential, expected, atol=1e-3 * norm)


def test_constant_potential_when_there_is_no_gap():
    """For d = 1, gamma = 3/2 and I < pi^2, the optimal potential is constant."""
    state = optimize_line(1.5, 6.0, 32, 200)
    np.testing.assert_allclose(state.potential, 6.0, rtol=1e-2)
    assert state.ratio == pytest.approx(1, abs=1e-4)


def test_lieb_thirring_conjecture_in_dimension_one():
    """Figure 1.2: for gamma < 3/2, one bound state is better than periodic ones."""
    ratio = one_bound_state_constant(0.8, 1) / semiclassical_constant(0.8, 1)
    assert 1.2 < optimize_line(0.8, 10.0, 96, 32).ratio < ratio


def test_bands_are_the_eigenvalues_of_the_operator():
    grid, state = optimize("honeycomb", 1.2, 14, 2, norm=60.0)
    identity = np.eye(grid.size).reshape(grid.size, *grid.shape)
    for kinetic, bands in zip(grid.kinetic, state.bands, strict=True):
        potential = grid.to_fourier(-state.potential * grid.to_space(identity))
        matrix = (kinetic * identity + potential).reshape(grid.size, grid.size)
        eigenvalues = np.linalg.eigvalsh((matrix + matrix.conj().T) / 2)
        np.testing.assert_allclose(bands, eigenvalues[:2], rtol=1e-6)


def test_isolated_wells():
    """For a large period we recover the constant with one bound state."""
    _, state = optimize("square", 1.1, 64, 2, norm=70.0)
    expected = one_bound_state_constant(1.1, 2) / semiclassical_constant(1.1, 2)
    assert state.ratio == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize(
    ("name", "n_points", "n_momenta", "gamma", "norm"),
    [
        ("triangular", 24, 6, 1.165417, 28.7),
        ("square", 24, 6, 1.165395, 33.1),
        ("honeycomb", 40, 4, 1.165390, 77.2),
    ],
)
def test_critical_exponents_of_the_article(name, n_points, n_momenta, gamma, norm):
    """Table 1.1."""
    crystal = CRYSTALS[name]
    grid = BlochGrid(crystal.vectors, n_points, n_momenta)
    exponent, state = critical_exponent(crystal, grid, near=1.165378)
    assert exponent == pytest.approx(gamma, abs=2e-6)
    assert state.norm == pytest.approx(norm, rel=1e-2)


def test_periodic_potentials_beat_both_constants():
    """The main numerical result of the article."""
    gamma = 1.1653
    _, state = optimize("triangular", gamma, 24, 6)
    one_bound_state = one_bound_state_constant(gamma, 2)
    assert state.ratio > one_bound_state / semiclassical_constant(gamma, 2) > 1


def test_invalid_exponent():
    with pytest.raises(ValueError, match="gamma"):
        optimize("line", 0.4, 16, 2)


def test_failure_is_not_silent():
    crystal = CRYSTALS["square"]
    grid = BlochGrid(crystal.vectors, 16, 2)
    with pytest.raises(RuntimeError, match="No convergence"):
        optimize_potential(grid, 1.2, initial_guess(grid, crystal), max_iter=3)
