"""Compute the curves of Figures 1.2 and 1.3, and the potentials of Figure 1.4.

Usage: python scripts/compute_curves.py
This takes about ten minutes. The results are saved in ``data/curves.npz``.
"""

from pathlib import Path

import numpy as np

from periodic_lt import (
    CRYSTALS,
    BlochGrid,
    initial_guess,
    optimize_potential,
    optimize_with_diagonalization,
)

OUTPUT = Path(__file__).parents[1] / "data" / "curves.npz"

GAMMAS_1D = np.linspace(0.6, 2, 29)
NORMS_1D = np.arange(2, 21, 2)

GAMMAS_2D = (1.1653, 1.1654)
# Range of the parameter I, and sizes of the grids of the cell and of the momenta.
SETTINGS_2D = {
    "triangular": (np.linspace(24, 55, 63), 32, 6),
    "square": (np.linspace(28, 55, 55), 32, 6),
    "honeycomb": (np.linspace(65, 110, 46), 40, 4),
}


def solve_1d(grid, gamma, norm):
    """Best ratio for d = 1, starting from a cosine."""
    x = np.arange(grid.n_points) / grid.n_points
    potential = norm * (1 + np.cos(2 * np.pi * x) / 2)
    return optimize_with_diagonalization(grid, gamma, potential, 1, norm=norm).ratio


def curve(crystal, grid, gamma, norms):
    """Ratios for each value of the parameter I, by decreasing values of I."""
    guess = initial_guess(grid, crystal)
    ratios = np.empty(len(norms))
    for i in reversed(range(len(norms))):
        guess = optimize_potential(grid, gamma, guess, norm=norms[i], tol=1e-10)
        ratios[i] = guess.ratio
    return ratios


def main():
    results = {"gammas_1d": GAMMAS_1D, "norms_1d": NORMS_1D, "gammas_2d": GAMMAS_2D}

    # Many momenta are needed when there is no gap, that is, when I < pi^2.
    line = CRYSTALS["line"]
    grid = BlochGrid(line.vectors, n_points=96, n_momenta=100)
    results["ratios_1d"] = np.array(
        [[solve_1d(grid, gamma, norm) for norm in NORMS_1D] for gamma in GAMMAS_1D]
    )
    print("Dimension one: done", flush=True)

    for name, (norms, n_points, n_momenta) in SETTINGS_2D.items():
        crystal = CRYSTALS[name]
        grid = BlochGrid(crystal.vectors, n_points, n_momenta)
        results[f"norms_{name}"] = norms
        results[f"ratios_{name}"] = np.array(
            [curve(crystal, grid, gamma, norms) for gamma in GAMMAS_2D]
        )
        best = optimize_potential(grid, GAMMAS_2D[1], initial_guess(grid, crystal))
        results[f"potential_{name}"] = best.potential
        print(f"{name}: best I = {best.norm:.3f}, ratio = {best.ratio:.9f}", flush=True)

    OUTPUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUTPUT, **results)
    print(f"Saved in {OUTPUT}")


if __name__ == "__main__":
    main()
