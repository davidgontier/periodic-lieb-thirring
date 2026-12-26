"""Compute the critical exponents of Table 1.1, and those of other crystals.

Usage: python scripts/compute_critical_exponents.py [--dimension 2]
This takes a few minutes for d = 2, and about half an hour for d = 3. The results are
saved in ``data/critical_exponents_2d.csv`` or ``data/critical_exponents_3d.csv``.
"""

import argparse
import csv
from pathlib import Path

from periodic_lt import CRYSTALS, BlochGrid, critical_exponent, crossing_exponent

DATA = Path(__file__).parents[1] / "data"

# Sizes of the grids of the unit cell and of the Brillouin zone.
SETTINGS = {
    2: {
        "triangular": (32, 8),
        "snub-square": (54, 4),
        "kagome": (48, 4),
        "square": (32, 8),
        "honeycomb": (48, 6),
    },
    3: {
        "face-centered-cubic": (18, 4),
        "body-centered-cubic": (18, 4),
        "simple-cubic": (20, 4),
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dimension", type=int, choices=(2, 3), default=2)
    dim = parser.parse_args().dimension

    crossing = crossing_exponent(dim)
    print(f"One bound state against constant potentials: {crossing:.8f}")
    rows = []
    for name, (n_points, n_momenta) in SETTINGS[dim].items():
        crystal = CRYSTALS[name]
        grid = BlochGrid(crystal.vectors, n_points, n_momenta)
        exponent, state = critical_exponent(crystal, grid, near=crossing)
        _, n_neighbors = crystal.neighbors()
        rows.append(
            [name, crystal.n_wells, n_neighbors, f"{exponent:.8f}", f"{state.norm:.2f}"]
        )
        print(f"{name}: gamma = {exponent:.8f}, I = {state.norm:.2f}", flush=True)

    DATA.mkdir(exist_ok=True)
    path = DATA / f"critical_exponents_{dim}d.csv"
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["crystal", "wells", "neighbors", "critical_gamma", "I"])
        writer.writerow(["one bound state", 1, 0, f"{crossing:.8f}", ""])
        writer.writerows(rows)
    print(f"Saved in {path}")


if __name__ == "__main__":
    main()
