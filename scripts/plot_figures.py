"""Reproduce the figures of the article in the folder ``figures/``.

Usage: python scripts/plot_figures.py
The data are read in ``data/``. See ``compute_curves.py`` and
``compute_critical_exponents.py``.
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize

from periodic_lt import CRYSTALS, one_bound_state_constant, semiclassical_constant
from periodic_lt.lame import lame_period, lame_potential

ROOT = Path(__file__).parents[1]

INK, MUTED = "#191919", "#666666"
BLUE, RED, GREEN = "#257de0", "#dc3c3d", "#1a8a4a"
COLORS = {"triangular": BLUE, "square": RED, "honeycomb": GREEN}

STYLE = {
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.titlesize": 10,
    "font.size": 10,
    "legend.frameon": False,
    "lines.linewidth": 2,
    "savefig.bbox": "tight",
    "savefig.dpi": 200,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
}


def save(figure, name):
    path = ROOT / "figures" / f"{name}.png"
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    print(f"Saved {path.relative_to(ROOT)}")


def one_bound_state_ratio(gamma, d):
    return one_bound_state_constant(gamma, d) / semiclassical_constant(gamma, d)


def figure_1():
    """The Lame potentials of Theorem 2.1."""
    figure, axes = plt.subplots(
        1, 3, figsize=(9, 2.8), sharey=True, layout="constrained"
    )
    x = np.linspace(-10, 10, 2001)
    for ax, k in zip(axes, (0.2, 0.7, 0.995), strict=True):
        ax.plot(x, lame_potential(x, k), color=BLUE)
        ax.set(xlabel="$x$", title=rf"$k = {k}$, $\ell = {lame_period(k):.2f}$")
    axes[-1].plot(x, -2 / np.cosh(x) ** 2, ":", color=INK, label=r"$-2/\cosh^2(x)$")
    axes[-1].legend(loc="upper center")
    axes[0].set(ylabel="$V_k(x)$", ylim=(-2.1, 0.5))
    save(figure, "fig1_lame_potentials")


def figure_2(data):
    """Dimension one: one curve for each value of I."""
    gammas, norms = data["gammas_1d"], data["norms_1d"]
    colors = LinearSegmentedColormap.from_list("blues", ["#b6d5f8", "#0e3d7e"])
    scale = Normalize(norms.min(), norms.max())
    fine = np.linspace(gammas.min(), gammas.max(), 60)
    limit = [one_bound_state_ratio(gamma, 1) for gamma in fine]

    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for ax in axes:
        for norm, ratios in zip(norms, data["ratios_1d"].T, strict=True):
            ax.plot(gammas, ratios, color=colors(scale(norm)), linewidth=1.6)
        ax.plot(fine, limit, "--", color=INK, label="one bound state", linewidth=1.4)
        ax.axhline(1, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_xlabel(r"$\gamma$")
    axes[0].set_ylabel(r"$L_{\gamma,1,\mathbb{Z}}(1, I) \, / \, L^{sc}_{\gamma,1}$")
    axes[0].legend()
    axes[1].set(xlim=(1.35, 1.65), ylim=(0.97, 1.035), title=r"Zoom at $\gamma = 3/2$")
    figure.colorbar(
        plt.cm.ScalarMappable(scale, colors), ax=axes[1], label="norm $I$", ticks=norms
    )
    save(figure, "fig2_dimension_one")


def figure_3(data):
    """Dimension two: the ratio as a function of I, for three lattices."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for i, (ax, gamma) in enumerate(zip(axes, data["gammas_2d"], strict=True)):
        limit = 1e6 * (one_bound_state_ratio(gamma, 2) - 1)
        ax.axhline(limit, color=INK, linestyle="--", linewidth=1.4)
        ax.axhline(0, color=MUTED, linestyle=":", linewidth=1.4)
        for name, color in COLORS.items():
            ratios = 1e6 * (data[f"ratios_{name}"][i] - 1)
            ax.plot(data[f"norms_{name}"], ratios, color=color, label=name)
        ax.annotate(
            "one bound state",
            (111, limit),
            (0, -4),
            ha="right",
            va="top",
            textcoords="offset points",
            color=INK,
            fontsize=9,
        )
        low, high = min(0, limit), max(0, limit)
        ax.set(
            xlabel="$I$",
            title=rf"$\gamma = {gamma}$",
            xlim=(22, 111),
            ylim=(low - 6, high + 18),
        )
    axes[1].annotate(
        "constant potential",
        (62, 0),
        (0, 4),
        ha="center",
        textcoords="offset points",
        color=INK,
        fontsize=9,
    )
    axes[0].set_ylabel(
        r"$(L_{\gamma,2,\mathcal{L}}(K, I)/L^{sc}_{\gamma,2} - 1)"
        r" \times 10^6$"
    )
    axes[0].legend(loc="center right", bbox_to_anchor=(1, 0.42))
    save(figure, "fig3_dimension_two")


def figure_4(data):
    """The best potentials, for gamma = 1.1654."""
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.7), layout="constrained")
    half_width = 1.6
    n = 300
    x = np.linspace(-half_width, half_width, n)
    points = np.stack(np.meshgrid(x, x), axis=-1)
    for ax, name in zip(axes, COLORS, strict=True):
        potential = data[f"potential_{name}"]
        size = len(potential)
        # Trigonometric interpolation of the periodic potential.
        coefficients = np.fft.fft2(potential) / potential.size
        integers = np.fft.fftfreq(size, 1 / size)
        reduced = points @ np.linalg.inv(CRYSTALS[name].vectors)
        phases = [
            np.exp(2j * np.pi * reduced[..., axis, None] * integers) for axis in (0, 1)
        ]
        values = np.einsum("xyi,ij,xyj->xy", phases[0], coefficients, phases[1]).real
        image = ax.imshow(
            values,
            extent=2 * (-half_width, half_width),
            origin="lower",
            cmap="Blues",
            vmin=0,
        )
        ax.set(xticks=[], yticks=[], title=name)
        ax.spines[:].set_visible(False)
        figure.colorbar(image, ax=ax, location="bottom", shrink=0.8, label="$|V|$")
    save(figure, "fig4_potentials")


def read_critical_exponents(dimension):
    with (ROOT / "data" / f"critical_exponents_{dimension}d.csv").open() as file:
        return list(csv.DictReader(file))


def figure_critical_exponents():
    """Critical exponents of several crystals (not in the article)."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, dimension in zip(axes, (2, 3), strict=True):
        reference, *rows = read_critical_exponents(dimension)
        crossing = float(reference["critical_gamma"])
        for row in rows:
            x = int(row["neighbors"])
            y = 1e5 * (float(row["critical_gamma"]) - crossing)
            ax.plot(x, y, "o", color=BLUE, markersize=8)
            ax.annotate(
                row["crystal"],
                (x, y),
                (-8, 4),
                textcoords="offset points",
                ha="right",
                fontsize=9,
                color=INK,
            )
        ax.set(
            title=rf"$d = {dimension}$, $\gamma_{{1\cap sc}} = {crossing:.6f}$",
            xlabel="number of nearest neighbors",
            ylabel=r"$(\gamma_c - \gamma_{1\cap sc}) \times 10^5$",
            ylim=(0, 1.15 * ax.dataLim.y1),
        )
    axes[0].set(xlim=(1.5, 6.5), xticks=[3, 4, 5, 6])
    axes[1].set(xlim=(1.5, 13), xticks=[6, 8, 12])
    save(figure, "critical_exponents")


def main():
    plt.rcParams.update(STYLE)
    data = np.load(ROOT / "data" / "curves.npz")
    figure_1()
    figure_2(data)
    figure_3(data)
    figure_4(data)
    figure_critical_exponents()


if __name__ == "__main__":
    main()
