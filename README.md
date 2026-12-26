# The periodic Lieb-Thirring inequality

[![tests](https://github.com/davidgontier/periodic-lieb-thirring/actions/workflows/tests.yml/badge.svg)](https://github.com/davidgontier/periodic-lieb-thirring/actions/workflows/tests.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2010.02981-b31b1b.svg)](https://arxiv.org/abs/2010.02981)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

This code looks for the best periodic potentials in the Lieb-Thirring inequality. The
initial code was written by David Gontier in 2020, with a shooting method by Mathieu
Lewin. It was entirely rewritten by Claude Opus 5.6 in 2026 (see below for the main
differences).

It reproduces the figures of the article

> R. L. Frank, D. Gontier and M. Lewin, *The periodic Lieb-Thirring inequality*, in
> *Partial Differential Equations, Spectral Theory, and Mathematical Physics*, EMS
> Series of Congress Reports **18**, 135-154 (2021).
> [Book chapter](https://doi.org/10.4171/ECR/18-1/8) ·
> [arXiv](https://arxiv.org/abs/2010.02981)

The numbers of the theorems and figures are those of the book chapter.

![Optimal potentials](figures/fig4_potentials.png)

*The best potentials for three lattices, in dimension $d = 2$ with $\gamma = 1.1654$.
The unit cells have area one.*

## The problem

The Lieb-Thirring inequality controls the negative eigenvalues of a Schrödinger
operator. It has the same best constant $L_{\gamma,d}$ for periodic potentials
(Theorem 1.1 of the article):

$$\frac{1}{(2\pi)^d} \sum_{n \ge 1} \int_B |\varepsilon_n(\xi)|_-^\gamma \, \mathrm{d}\xi
\le L_{\gamma,d} \, \frac{1}{|C|} \int_C V(x)_-^{\gamma + d/2} \, \mathrm{d}x.$$

Here $C$ is the unit cell, $B$ is the Brillouin zone, and $\varepsilon_n(\xi)$ are the
Bloch eigenvalues of $-\Delta + V$. Two candidates are well known:

- constant potentials, which give the semiclassical constant $L^{sc}_{\gamma,d}$;
- potentials with one bound state, which give the constant $L^{(1)}_{\gamma,d}$.

In dimension two, these constants are equal for $\gamma \approx 1.165378$. Close to
this value, **periodic potentials are better than both of them**, and the best lattice
found is the triangular one.

![Dimension two](figures/fig3_dimension_two.png)

*Ratio to the semiclassical constant, as a function of the norm $I$ of the potential.
Changing $I$ is the same as changing the period.*

## Installation

You need Python 3.10 or later.

```bash
git clone https://github.com/davidgontier/periodic-lieb-thirring.git
cd periodic-lieb-thirring
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Usage

```python
from periodic_lt import CRYSTALS, BlochGrid, initial_guess, optimize_potential

crystal = CRYSTALS["triangular"]
grid = BlochGrid(crystal.vectors, n_points=32, n_momenta=8)
state = optimize_potential(grid, gamma=1.1654, guess=initial_guess(grid, crystal))
state.ratio  # 1.0000065737
state.norm  # 28.70
state.potential  # array of shape (32, 32), equal to -V
```

To plot all the figures, from the results stored in `data/`:

```bash
python scripts/plot_figures.py
```

To compute everything again:

```bash
python scripts/compute_curves.py                            # about ten minutes
python scripts/compute_critical_exponents.py                # d = 2, a few minutes
python scripts/compute_critical_exponents.py --dimension 3  # about ten minutes
```

| File | Content |
|---|---|
| `src/periodic_lt/crystals.py` | lattices and positions of the wells |
| `src/periodic_lt/bloch.py` | grids of the unit cell and of the Brillouin zone |
| `src/periodic_lt/optimization.py` | optimization of the potential |
| `src/periodic_lt/critical.py` | critical exponents |
| `src/periodic_lt/constants.py` | constants $L^{sc}$ and $L^{(1)}$ |
| `src/periodic_lt/lame.py` | exact solutions for $d = 1$ and $\gamma = 3/2$ |
| `scripts/` | computations and figures |
| `tests/` | tests, including the exact results of the article |

## Critical exponents

For each crystal, we compute the exponent $\gamma_c$ below which its best potential is
better than all the constant ones. The first three lines are in Table 1.1 of the
article. The other ones are new.

| Dimension | Crystal | Neighbors | $\gamma_c$ |
|---|---|---|---|
| 2 | triangular | 6 | 1.1654172 |
| 2 | square | 4 | 1.1653951 |
| 2 | honeycomb | 3 | 1.1653897 |
| 2 | snub square | 5 | 1.1654051 |
| 2 | kagome | 4 | 1.1653975 |
| 2 | *one bound state* | | 1.1653781 |
| 3 | face-centered cubic | 12 | 0.862799 |
| 3 | body-centered cubic | 8 | 0.862781 |
| 3 | simple cubic | 6 | 0.862733 |
| 3 | *one bound state* | | 0.862689 |

In these computations, more neighbors always give a larger $\gamma_c$. In dimension
three, it is known that the constant potentials are not optimal for $\gamma < 1$
([Helffer and Robert, 1990](https://www.numdam.org/item/AIHPA_1990__53_2_139_0/)). So
these values only compare the crystals with the constant potentials: they do not say
which potentials are optimal.

![Critical exponents](figures/critical_exponents.png)

## Numerical method

1. **Discretization.** We use Fourier series in the unit cell, and a regular grid of the
   Brillouin zone. The convergence is exponential when there is a gap above the first
   $K$ bands.
2. **Optimization.** By the variational principle, we can maximize over the potential
   and over $K$ orthonormal functions for each momentum, at the same time. No large
   matrix is diagonalized. We use the L-BFGS method, with a preconditioner.
3. **Period.** If $I$ is not fixed, it is optimized together with the potential.

The ratios are lower bounds on $L_{\gamma,d} / L^{sc}_{\gamma,d}$, up to the
discretization error. They come from local maxima: nothing proves that they are the
global ones.

For $d = 1$ and $\gamma = 3/2$, the Lamé potentials are exact optimizers (Theorem 2.1
of the article). The code recovers them, and this is one of the tests.

![Dimension one](figures/fig2_dimension_one.png)

## Differences with the 2020 computation

The intial code was written in 2020 by the authors (which generated the images of the published article). The present code was rewritten in 2026 by Claude Opus 5.6.

**Speed.** The initial code solved an eigenvalue problem for each momentum and each
iteration, without preconditioner. The computation of one point took about one hour. It
now takes a few seconds, and the results agree: both codes give the critical exponents
of Table 1.1.

**Figure 1.4.** In the article, the square and hexagonal potentials are plotted for the
values $I = 28.5$ and $I = 57$, and not for the best ones ($I \approx 33.1$ and
$I \approx 77.3$). The figure at the top of this page uses the best values.

## Citation

If you use this code, please cite the article:

```bibtex
@incollection{FrankGontierLewin2021,
  author    = {Frank, Rupert L. and Gontier, David and Lewin, Mathieu},
  title     = {The periodic {L}ieb--{T}hirring inequality},
  booktitle = {Partial Differential Equations, Spectral Theory, and Mathematical Physics},
  series    = {EMS Series of Congress Reports},
  volume    = {18},
  pages     = {135--154},
  publisher = {EMS Press},
  year      = {2021},
  doi       = {10.4171/ECR/18-1/8}
}
```

## License and funding

The code is distributed under the [MIT license](LICENSE). The article received funding
from the U.S. National Science Foundation (grants DMS-1363432 and DMS-1954995 of
Rupert L. Frank), and from the European Research Council (ERC) under the European
Union's Horizon 2020 research and innovation programme (grant MDFT 725528 of Mathieu
Lewin).
