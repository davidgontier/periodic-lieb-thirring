"""Discretization of the unit cell and of the Brillouin zone."""

import itertools

import numpy as np
from scipy import fft


class BlochGrid:
    """Grid for the Bloch transform on a lattice whose unit cell has volume one.

    A Bloch function ``exp(i xi.x) u(x)`` is represented by the Fourier coefficients
    of its periodic part ``u``. Potentials are represented by their values on a
    regular grid of the unit cell.

    The potentials are real, so the momenta ``xi`` and ``-xi`` give the same
    eigenvalues. We use a regular grid of the Brillouin zone which avoids the origin,
    and keep only one momentum in each pair.

    Parameters
    ----------
    vectors : ndarray, shape (d, d)
        Basis of the lattice, one vector per row.
    n_points : int
        Number of grid points of the unit cell, in each direction.
    n_momenta : int
        Number of momenta of the Brillouin zone, in each direction. It must be even.

    Attributes
    ----------
    momenta : ndarray, shape (n_momenta^d / 2, d)
        The momenta ``xi``.
    kinetic : ndarray, shape (n_momenta^d / 2, *shape)
        The symbol ``|G + xi|^2`` of the operator ``|-i grad + xi|^2``.
    """

    def __init__(self, vectors: np.ndarray, n_points: int, n_momenta: int):
        if n_momenta % 2:
            raise ValueError("The number of momenta must be even.")
        self.vectors = np.asarray(vectors, dtype=float)
        self.dim = len(self.vectors)
        self.n_points, self.n_momenta = n_points, n_momenta
        self.shape = (n_points,) * self.dim
        self.size = n_points**self.dim
        self._axes = tuple(range(-self.dim, 0))

        dual = 2 * np.pi * np.linalg.inv(self.vectors).T
        fractions = (np.arange(n_momenta) + 0.5) / n_momenta
        half = fractions[: n_momenta // 2]
        reduced = itertools.product(half, *[fractions] * (self.dim - 1))
        self.momenta = np.array(list(reduced)) @ dual

        #: Integer coordinates of the vectors ``G`` of the dual lattice.
        self.integers = np.stack(
            np.meshgrid(
                *[fft.fftfreq(n_points, 1 / n_points)] * self.dim, indexing="ij"
            ),
            axis=-1,
        )
        shifted = self.integers @ dual + np.expand_dims(self.momenta, self._axes_of_g())
        self.kinetic = np.sum(shifted**2, axis=-1)

    def _axes_of_g(self):
        return tuple(range(1, self.dim + 1))

    def to_space(self, coefficients: np.ndarray) -> np.ndarray:
        """Values on the grid, from the Fourier coefficients."""
        return fft.ifftn(coefficients, axes=self._axes, norm="forward")

    def to_fourier(self, values: np.ndarray) -> np.ndarray:
        """Fourier coefficients, from the values on the grid."""
        return fft.fftn(values, axes=self._axes, norm="forward")

    def squared_distance(self, center: np.ndarray) -> np.ndarray:
        """Squared distance to the closest periodic image of ``center``."""
        fractions = np.arange(self.n_points) / self.n_points
        points = np.stack(np.meshgrid(*[fractions] * self.dim, indexing="ij"), axis=-1)
        differences = (points - center + 0.5) % 1 - 0.5
        return np.min(
            [
                np.sum(((differences + shift) @ self.vectors) ** 2, axis=-1)
                for shift in itertools.product((-1, 0, 1), repeat=self.dim)
            ],
            axis=0,
        )
