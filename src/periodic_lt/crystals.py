"""Lattices, and positions of the wells of the potential in the unit cell."""

import itertools
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Crystal:
    """A periodic arrangement of wells.

    Attributes
    ----------
    name : str
        Name of the crystal.
    vectors : ndarray, shape (d, d)
        Basis of the lattice, one vector per row, for a unit cell of volume one.
    centers : ndarray, shape (K, d)
        Positions of the K wells, in the basis of the lattice.
    """

    name: str
    vectors: np.ndarray
    centers: np.ndarray

    @classmethod
    def from_vectors(cls, name, vectors, centers) -> "Crystal":
        """Create a crystal, after rescaling the unit cell to volume one."""
        vectors = np.asarray(vectors, dtype=float)
        dim = len(vectors)
        vectors = vectors / abs(np.linalg.det(vectors)) ** (1 / dim)
        return cls(name, vectors, np.asarray(centers, dtype=float))

    @property
    def dim(self) -> int:
        """Space dimension."""
        return len(self.vectors)

    @property
    def n_wells(self) -> int:
        """Number of wells per unit cell."""
        return len(self.centers)

    def neighbors(self) -> tuple[float, int]:
        """Distance between nearest neighbors, and number of nearest neighbors."""
        shifts = np.array(list(itertools.product((-2, -1, 0, 1, 2), repeat=self.dim)))
        others = (self.centers[None] + shifts[:, None]).reshape(-1, self.dim)
        distances = np.linalg.norm((others - self.centers[0]) @ self.vectors, axis=1)
        nearest = np.min(distances[distances > 1e-9])
        return float(nearest), int(np.count_nonzero(np.isclose(distances, nearest)))


_TRIANGULAR = [[1, 0], [1 / 2, np.sqrt(3) / 2]]
_Q = (np.sqrt(3) - 1) / 4

#: The crystals of the article (line, triangular, square, honeycomb), and others.
CRYSTALS = {
    crystal.name: crystal
    for crystal in (
        Crystal.from_vectors("line", [[1]], [[0]]),
        # Dimension two.
        Crystal.from_vectors("triangular", _TRIANGULAR, [[0, 0]]),
        Crystal.from_vectors("square", np.eye(2), [[0, 0]]),
        Crystal.from_vectors(
            "honeycomb", _TRIANGULAR, [[1 / 3, 1 / 3], [2 / 3, 2 / 3]]
        ),
        Crystal.from_vectors(
            "kagome", _TRIANGULAR, [[1 / 2, 0], [0, 1 / 2], [1 / 2, 1 / 2]]
        ),
        # Two squares and three triangles meet at each point.
        Crystal.from_vectors(
            "snub-square",
            np.eye(2),
            [[_Q, _Q], [-_Q, -_Q], [1 / 2 + _Q, 1 / 2 - _Q], [1 / 2 - _Q, 1 / 2 + _Q]],
        ),
        # Dimension three.
        Crystal.from_vectors("simple-cubic", np.eye(3), [[0, 0, 0]]),
        Crystal.from_vectors(
            "body-centered-cubic", [[-1, 1, 1], [1, -1, 1], [1, 1, -1]], [[0, 0, 0]]
        ),
        Crystal.from_vectors(
            "face-centered-cubic", [[0, 1, 1], [1, 0, 1], [1, 1, 0]], [[0, 0, 0]]
        ),
    )
}
