import numpy as np
import pytest

from periodic_lt import CRYSTALS, BlochGrid


@pytest.mark.parametrize("name", CRYSTALS)
def test_unit_cells_have_volume_one(name):
    assert abs(np.linalg.det(CRYSTALS[name].vectors)) == pytest.approx(1)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("line", 2),
        ("triangular", 6),
        ("square", 4),
        ("honeycomb", 3),
        ("kagome", 4),
        ("snub-square", 5),
        ("simple-cubic", 6),
        ("body-centered-cubic", 8),
        ("face-centered-cubic", 12),
    ],
)
def test_number_of_neighbors(name, expected):
    assert CRYSTALS[name].neighbors()[1] == expected


def test_fourier_transforms_are_inverse():
    grid = BlochGrid(CRYSTALS["triangular"].vectors, 8, 2)
    values = np.random.default_rng(0).normal(size=(3, 8, 8))
    np.testing.assert_allclose(grid.to_space(grid.to_fourier(values)), values)


def test_momenta_of_the_square_lattice():
    grid = BlochGrid(np.eye(2), 4, 4)
    assert len(grid.momenta) == 8
    assert np.all((grid.momenta[:, 0] > 0) & (grid.momenta[:, 0] < np.pi))
    # The average of |xi|^2 over the free band structure of the Brillouin zone.
    np.testing.assert_allclose(
        grid.kinetic[:, 0, 0], np.sum(grid.momenta**2, axis=1), rtol=1e-12
    )


def test_odd_number_of_momenta():
    with pytest.raises(ValueError, match="even"):
        BlochGrid(np.eye(2), 8, 3)
