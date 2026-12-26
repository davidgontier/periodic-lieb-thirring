"""Optimization of the periodic potential.

For a potential ``V = -W``, with ``W >= 0``, we maximize the ratio

    1/(L^sc |B|) sum_{n <= K} int_B |eps_n(xi)|^gamma dxi / int_C W^(gamma + d/2),

where ``eps_n(xi)`` are the Bloch eigenvalues, and only their negative parts are
counted. This is the ratio ``L_{gamma,d,L}(K, I) / (I^(gamma + d/2) L^sc)`` of the
article, see (3.1). By the variational principle, the eigenvalues can be replaced by
those of the matrices ``<u_m, H_xi u_n>``, for any orthonormal functions ``u_1, ...,
u_K``. We maximize over the potential and these functions at the same time, so we
never compute the eigenvectors of a large matrix.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, minimize

from periodic_lt.bloch import BlochGrid
from periodic_lt.constants import semiclassical_constant
from periodic_lt.crystals import Crystal


@dataclass(frozen=True)
class Guess:
    """Starting point of the optimization.

    Attributes
    ----------
    potential : ndarray, shape (*grid.shape,)
        The function ``W = -V``.
    orbitals : ndarray, shape (n_xi, K, *grid.shape)
        Fourier coefficients of linearly independent functions, for each momentum.
    """

    potential: np.ndarray
    orbitals: np.ndarray


@dataclass(frozen=True)
class PeriodicState(Guess):
    """Result of the optimization. It can be used as a guess for another one.

    Attributes
    ----------
    gamma : float
        Lieb-Thirring exponent.
    ratio : float
        Ratio between the constant of this potential and the semiclassical one.
    norm : float
        The parameter ``I``, that is, the norm of ``V`` in ``L^(gamma + d/2)``.
    bands : ndarray, shape (n_xi, K)
        Bloch eigenvalues, in increasing order.
    residual : float
        Norm of the gradient of ``log(ratio)``.
    """

    gamma: float
    ratio: float
    norm: float
    bands: np.ndarray
    residual: float


def initial_guess(grid: BlochGrid, crystal: Crystal, decay: float = 6.0) -> Guess:
    """Gaussian wells, and Gaussian orbitals in each well.

    ``decay`` is the distance between nearest neighbors, times the square root of the
    binding energy. It fixes the size of the wells compared to the period. The other
    constants are rough fits of the potential with one bound state.
    """
    rate = decay / crystal.neighbors()[0]
    width = 0.7 / rate
    potential = np.zeros(grid.shape)
    orbitals = []
    for center in crystal.centers:
        potential += np.exp(-grid.squared_distance(center) / (2 * width**2))
        phase = np.exp(-2j * np.pi * grid.integers @ center)
        orbitals.append(np.exp(-grid.kinetic * (1.3 * width) ** 2 / 2) * phase)
    return Guess(2**grid.dim * rate**2 * potential, np.stack(orbitals, axis=1))


def guess_from_potential(grid: BlochGrid, potential: np.ndarray, n_bands: int) -> Guess:
    """The first eigenfunctions of ``|-i grad + xi|^2 - W``, for a given ``W``.

    We diagonalize full matrices, so this is only meant for small grids. It is useful
    when some of the first bands are positive, or when there is a small gap above
    them. The function :func:`initial_guess` is then a poor starting point.
    """
    identity = np.eye(grid.size).reshape(grid.size, *grid.shape)
    # Rows are the images of the basis functions, hence the transposition.
    product = grid.to_fourier(potential * grid.to_space(identity))
    product = product.reshape(grid.size, grid.size).T
    diagonals = grid.kinetic.reshape(len(grid.momenta), 1, grid.size)
    _, vectors = np.linalg.eigh(diagonals * np.eye(grid.size) - product)
    orbitals = np.swapaxes(vectors[:, :, :n_bands], 1, 2)
    return Guess(potential, orbitals.reshape(-1, n_bands, *grid.shape))


class _Objective:
    """Minus the logarithm of the ratio, as a function of free real variables.

    The variables are ``W^(1/beta)``, and the Fourier coefficients of the functions
    divided by ``(kinetic + shift)^(-1/2)`` (preconditioning). We take ``beta > 1``
    when ``gamma + d/2 < 2``, since the integral of ``W^(gamma + d/2)`` is then a
    singular function of ``W`` near zero. The orthonormality is enforced with the
    change of variables ``U = S^(-1/2) X``, where ``S`` is the Gram matrix of ``X``.
    """

    def __init__(self, grid, gamma, guess, norm):
        self.grid, self.gamma, self.norm = grid, gamma, norm
        self.power = gamma + grid.dim / 2
        self.beta = max(1.0, 2 / self.power)
        self.potential_scale = guess.potential.max()
        self.preconditioner = 1 / np.sqrt(
            grid.kinetic[:, None] + 2 * guess.potential.mean()
        )
        self.orbital_shape = guess.orbitals.shape
        self.flat_shape = (*self.orbital_shape[:2], grid.size)
        self.log_sc = np.log(semiclassical_constant(gamma, grid.dim))

    def pack(self, guess):
        y = (guess.orbitals / self.preconditioner).ravel()
        root = (guess.potential.ravel() / self.potential_scale) ** (1 / self.beta)
        return np.concatenate([root, y.real, y.imag])

    def _unpack(self, z):
        size = self.grid.size
        root = z[:size].reshape(self.grid.shape)
        real, imaginary = z[size:].reshape(2, *self.orbital_shape)
        return root, real + 1j * imaginary

    def evaluate(self, z):
        """Return the objective, its gradient, and the corresponding state."""
        grid, gamma, power = self.grid, self.gamma, self.power
        root, y = self._unpack(z)
        potential = self.potential_scale * root**self.beta
        norm = np.mean(potential**power) ** (1 / power)
        rescaling = 1.0 if self.norm is None else self.norm / norm
        w = rescaling * potential
        norm = rescaling * norm

        # Orthonormalization, for each momentum.
        x = (self.preconditioner * y).reshape(self.flat_shape)
        gram, vectors = np.linalg.eigh(x @ _adjoint(x))
        roots = np.sqrt(gram)
        inverse_root = (vectors / roots[:, None]) @ _adjoint(vectors)
        u = inverse_root @ x

        # Eigenvalues of -H in the space spanned by these functions.
        u_grid = u.reshape(self.orbital_shape)
        u_space = grid.to_space(u_grid)
        minus_h_u = grid.to_fourier(w * u_space) - grid.kinetic[:, None] * u_grid
        minus_h_u = minus_h_u.reshape(self.flat_shape)
        matrix = u @ _adjoint(minus_h_u)
        energies, rotation = np.linalg.eigh((matrix + _adjoint(matrix)) / 2)
        positive = np.maximum(energies, 0)
        n_momenta = len(grid.momenta)
        total = np.sum(positive**gamma) / n_momenta
        value = self.log_sc + power * np.log(norm) - np.log(total)

        # Gradient. The weights are the derivatives of log(total).
        weights = np.zeros_like(energies)
        occupied = energies > 0
        weights[occupied] = gamma * energies[occupied] ** (gamma - 1)
        weights /= n_momenta * total
        eigenfunctions = _adjoint(rotation) @ u_space.reshape(self.flat_shape)
        density = np.einsum("kn,knx->x", weights, np.abs(eigenfunctions) ** 2)
        d_norm = (w ** (power - 1)).ravel() / norm**power
        if self.norm is None:
            d_potential = power * d_norm - density
        else:
            d_potential = rescaling * (np.mean(density * w.ravel()) * d_norm - density)

        d_u = (rotation * weights[:, None]) @ (_adjoint(rotation) @ minus_h_u)
        loewner = 1 / (
            roots[:, :, None]
            * roots[:, None, :]
            * (roots[:, :, None] + roots[:, None, :])
        )
        b = _adjoint(vectors) @ (d_u @ _adjoint(x)) @ vectors
        c = vectors @ (loewner * (b + _adjoint(b)) / 2) @ _adjoint(vectors)
        d_x = 4 * (c @ x) - 2 * (inverse_root @ d_u)
        d_y = (self.preconditioner * d_x.reshape(self.orbital_shape)).ravel()

        d_root = self.potential_scale * self.beta * root.ravel() ** (self.beta - 1)
        gradient = np.concatenate(
            [d_potential * d_root / grid.size, d_y.real, d_y.imag]
        )
        orbitals = (_adjoint(rotation) @ u).reshape(self.orbital_shape)
        state = PeriodicState(
            potential=w,
            orbitals=orbitals[:, ::-1],
            gamma=gamma,
            ratio=float(np.exp(-value)),
            norm=float(norm),
            bands=-energies[:, ::-1],
            residual=float(np.linalg.norm(gradient)),
        )
        return value, gradient, state

    def __call__(self, z):
        value, gradient, _ = self.evaluate(z)
        return value, gradient


def _adjoint(matrices):
    return np.conj(np.swapaxes(matrices, -1, -2))


def optimize_potential(
    grid: BlochGrid,
    gamma: float,
    guess: Guess,
    *,
    norm: float | None = None,
    tol: float = 1e-13,
    max_iter: int = 5000,
) -> PeriodicState:
    """Find a local maximum of the Lieb-Thirring ratio, with the L-BFGS method.

    Parameters
    ----------
    grid : BlochGrid
        Discretization.
    gamma : float
        Exponent of the Lieb-Thirring inequality.
    guess : Guess
        Starting point, from :func:`initial_guess` or from a previous result. The
        number K of functions is the number of Bloch bands which are retained.
    norm : float, optional
        The parameter ``I``. By default it is free: optimizing over ``I`` is the same
        as optimizing over the period, by scaling.
    tol : float
        We stop when restarting the method increases ``log(ratio)`` by less than this.
    max_iter : int
        Maximal number of iterations.

    Notes
    -----
    The ratio is a lower bound on ``L_{gamma,d} / L^sc``, up to discretization errors.
    If the grid is too coarse, the potential can concentrate on a single grid point,
    and the ratio is meaningless: always check the convergence with ``n_points``.
    """
    if gamma <= 0 or gamma + grid.dim / 2 <= 1:
        raise ValueError("We need gamma > 0 and gamma + d/2 > 1.")
    objective = _Objective(grid, gamma, guess, norm)
    z = objective.pack(guess)
    # The potential W must be nonnegative. The other variables are free.
    lower = np.full(z.size, -np.inf)
    lower[: grid.size] = 0
    bounds = Bounds(lower, np.inf)
    value, n_iterations = np.inf, 0
    # Near the optimum, L-BFGS may stop because of rounding errors in the line search.
    # Restarting it, which clears its memory, is then enough to make progress.
    while n_iterations < max_iter:
        result = minimize(
            objective,
            z,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={
                "maxiter": max_iter - n_iterations,
                "maxfun": 2 * max_iter,
                "maxcor": 30,
                "ftol": 1e-15,
                "gtol": 1e-12,
            },
        )
        n_iterations += max(result.nit, 1)
        z, improvement, value = result.x, value - result.fun, result.fun
        if improvement < tol:
            return objective.evaluate(z)[2]
    raise RuntimeError(f"No convergence after {max_iter} iterations.")


def optimize_with_diagonalization(
    grid: BlochGrid,
    gamma: float,
    potential: np.ndarray,
    n_bands: int,
    *,
    norm: float | None = None,
    max_rounds: int = 10,
) -> PeriodicState:
    """Variant of :func:`optimize_potential` for small grids, mostly for d = 1.

    A function whose energy is positive does not contribute to the ratio, so the
    optimization leaves it unchanged even if there is a negative eigenvalue. This can
    happen when a band crosses zero. We therefore alternate the optimization with
    exact diagonalizations, until the ratio is stable.
    """
    previous = -np.inf
    for _ in range(max_rounds):
        guess = guess_from_potential(grid, potential, n_bands)
        state = optimize_potential(grid, gamma, guess, norm=norm)
        if state.ratio - previous < 1e-11:
            return state
        previous, potential = state.ratio, state.potential
    raise RuntimeError(f"No convergence after {max_rounds} diagonalizations.")
