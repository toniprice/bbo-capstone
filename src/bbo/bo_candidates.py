"""Candidate-point generation utilities for Bayesian Optimisation."""

from typing import Literal

import numpy as np
from scipy.stats import qmc

from bbo.generic_utils import coalesce

CandidateMethod = Literal["grid", "sobol"]

DEFAULT_GRID_SIZE = 100
DEFAULT_N_SOBOL = 2**14
MEDIUM_N_SOBOL = 2**16
HIGH_N_SOBOL = 2**17


def _get_default_n_sobol(n_dims: int) -> int:
    """Return a Sobol budget scaled to the input dimensionality."""
    if n_dims >= 7:
        return HIGH_N_SOBOL
    if n_dims >= 5:
        return MEDIUM_N_SOBOL
    return DEFAULT_N_SOBOL


def get_grid_candidates(n_dims: int, grid_size: int) -> np.ndarray:
    """Generate a regular grid of `grid_size**n_dims` points in `[0, 1)`."""

    axis = np.linspace(0.0, 1.0, grid_size, endpoint=False)
    mesh = np.meshgrid(*[axis] * n_dims, indexing="ij")
    return np.stack(mesh, axis=-1).reshape(-1, n_dims)


def get_sobol_candidates(
    n_dims: int, n_points: int, seed: int | None = None
) -> np.ndarray:
    """Generate scrambled Sobol points in `[0, 1)`.

    The returned point count is `n_points` rounded up to the next power of two,
    preserving the balance properties of the sequence.
    """

    exponent = max(int(np.ceil(np.log2(n_points))), 0)
    sampler = qmc.Sobol(d=n_dims, scramble=True, rng=seed)
    return sampler.random_base2(exponent)


def generate_candidates(
    n_dims: int,
    method: CandidateMethod | None = None,
    grid_size: int = DEFAULT_GRID_SIZE,
    n_sobol: int | None = None,
    seed: int | None = None,
) -> np.ndarray:
    """Generate acquisition candidates in `[0, 1)^n_dims`.

    Args:
        n_dims: Number of input dimensions.
        method: `'grid'` or `'sobol'`. If omitted, a grid is used for up to two
            dimensions and Sobol points above that.
        grid_size: Coordinates per dimension for the grid method.
        n_sobol: Approximate number of points for the Sobol method. By default,
            the budget scales with dimensionality.
        seed: Random seed for the Sobol scrambling.

    Returns:
        An array of candidates with shape `(N, n_dims)`.
    """

    method = coalesce(method, "grid" if n_dims <= 2 else "sobol")

    if method == "grid":
        return get_grid_candidates(n_dims, grid_size)
    sobol_budget = _get_default_n_sobol(n_dims) if n_sobol is None else n_sobol
    return get_sobol_candidates(n_dims, sobol_budget, seed)
