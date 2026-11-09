"""Test BO acquisition candidate generation."""

import numpy as np

from bbo.bo_candidates import (
    get_grid_candidates,
    get_sobol_candidates,
)


def test_generate_candidates():
    """Grid candidates are correctly generated."""

    n_dims = 2
    grid_size = 3

    # Hardcode the expected candidates for a 3x3 grid in 2D
    exp_candidates = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.33333333],
            [0.0, 0.66666667],
            [0.33333333, 0.0],
            [0.33333333, 0.33333333],
            [0.33333333, 0.66666667],
            [0.66666667, 0.0],
            [0.66666667, 0.33333333],
            [0.66666667, 0.66666667],
        ]
    )

    act_candidates = get_grid_candidates(n_dims, grid_size)
    assert act_candidates.shape == exp_candidates.shape
    # Check to within a tolerance due to floating-point precision
    assert np.allclose(act_candidates, exp_candidates, rtol=1e-7, atol=1e-7)


def test_generate_candidates_sobol():
    """Sobol candidates are correctly generated."""

    seed = 42

    n_dims = 2
    n_points = 6

    exp_candidates = np.array(
        [
            [0.20519809, 0.66250797],
            [0.66635759, 0.06745565],
            [0.87233253, 0.87964325],
            [0.25489204, 0.35129675],
            [0.48485526, 0.83023647],
            [0.88303834, 0.42316782],
            [0.59291902, 0.60986633],
            [0.03845591, 0.14451471],
        ]
    )

    act_candidates = get_sobol_candidates(n_dims, n_points, seed=seed)
    assert act_candidates.shape == exp_candidates.shape
    # Check to within a tolerance due to floating-point precision
    assert np.allclose(act_candidates, exp_candidates, rtol=1e-7, atol=1e-7)
