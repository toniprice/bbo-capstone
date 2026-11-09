"""Fixtures for testing the Bayesian Optimisation module."""

import numpy as np
import pytest


@pytest.fixture
def sample_data():
    """Provide a generator for a small, fixed dataset for testing.

    Returns:
        A function that generates a tuple (X, y) where X is an n-dimensional array of
            input values and y is a 1D array of observed outputs.
    """

    def generate_data(n_samples=5, n_dimensions=2, seed=42):
        """Generate a small, fixed dataset for testing."""

        # E.g.
        #     X = [
        #         [0.1, 0.2],
        #         [0.3, 0.7],
        #         [0.5, 0.5],
        #         [0.7, 0.3],
        #         [0.9, 0.8],
        #     ]
        #
        # y = [0.1, 0.4, 0.8, 0.3, 0.2]

        rng = np.random.default_rng(seed)

        X = rng.uniform(0, 1, size=(n_samples, n_dimensions))

        y = rng.uniform(0, 1, size=n_samples)

        return X, y

    return generate_data
