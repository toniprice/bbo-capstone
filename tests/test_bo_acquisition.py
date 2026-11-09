"""Test BO acquisition functions."""

import numpy as np
import pytest

from bbo.bo_acquisition import ei, pi, ucb


@pytest.mark.parametrize(
    ("factory", "kwargs"),
    [
        (ucb, {"beta": -0.1}),
        (pi, {"best_y": 1.0, "xi": -0.1}),
        (ei, {"best_y": 1.0, "xi": -0.1}),
    ],
)
def test_invalid_parameters(factory, kwargs):
    """Acquisition factories reject negative exploration parameters."""
    with pytest.raises(ValueError, match="must be non-negative"):
        factory(**kwargs)


def test_ucb():
    """UCB acquisition function returns mean + beta * sd."""

    acquisition_func = ucb(beta=2.0)

    mean = np.array([0.2, 0.5])
    sd = np.array([0.1, 0.3])

    result = acquisition_func(mean, sd)

    expected = np.array([0.4, 1.1])

    np.testing.assert_allclose(result, expected, atol=1e-9)


def test_pi():
    """PI matches known standard normal probabilities."""
    acquisition_func = pi(best_y=1.0, xi=0.1)

    mean = np.array([0.6, 1.1, 1.6])
    sd = np.array([0.5, 0.2, 0.5])

    # Formula:
    #   z = (mean - (best_y + xi)) / sd  # best_y + xi is the improvement threshold
    #   p_i = Phi(z)
    # where z is the standardised improvement, phi(.) is Standard Normal density and
    # Phi(.) is Standard Normal CDF.
    #
    # improvement_threshold = best_y + xi
    # improvement = mean - improvement_threshold
    # z = improvement / sd
    # p_i = Phi(z)
    #
    # Values:
    #   improvement_threshold = best_y + xi = 1.1
    #   improvement = [-0.5, 0, 0.5]
    #   z = [-1, 0, 1]
    #   p_i = [0.1586552539, 0.5, 0.8413447461]

    result = acquisition_func(mean, sd)

    expected = np.array(
        [
            0.1586552539,
            0.5,
            0.8413447461,
        ]
    )

    np.testing.assert_allclose(result, expected, atol=1e-9)


def test_pi_with_zero_sd():
    """PI handles zero standard deviation, including zero improvement."""
    acquisition_func = pi(best_y=1.0, xi=0.0)

    mean = np.array([0.9, 1.0, 1.1])
    sd = np.zeros(3)

    result = acquisition_func(mean, sd)

    np.testing.assert_allclose(result, [0.0, 0.0, 1.0], atol=1e-9)


def test_ei():
    """EI matches known analytical reference values."""
    acquisition_func = ei(best_y=1.0, xi=0.1)

    mean = np.array([0.6, 1.1, 1.6])
    sd = np.array([0.5, 0.2, 0.5])

    # Formula:
    #   z = (mean - (best_y + xi)) / sd  # best_y + xi is the improvement threshold
    #   e_i = (mean - (best_y + xi)) * Phi(z) + sd * phi(z)
    # where z is the standardised improvement, phi(.) is Standard Normal density and
    # Phi(.) is Standard Normal CDF.
    #
    # improvement_threshold = best_y + xi
    # improvement = mean - improvement_threshold
    # z = improvement / sd
    # e_i = improvement * Phi(z) + sd * phi(z)
    #
    # Values:
    #   improvement_threshold = best_y + xi = 1.1
    #   improvement= [-0.5, 0, 0.5]
    #   z = [-1, 0, 1]
    #   e_i = [0.0416577353, 0.0797884561, 0.5416577353]

    result = acquisition_func(mean, sd)

    expected = np.array(
        [
            0.0416577353,
            0.0797884561,
            0.5416577353,
        ]
    )

    np.testing.assert_allclose(result, expected, atol=1e-9)


def test_ei_with_zero_sd():
    """EI handles zero std deviation, including zero improvement."""

    result = ei(best_y=1.0, xi=0.1)(
        np.array([0.9, 1.1, 1.5]), np.array([0.0, 0.0, 0.0])
    )

    np.testing.assert_allclose(result, [0.0, 0.0, 0.4], atol=1e-9)
