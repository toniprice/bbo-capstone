"""Acquisition functions for Bayesian Optimisation."""

from collections.abc import Callable

import numpy as np
from scipy.stats import norm

AcquisitionFunction = Callable[[np.ndarray, np.ndarray], np.ndarray]


# Example usage:
#   acquisition_fn = ucb(beta=1.96)
#   acquisition_fn = pi(best_y=float(np.max(y)), xi=0.05)
#   acquisition_fn = ei(best_y=float(np.max(y)), xi=0.01)


def ucb(beta: float = 1.96) -> AcquisitionFunction:
    """Create an Upper Confidence Bound (UCB) acquisition function (closure).

    Args:
        beta: Weight applied to posterior standard deviation, conventionally
            non-negative for UCB. The default is 1.96.

    Returns:
        A callable accepting posterior-mean and standard-deviation arrays and
        returning `mean + beta * sd` elementwise.
    """
    if beta < 0:
        raise ValueError("beta must be non-negative")

    return lambda mean, sd: mean + beta * sd


def pi(best_y: float, xi: float = 0.01) -> AcquisitionFunction:
    """Create a Probability of Improvement (PI) acquisition function (closure).

    Args:
        best_y: Best (highest) observed output so far, expressed on the same scale as
            the surrogate model's predictions. This scale must be consistent between
            best_y, the posterior mean and and standard deviation.
        xi: Non-negative margin by which an improvement must exceed `best_y`;
            larger values favour exploration.

    Returns:
        A callable accepting posterior-mean and standard-deviation arrays and returning
        the probability of improvement over `best_y + xi` for each candidate point. Note
        that when the posterior standard deviation is zero and the improvement is zero,
        the strict probability of improvement is zero.
    """

    if xi < 0:
        raise ValueError("xi must be non-negative")

    # Formula:
    #   z = (mean - (best_y + xi)) / sd  # best_y + xi is the improvement threshold
    #   p_i = Phi(z)
    # where z is the standardised improvement, phi(.) is Standard Normal density and
    # Phi(.) is Standard Normal CDF.

    def acquisition_func(mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
        improvement = mean - best_y - xi

        with np.errstate(divide="ignore", invalid="ignore"):
            z = improvement / sd
            scores = norm.cdf(z)

        # When sd = 0 and improvement = 0, the strict probability of improvement is zero
        return np.where(sd > 0, scores, (improvement > 0).astype(float))

    return acquisition_func


def ei(best_y: float, xi: float = 0.01) -> AcquisitionFunction:
    """Create an Expected Improvement (EI) acquisition function (closure).

    Args:
        best_y: Best (highest) observed output so far, expressed on the same scale as
            the surrogate model's predictions. This scale must be consistent between
            best_y, the posterior mean and and standard deviation.
        xi: Non-negative margin by which an improvement must exceed `best_y`.

    Returns:
        A callable accepting posterior-mean and standard-deviation arrays and returning
        the expected improvement over `best_y + xi` for each candidate point. Note that
        when the posterior standard deviation is zero, the EI is simply the improvement
        if it's positive, otherwise zero.
    """

    if xi < 0:
        raise ValueError("xi must be non-negative")

    # Formula:
    #   z = (mean - (best_y + xi)) / sd  # best_y + xi is the improvement threshold
    #   e_i = (mean - (best_y + xi)) * Phi(z) + sd * phi(z)
    # where z is the standardised improvement, phi(.) is Standard Normal density and
    # Phi(.) is Standard Normal CDF.

    def acquisition_func(mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
        improvement = mean - best_y - xi

        # When sd is zero, EI is simply the improvement if it's positive, otherwise
        # zero:
        #   EI = max(mu - y_best - xi, 0)

        with np.errstate(divide="ignore", invalid="ignore"):
            # Note: The expression can suffer cancellation when improvement is strongly
            # negative - but this subtlety will be considered out of scope for now,
            # unless a use-case emerges to handle it.
            z = improvement / sd
            scores = improvement * norm.cdf(z) + sd * norm.pdf(z)

        return np.where(sd > 0, scores, np.maximum(improvement, 0.0))

    return acquisition_func
