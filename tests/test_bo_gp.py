"""Test array-based GP fitting and its statistical meanings."""

import json
from copy import deepcopy
from typing import Any, cast

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.gaussian_process import GaussianProcessRegressor

from bbo.bo_gp import fit_gp


@pytest.fixture(name="settings")
def gp_settings():
    """Provide explicit settings for a small fixed exponential Matérn GP."""
    return {
        "model": {
            "family": "gp",
            "kernel": {
                "type": "Matern",
                "length_scale": 0.5,
                "length_scale_bounds": "fixed",
                "nu": 0.5,
            },
            "alpha": 0.1,
            "normalize_y": False,
            "optimizer": {"method": "fixed"},
            "random_state": {"mode": "unseeded"},
        },
        "preprocessing": {
            "input": {"method": "identity"},
            "target": {"method": "identity"},
        },
        "proposal_scoring": {
            "method": "UCB",
            "beta": 2.0,
            "scale": "target",
            "sd": "latent",
        },
    }


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("constant", [False, True])
def test_predictions_and_scores(settings, normalize, constant):
    """Predictions and UCB match independently calculated posterior moments."""
    settings["model"]["normalize_y"] = normalize

    X = np.array([[0.0], [1.0]])
    y = np.array([2.0, 2.0 if constant else 6.0])

    points = np.array([[0.25], [0.75]])
    surrogate = fit_gp(settings, X, y)

    # With nu=1/2, k(a,b) = exp(-|a-b| / length_scale). Add alpha only to the diagonal
    # of the training covariance; do not use an sklearn kernel or predictor here.
    covariance = np.array([[1.1, np.exp(-2)], [np.exp(-2), 1.1]])
    cross = np.exp(-np.abs(points - X.T) / 0.5)
    mean = float(y.mean()) if normalize else 0.0
    scale = 2.0 if normalize and not constant else 1.0
    expected_mean = mean + scale * cross @ np.linalg.solve(
        covariance, (y - mean) / scale
    )
    expected_sd = scale * np.sqrt(
        1 - np.sum(cross * np.linalg.solve(covariance, cross.T).T, axis=1)
    )

    predictions = surrogate.predict_points(points)["target"]

    assert all(value.shape == (2,) for value in predictions.values())
    assert_allclose(predictions["mean"], expected_mean)
    assert_allclose(predictions["latent_sd"], expected_sd)
    assert_allclose(predictions["observation_sd"], expected_sd)

    assert_allclose(surrogate.score_points(points), expected_mean + 2 * expected_sd)
    assert surrogate.predict_points(points[:1])["target"]["mean"].shape == (1,)
    assert surrogate.fit["preprocessing"] == {
        "gp_target_normalization": {"mean": mean, "scale": scale}
    }
    assert surrogate.fit["warnings"] == []
    assert isinstance(surrogate.model, GaussianProcessRegressor)
    assert_allclose(surrogate.model.predict(points), expected_mean)
    json.dumps(surrogate.fit, allow_nan=False)

    # The fitted surrogate owns its training arrays and configuration; caller edits must
    # not change the fitted predictor, scoring weight or reported bounds.
    X[:] = 10
    y[:] = -100
    settings["proposal_scoring"]["beta"] = 100
    assert_allclose(surrogate.score_points(points), expected_mean + 2 * expected_sd)


def test_optimized_fit(settings):
    """Seeded fitting preserves initial settings and captures real boundary warnings."""
    settings["model"].update(
        optimizer={"method": "fmin_l_bfgs_b", "restarts": 1},
        random_state={"mode": "seeded", "seed": 7},
    )
    settings["model"]["kernel"].update(
        length_scale=0.15, length_scale_bounds=[0.1, 0.2]
    )
    settings["proposal_scoring"]["sd"] = "observation"
    original = deepcopy(settings)

    X, y = np.array([[0.0], [0.3], [0.9]]), np.full(3, 2.0)

    surrogate = fit_gp(settings, X, y)
    repeated = fit_gp(settings, X, y)

    assert settings == original
    assert surrogate.fit == repeated.fit
    assert_allclose(surrogate.score_points(X), repeated.score_points(X))
    assert isinstance(surrogate.model, GaussianProcessRegressor)

    model = surrogate.model
    fit = cast(dict[str, Any], surrogate.fit)

    assert model.get_params()["kernel"].length_scale == 0.15
    assert fit["kernel"]["length_scale"] == pytest.approx(0.2)
    assert any("upper bound" in message for message in fit["warnings"])
    assert fit["log_marginal_likelihood"] > model.log_marginal_likelihood(
        np.log([0.15])
    )
    settings["model"]["kernel"]["length_scale_bounds"][0] = 0.01
    assert fit["kernel"]["length_scale_bounds"] == [0.1, 0.2]


# fmt: off
# pylint: disable=line-too-long
@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("model",            "family"),                        "nn",                             "family"),
        (("model",            "kernel", "type"),                "WhiteKernel",                    "signal kernel"),
        (("model",            "kernel", "length_scale"),        [0.5],                            "finite number"),
        (("model",            "kernel", "length_scale_bounds"), [1, 0.1],                         "lower < upper"),
        (("model",            "alpha"),                         float("nan"),                     "finite number"),
        (("model",            "normalize_y"),                   "yes",                            "boolean"),
        (("model",            "optimizer"),                     None,                             "optimizer"),
        (("model",            "optimizer"),                     {"method": "fmin_l_bfgs_b"},      "restarts"),
        (("model",            "random_state"),                  {"mode": "seeded", "seed": True}, "seed"),
        (("model",            "extra"),                         1,                                "exactly these keys"),
        (("preprocessing",    "target"),                        {"method": "log", "offset": 1},   "identity"),
        (("proposal_scoring", "beta"),                          -1,                               "nonnegative"),
        (("proposal_scoring", "scale"),                         "raw",                            "target-scale UCB"),
        (("proposal_scoring", "method"),                        "EI",                             "target-scale UCB"),
    ],
)
def test_unsupported_settings(settings, path, value, message):
    """Invalid or unsupported settings fail instead of silently selecting defaults."""
    section = settings

    for key in path[:-1]:
        section = section[key]

    section[path[-1]] = value

    with pytest.raises((TypeError, ValueError), match=message):
        fit_gp(settings, np.array([[0.0], [1.0]]), np.array([2.0, 6.0]))
# pylint: enable=line-too-long
# fmt: on


# fmt: off
@pytest.mark.parametrize(
    ("X", "y"),
    [
        ([0, 1], [2, 6]),
        ([[0], [1]], [[2], [6]]),
        ([[0], [1]], [2, np.inf])
    ],
)
def test_invalid_training_arrays(settings, X, y):
    """Fitting rejects wrong array shapes and nonfinite training values."""
    with pytest.raises(ValueError, match="shape|finite"):
        fit_gp(settings, np.asarray(X), np.asarray(y))
# fmt: on
