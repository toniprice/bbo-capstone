"""Fit a Matérn GP with explicit fitting and UCB settings."""

import warnings
from copy import deepcopy
from typing import Any, cast

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

from bbo.bo_acquisition import ucb
from bbo.bo_surrogate import FittedSurrogate, JSONValue, Predictions


def _section(value: Any, keys: set[str], name: str) -> dict[str, Any]:
    """Require exactly the supported keys in one settings section."""
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{name} requires exactly these keys: {sorted(keys)}")
    return value


def _number(value: Any, name: str) -> float:
    """Require a finite JSON number, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    if not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _matern(settings: Any) -> Matern:
    """Construct the supported scalar signal kernel from explicit settings."""
    config = _section(
        settings, {"type", "length_scale", "length_scale_bounds", "nu"}, "kernel"
    )

    if config["type"] != "Matern":
        raise ValueError("only a Matern signal kernel is supported")

    length = _number(config["length_scale"], "length_scale")
    nu = _number(config["nu"], "nu")
    if length <= 0 or nu <= 0:
        raise ValueError("length_scale and nu must be positive")

    bounds = config["length_scale_bounds"]
    if bounds != "fixed":
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ValueError("length_scale_bounds must be 'fixed' or [lower, upper]")
        lower, upper = [_number(value, "length_scale_bounds") for value in bounds]
        if not 0 < lower < upper:
            raise ValueError("length_scale_bounds must satisfy 0 < lower < upper")
        bounds = (lower, upper)

    return Matern(length_scale=length, length_scale_bounds=bounds, nu=nu)


def _model(settings: Any) -> GaussianProcessRegressor:  # NOSONAR
    """Validate the supported model choices without supplying fitting defaults."""

    # Note: sonarqube's cognitive complexity metric is high here because of the many
    # nested checks and branches. Extracting those blocks into helpers would reduce the
    # function's measured complexity, but would add names, signatures and additional
    # navigation without substantially simplifying the overall logic. Hence the
    # override.

    config = _section(
        settings,
        {"family", "kernel", "alpha", "normalize_y", "optimizer", "random_state"},
        "model",
    )

    if config["family"] != "gp":
        raise ValueError("model.family must be 'gp'")
    alpha = _number(config["alpha"], "alpha")
    if alpha < 0 or not isinstance(config["normalize_y"], bool):
        raise ValueError("alpha must be nonnegative and normalize_y must be boolean")

    optimizer = config["optimizer"]
    restarts = 0
    if optimizer != {"method": "fixed"}:
        optimizer = _section(optimizer, {"method", "restarts"}, "optimizer")
        restarts = optimizer["restarts"]
        if optimizer["method"] != "fmin_l_bfgs_b":
            raise ValueError("unsupported optimiser method")
        if isinstance(restarts, bool) or not isinstance(restarts, int) or restarts < 0:
            raise ValueError("optimizer.restarts must be a nonnegative integer")

    random_state = config["random_state"]
    seed = None
    if random_state != {"mode": "unseeded"}:
        random_state = _section(random_state, {"mode", "seed"}, "random_state")
        seed = random_state["seed"]
        if random_state["mode"] != "seeded":
            raise ValueError("unsupported random_state mode")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError("random_state.seed must be an integer in [0, 2**32)")

    options: dict[str, Any] = {
        "kernel": _matern(config["kernel"]),
        "alpha": alpha,
        "normalize_y": config["normalize_y"],
        "optimizer": None if optimizer["method"] == "fixed" else "fmin_l_bfgs_b",
        "n_restarts_optimizer": restarts,
        "random_state": seed,
    }
    return GaussianProcessRegressor(**options)


def _scoring(settings: Any) -> float:
    """Validate identity preprocessing and target-scale UCB, returning its weight."""
    preprocessing = _section(
        settings["preprocessing"], {"input", "target"}, "preprocessing"
    )
    if any(value != {"method": "identity"} for value in preprocessing.values()):
        raise ValueError("only identity input and target preprocessing are supported")

    scoring = _section(
        settings["proposal_scoring"],
        {"method", "beta", "scale", "sd"},
        "proposal_scoring",
    )
    if (
        scoring["method"] != "UCB"
        or scoring["scale"] != "target"
        or scoring["sd"] not in ("latent", "observation")
    ):
        raise ValueError(
            "only target-scale UCB with latent or observation SD is supported"
        )

    beta = _number(scoring["beta"], "beta")
    if beta < 0:
        raise ValueError("beta must be nonnegative")
    return beta


def fit_gp(
    settings: dict[str, Any], X: np.ndarray, y: np.ndarray
) -> FittedSurrogate[GaussianProcessRegressor]:
    """Fit a scalar-output Matérn GP and bind named predictions and UCB scoring.

    Args:
        settings: Exactly the `model`, `preprocessing` and `proposal_scoring` sections
            of an experiment configuration. All choices are explicit; unknown, missing
            and unsupported settings are rejected. See `docs/gp-fitting.md` for the
            supported vocabulary.
        X: Finite training coordinates with shape `(n_samples, n_features)`.
        y: Finite raw outputs with shape `(n_samples,)`.

    Returns:
        Raw fitted estimator, description, array operations and fit diagnostics.
        Predictions are in target units, equal to raw units for identity targets. For
        this signal-only kernel, `latent_sd` and `observation_sd` are equal. `alpha`
        affects training covariance but adds no noise at prediction points. Inputs and
        settings are not modified or retained as mutable aliases.

    Raises:
        TypeError: If a numeric setting is not a number.
        ValueError: If settings or training arrays are invalid or unsupported.
        numpy.linalg.LinAlgError: If the training covariance is not positive definite.
    """
    config = deepcopy(
        _section(settings, {"model", "preprocessing", "proposal_scoring"}, "settings")
    )

    acquisition = ucb(beta=_scoring(config))
    sd_field = f"{config['proposal_scoring']['sd']}_sd"
    gp = _model(config["model"])

    X = np.array(X, dtype=float, copy=True)
    y = np.array(y, dtype=float, copy=True)

    if X.ndim != 2 or 0 in X.shape or y.shape != (len(X),):
        raise ValueError("X must be nonempty and 2D; y must have shape (n_samples,)")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("training arrays must be finite")

    # Adapt the reference fitting helper's local warning capture.
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        gp.fit(X, y)

    def predict_points(points: np.ndarray) -> Predictions:
        mean, sd = cast(
            tuple[np.ndarray, np.ndarray], gp.predict(points, return_std=True)
        )
        return {"target": {"mean": mean, "latent_sd": sd, "observation_sd": sd.copy()}}

    def score_points(points: np.ndarray) -> np.ndarray:
        prediction = predict_points(points)["target"]
        return acquisition(prediction["mean"], prediction[sd_field])

    fitted_kernel = cast(Matern, gp.kernel_)

    # These estimator attributes are the effective values, including sklearn's
    # handling of constant targets; recomputing std(y) could disagree with the fit.
    normalization: dict[str, JSONValue] = {
        "mean": float(np.asarray(gp._y_train_mean).item()),  # type: ignore[attr-defined] # pylint: disable=protected-access,line-too-long
        "scale": float(np.asarray(gp._y_train_std).item()),  # type: ignore[attr-defined] # pylint: disable=protected-access
    }

    fit: dict[str, JSONValue] = {
        "kernel": {
            **config["model"]["kernel"],
            "length_scale": float(fitted_kernel.length_scale),  # type: ignore[attr-defined] pylint: disable=line-too-long
        },
        "kernel_display": str(fitted_kernel),
        "log_marginal_likelihood": float(
            cast(float, gp.log_marginal_likelihood_value_)
        ),
        "preprocessing": {"gp_target_normalization": normalization},
        "warnings": [str(item.message) for item in captured],
    }

    return FittedSurrogate(
        model=gp,
        description=(
            "Matérn GP with identity targets; "
            f"UCB using {config['proposal_scoring']['sd']} SD"
        ),
        score_points=score_points,
        predict_points=predict_points,
        fit=fit,
    )
