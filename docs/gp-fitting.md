# Gaussian Process fitting

`bbo.bo_gp.fit_gp(settings, X, y)` fits a Gaussian Process from arrays.
It does not load history, search for candidates or write files.

`X` has shape `(n_samples, n_features)` and `y` has shape `(n_samples,)`; both must be finite and nonempty.
Fitting makes copies of training arrays and settings, leaving the caller's values unchanged.

Pass exactly the three model and scoring sections of an experiment configuration:

```python
import numpy as np
from bbo.bo_gp import fit_gp

settings = {
    "model": {
        "family": "gp",
        "kernel": {
            "type": "Matern",
            "length_scale": 0.3,
            "length_scale_bounds": [0.05, 2.0],
            "nu": 2.5,
        },
        "alpha": 1e-8,
        "normalize_y": True,
        "optimizer": {"method": "fmin_l_bfgs_b", "restarts": 2},
        "random_state": {"mode": "seeded", "seed": 0},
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

surrogate = fit_gp(settings, np.array([[0.0], [0.5]]), np.array([1.0, 2.0]))

predictions = surrogate.predict_points(np.array([[0.25], [0.75]]))
scores = surrogate.score_points(np.array([[0.25], [0.75]]))

gp = surrogate.model
```

A runner (still to be implemented) will extract these sections from the full resolved configuration.
History, objective, iteration and search settings do not constitute fitting inputs.
`fit_gp()` supplies maximisation scores but does not select a proposal.

Supported settings are intentionally limited:

- One scalar Matérn signal kernel with finite positive length scale and `nu`.
  Bounds are `"fixed"` or a finite interval `[lower, upper]` with `0 < lower < upper`.

- Finite nonnegative scalar `alpha` and boolean `normalize_y`.

- Optimiser `{"method": "fixed"}` or `{"method": "fmin_l_bfgs_b", "restarts": n}` for nonnegative integer `n` additional starts.

- Random state `{"mode": "seeded", "seed": n}` for an integer in `[0, 2**32)`, or `{"mode": "unseeded"}`.
  Use a seed for reproducible random optimiser restarts.

- Identity input and target preprocessing.

- Target-scale UCB with finite nonnegative `beta` and `sd` set to `"latent"` or `"observation"`.

Missing keys, unknown values such as `None`, extra keys and unsupported branches raise errors.
There are no implicit model, preprocessing or scoring defaults.
ARD, white-noise kernels, other acquisitions and transformed targets are intended for later implementation.

`FittedSurrogate` exposes the raw fitted estimator, a description, `predict_points`, `score_points` and already-computed `fit` diagnostics.

Predictions are arrays containing one value per input point, even for a single point.
The `predictions["target"]` dictionary contains `mean`, `latent_sd` and `observation_sd`.
The target values use the same units as the original output, even when the estimator normalises the data internally.
For this signal-only kernel, `latent_sd` and `observation_sd` are equal.
`alpha` affects the training covariance but is not added as new noise at prediction points.

`surrogate.fit` includes the fitted kernel, a readable kernel description, the log marginal likelihood, effective target-normalisation values, and any fitting warnings.

The original kernel settings remain unchanged in the configuration and estimator. The fitted parameter values are stored separately.

`fit["preprocessing"]["gp_target_normalization"]` records the effective `mean` and `scale`.
Normalisation details are read from the estimator itself, so constant-target behaviour stays consistent with predictions.

Fitting errors are raised normally, while warnings are saved for review.

The raw estimator is available for further analysis, but note that changing it can affect later predictions and scores.
