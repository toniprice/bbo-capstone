"""In-memory operations and diagnostics from fitting a surrogate."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

type JSONValue = (
    None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]
)
type Predictions = dict[str, dict[str, np.ndarray]]


@dataclass
class FittedSurrogate[Model]:
    """Expose a fitted model, array operations and already-computed diagnostics.

    Prediction leaves have a leading point dimension; scores have shape `(n_points,)`.
    `fit` contains JSON-compatible diagnostics, not a serialised estimator.
    """

    # Model is a type parameter, not a similarly named field, and the distinction is
    # clear - so suppress the SonarQube warning for 'model' being a class attribute with
    # the same name as the type parameter 'Model'.
    model: Model  # NOSONAR
    description: str
    score_points: Callable[[np.ndarray], np.ndarray]
    predict_points: Callable[[np.ndarray], Predictions]
    fit: dict[str, JSONValue]
