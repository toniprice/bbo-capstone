"""Read raw training observations and verify their submitted coordinates."""

from pathlib import Path

import numpy as np
import pandas as pd

OBSERVATIONS_FILE = "observations.csv"
ITERATIONS_FILE = "iterations.csv"

FUNCTION_ID_SUBDIR_ERR_MSG = "function_id must correspond to a single subdirectory name"


def load_observations(
    function_id: str,
    *,
    through_iteration: int,
    results_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Load complete training data up to and including the given iteration.

    Args:
        function_id: Function identifier and results subdirectory name.
        through_iteration: Last evaluated iteration to include. Use `k - 1`
            when fitting the model for iteration `k`; zero means initial data.
        results_dir: Root containing initialised observation and iteration files.

    Returns:
        Input coordinates `X` and outputs `y`, in initial CSV row order followed
        by iteration order. Later observations are joined to iteration history
        to check completion and coordinates. No files are written.

    Raises:
        FileNotFoundError: If a required history file is missing.
        ValueError: If training data is incomplete, invalid, or inconsistent.
    """
    if (
        not function_id
        or Path(function_id).name != function_id
        or function_id in {".", ".."}
    ):
        raise ValueError(FUNCTION_ID_SUBDIR_ERR_MSG)
    if (
        isinstance(through_iteration, bool)
        or not isinstance(through_iteration, int)
        or through_iteration < 0
    ):
        raise ValueError("through_iteration must be a nonnegative integer")

    directory = results_dir / function_id
    observations = pd.read_csv(directory / OBSERVATIONS_FILE)

    coordinates = [f"x{i}" for i in range(1, len(observations.columns) - 2)]
    if not coordinates or list(observations.columns) != [
        "function_id",
        "iteration",
        *coordinates,
        "y",
    ]:
        raise ValueError("invalid observation columns")

    labels = observations["iteration"].to_numpy(dtype=float)
    if not np.all(np.isfinite(labels) & (labels >= 0) & (labels % 1 == 0)):
        raise ValueError("observation iteration numbers must be nonnegative integers")

    observations = observations.loc[labels <= through_iteration].sort_values(
        "iteration", kind="stable"
    )

    counts = observations.groupby("iteration").size()
    if (
        not observations["iteration"].eq(0).any()
        or set(counts.index) != set(range(through_iteration + 1))
        or not counts.drop(index=0, errors="ignore").eq(1).all()
    ):
        raise ValueError("missing or duplicate observations")

    if not observations["function_id"].eq(function_id).all():
        raise ValueError("observation function_id does not match")

    values = observations[[*coordinates, "y"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("observations must be finite")

    if through_iteration > 0:
        _validate_observations_against_iterations(
            observations, coordinates, directory / ITERATIONS_FILE, through_iteration
        )

    return values[:, :-1], values[:, -1]


def _validate_observations_against_iterations(
    observations: pd.DataFrame,
    coordinates: list[str],
    history_path: Path,
    through_iteration: int,
) -> None:
    """Check that later observations match completed iteration records.

    Args:
        observations: Validated observations up to and including the requested cutoff.
        coordinates: Names of the input coordinate columns.
        history_path: Path to the iteration history CSV.
        through_iteration: Last evaluated iteration to check.

    Raises:
        FileNotFoundError: If iteration history is missing.
        ValueError: If iteration records are invalid or disagree with observations.
    """
    history = pd.read_csv(history_path)

    required = ["function_id", "iteration", *coordinates, "status"]
    if not set(required).issubset(history.columns):
        raise ValueError("invalid iteration columns")

    labels = history["iteration"].to_numpy(dtype=float)
    if not np.all(np.isfinite(labels) & (labels >= 1) & (labels % 1 == 0)):
        raise ValueError("history iterations must be positive integers")

    history = history.loc[history["iteration"].between(1, through_iteration)]
    if (
        not history["function_id"].eq(observations["function_id"].iloc[0]).all()
        or history["iteration"].duplicated().any()
    ):
        raise ValueError("history function_id mismatch or duplicate iterations")

    merged = observations.loc[observations["iteration"] > 0].merge(
        history[required],
        on=["function_id", "iteration"],
        how="left",
        suffixes=("", "_recorded"),
        validate="one_to_one",
    )
    if not merged["status"].eq("completed").all() or not np.array_equal(
        merged[coordinates].to_numpy(dtype=float),
        merged[[f"{name}_recorded" for name in coordinates]].to_numpy(dtype=float),
    ):
        raise ValueError("iteration history is incomplete or contradicts observations")
