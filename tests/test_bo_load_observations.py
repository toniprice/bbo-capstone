"""Test loading observation history (model training data)."""

import numpy as np
import pytest

from bbo.bo_history import ITERATIONS_FILE, OBSERVATIONS_FILE, load_observations


@pytest.fixture(name="history")
def training_history(tmp_path):
    """Create initial observations, one evaluation and a pending iteration."""

    directory = tmp_path / "function_1"
    directory.mkdir()

    # Initial inputs retain their original precision; later proposals are to a fixed
    # number of decimal places

    # obervations.csv
    #
    # function_id,iteration,x1,y
    # function_1,0,0.123456789,1.23456789
    # function_1,0,0.4,2.0
    # function_1,1,0.665544,3.0

    # iterations.csv
    #
    # function_id,iteration,x1,status
    # function_1,1,0.665544,completed
    # function_1,2,0.887766,proposed

    (directory / OBSERVATIONS_FILE).write_text(
        "function_id,iteration,x1,y\n"
        "function_1,0,0.123456789,1.23456789\n"
        "function_1,0,0.4,2.0\n"
        "function_1,1,0.665544,3.0\n",
        encoding="utf-8",
    )

    (directory / ITERATIONS_FILE).write_text(
        "function_id,iteration,x1,status\n"
        "function_1,1,0.665544,completed\n"
        "function_1,2,0.887766,proposed\n",
        encoding="utf-8",
    )

    return tmp_path


def test_initial_data_without_iteration_file(tmp_path):
    """Loading initial data does not need an iterations file."""
    directory = tmp_path / "function_1"
    directory.mkdir()
    (directory / OBSERVATIONS_FILE).write_text(
        "function_id,iteration,x1,x2,y\nfunction_1,0,0.2,0.3,1.0\n",
        encoding="utf-8",
    )

    X, y = load_observations("function_1", through_iteration=0, results_dir=tmp_path)
    np.testing.assert_array_equal(X, [[0.2, 0.3]])
    np.testing.assert_array_equal(y, [1.0])


def test_load_training_data_and_cutoff(history):
    """Cumulative data is loaded up to a given iteration without writing anything."""
    directory = history / "function_1"
    entries_before = set(directory.iterdir())
    contents_before = {path: path.read_bytes() for path in entries_before}

    X, y = load_observations("function_1", through_iteration=1, results_dir=history)
    np.testing.assert_array_equal(X, [[0.123456789], [0.4], [0.665544]])
    np.testing.assert_array_equal(y, [1.23456789, 2.0, 3.0])

    initial_x, initial_y = load_observations(
        "function_1", through_iteration=0, results_dir=history
    )
    np.testing.assert_array_equal(initial_x, X[:2])
    np.testing.assert_array_equal(initial_y, y[:2])

    # Check that no files were modified or created during the load operation
    # Catch created or removed files
    assert set(directory.iterdir()) == entries_before
    # Catch changes to existing file contents
    assert {path: path.read_bytes() for path in entries_before} == contents_before


@pytest.mark.parametrize(
    "problem", ["missing", "duplicate", "nonfinite", "mismatch", "pending"]
)
def test_reject_unusable_training_data(history, problem):
    """Reject missing, duplicate, nonfinite or mismatched observations for training."""
    path = history / "function_1" / OBSERVATIONS_FILE

    if problem == "missing":
        contents = path.read_text().replace("function_1,1,0.665544,3.0\n", "")
    elif problem == "duplicate":
        contents = path.read_text() + "function_1,1,0.665544,3.0\n"
    elif problem == "nonfinite":
        contents = path.read_text().replace("3.0", "nan")
    else:
        path = history / "function_1" / ITERATIONS_FILE
        contents = path.read_text()
        if problem == "mismatch":
            contents = contents.replace("0.665544", "0.776655")
        else:
            contents = contents.replace("completed", "proposed")

    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError):
        load_observations("function_1", through_iteration=1, results_dir=history)


@pytest.mark.parametrize("filename", [OBSERVATIONS_FILE, ITERATIONS_FILE])
def test_missing_required_file(history, filename):
    """Missing required history raises and does not fall back to initial data."""
    (history / "function_1" / filename).unlink()
    with pytest.raises(FileNotFoundError):
        load_observations("function_1", through_iteration=1, results_dir=history)


@pytest.mark.parametrize("cutoff", [-1, True, 1.5])
def test_invalid_cutoff(history, cutoff):
    """Integer cutoff must be nonnegative; bools are not accepted."""
    with pytest.raises(ValueError, match="nonnegative integer"):
        load_observations("function_1", through_iteration=cutoff, results_dir=history)


def test_order_and_full_precision(history):
    """Loading preserves precision and initial order; later rows sort by iteration."""
    directory = history / "function_1"

    (directory / OBSERVATIONS_FILE).write_text(
        "function_id,iteration,x1,y\n"
        "function_1,2,0.887766,4.0\n"
        "function_1,0,0.31940388883889725,1.3226770395454077e-79\n"
        "function_1,1,0.665544,3.0\n"
        "function_1,0,0.2,2.0\n"
        "function_1,3,0.900000,nan\n",
        encoding="utf-8",
    )

    path = directory / ITERATIONS_FILE
    path.write_text(path.read_text().replace("proposed", "completed"), encoding="utf-8")

    X, y = load_observations("function_1", through_iteration=2, results_dir=history)
    np.testing.assert_array_equal(
        X, [[0.31940388883889725], [0.2], [0.665544], [0.887766]]
    )
    np.testing.assert_array_equal(y, [1.3226770395454077e-79, 2.0, 3.0, 4.0])


@pytest.mark.parametrize(
    "row",
    [
        "function_1,1,0.665544,completed\nfunction_1,1,0.665544,completed\n",
        "function_2,1,0.665544,completed\n",
        "function_1,1.5,0.665544,completed\n",
    ],
)
def test_invalid_submission_association(history, row):
    """Ambiguous, wrong-function or invalid submission identifiers are rejected."""
    (history / "function_1" / ITERATIONS_FILE).write_text(
        "function_id,iteration,x1,status\n" + row, encoding="utf-8"
    )
    with pytest.raises(ValueError):
        load_observations("function_1", through_iteration=1, results_dir=history)
