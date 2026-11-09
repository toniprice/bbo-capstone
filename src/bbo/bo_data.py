"""Data loading summary utilities for Bayesian Optimisation."""

from pathlib import Path

import numpy as np

from bbo.generic_utils import coalesce, show_visual_sep


def _load_npy_file(file_path: Path, description: str) -> np.ndarray:
    """Load a NumPy array.

    Args:
        file_path: Path to the `.npy` file to load.
        description: Human-readable description shown if the file is not found.

    Returns:
        The array loaded from the file.

    Raises:
        FileNotFoundError: If `file_path` does not exist.
    """
    try:
        return np.load(file_path)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"{description} data file not found: {file_path}"
        ) from error


def load_data(
    subdir: str,
    base_dir: Path | None = None,
    in_file_name: str | None = None,
    out_file_name: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load initial input and output arrays for BO.

    Files are read from `base_dir / "initial_data" / subdir`. If `base_dir`
    is omitted, the directory containing this module is used. The input and
    output filenames default to `initial_inputs.npy` and
    `initial_outputs.npy`, respectively.

    Args:
        subdir: Name of the data subdirectory, such as `"function_1"`.
        base_dir: Optional package directory containing `initial_data`.
        in_file_name: Optional input-array filename.
        out_file_name: Optional output-array filename.

    Returns:
        A pair `(X, y)` of NumPy arrays containing inputs and outputs.

    Raises:
        FileNotFoundError: If either data file is missing.
    """

    in_file_name = coalesce(in_file_name, "initial_inputs.npy")
    out_file_name = coalesce(out_file_name, "initial_outputs.npy")

    base_dir = coalesce(base_dir, Path(__file__).resolve().parents[0])
    base_dir = base_dir / "initial_data"

    in_file_path = base_dir / subdir / in_file_name
    out_file_path = base_dir / subdir / out_file_name

    X = _load_npy_file(in_file_path, "Initial input")
    y = _load_npy_file(out_file_path, "Initial output")

    return X, y


def _print_array_with_limit(
    arr: np.ndarray, descrip: str, max_rows: int = 10, precision_val: None | int = None
) -> None:
    """Print a NumPy array, limiting the number of rows displayed.

    Args:
        arr: The array to print.
        descrip: Description of the array, used in the printed header.
        max_rows: Maximum number of rows to display.
        precision_val: Number of decimal places to display for floating-point values.
            If `None`, the array's dtype precision is used for floating-point arrays,
            and the default precision is used for other dtypes.

    Returns:
        None. The array is printed to standard output.
    """

    default_precision = 6  # Default precision for non-floating-point arrays

    # Limit the number of rows displayed
    if arr.shape[0] > max_rows:
        arr = arr[:max_rows]

    print(f"\n{descrip} (up to {max_rows} rows shown):")

    # Retrieve the floating-point dtype's precision
    float_precision_val = (
        np.finfo(arr.dtype).precision  # pylint: disable=no-member
        if np.issubdtype(arr.dtype, np.floating)
        else precision_val
    )
    precision_val = coalesce(precision_val, float_precision_val)
    # Default precision if still None
    precision_val = coalesce(precision_val, default_precision)

    with np.printoptions(precision=precision_val, suppress=False, threshold=np.inf):
        print(arr)


def show_data(X: np.ndarray, y: np.ndarray, precision_val: None | int = None) -> None:
    """Print input/output arrays, shapes and per-feature summary statistics.

    Args:
        X: Input data array.
        y: Output data array.
        precision_val: Number of decimal places to display for floating-point values.
            If `None`, the array's dtype precision is used for floating-point arrays,
            and the default precision is used for other dtypes.

    Returns:
        None. Results are written to standard output.
    """

    print(f"\nLoaded input data shape:  {X.shape}")
    print(f"Loaded output data shape: {y.shape}")

    # Print the arrays, up to a maximum of 10 rows each
    max_rows = 10
    _print_array_with_limit(
        X, "Input data", max_rows=max_rows, precision_val=precision_val
    )
    _print_array_with_limit(
        y, "Output data", max_rows=max_rows, precision_val=precision_val
    )

    show_visual_sep(nl_before=True, nl_after=False)
    print("Summary statistics for input and output data")
    show_visual_sep(nl_before=False, nl_after=False)
    print(f"Number of observations = {X.shape[0]}")
    print("\nInput data statistics by dimension:")
    print(
        f"{'Dimension':<12}{'Min':>12}{'Max':>12}"
        f"{'Mean':>12}{'Median':>12}{'Std dev':>12}"
    )
    for dimension in range(X.shape[1]):
        values = X[:, dimension]
        print(
            f"{dimension + 1:<12}"
            f"{np.min(values):>12.4g}"
            f"{np.max(values):>12.4g}"
            f"{np.mean(values):>12.4g}"
            f"{np.median(values):>12.4g}"
            f"{np.std(values):>12.4g}"
        )

    print("\nOutput data statistics:")
    print(f"Min:     {np.min(y):.4g}")
    print(f"Max:     {np.max(y):.4g}")
    print(f"Mean:    {np.mean(y):.4g}")
    print(f"Median:  {np.median(y):.4g}")
    print(f"Std dev: {np.std(y):.4g}")
    show_visual_sep(nl_before=False, nl_after=True)


def main() -> None:
    """Demonstrate loading and summarising  of data."""

    X, y = load_data("function_1")
    show_data(X, y, precision_val=6)


if __name__ == "__main__":
    main()
