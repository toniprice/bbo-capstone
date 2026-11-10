"""Test data-related utilites."""

import numpy as np

from bbo.bo_data import load_data


def test_load_data():
    """The input data can be successfully loaded."""

    X, y = load_data("function_1")

    assert X.shape == (10, 2)
    assert y.shape == (10,)


def test_load_data_reads_function_1_initial_data():
    """load_data() reads initial data for function_1."""

    X, y = load_data("function_1")

    exp_x = np.array(
        [
            [0.31940389, 0.76295937],
            [0.57432921, 0.8798981],
            [0.73102363, 0.73299988],
            [0.84035342, 0.26473161],
            [0.65011406, 0.68152635],
            [0.41043714, 0.1475543],
            [0.31269116, 0.07872278],
            [0.68341817, 0.86105746],
            [0.08250725, 0.40348751],
            [0.88388983, 0.58225397],
        ]
    )
    exp_y = np.array(
        [
            1.32267704e-079,
            1.03307824e-046,
            7.71087511e-016,
            3.34177101e-124,
            -3.60606264e-003,
            -2.15924904e-054,
            -2.08909327e-091,
            2.53500115e-040,
            3.60677119e-081,
            6.22985647e-048,
        ]
    )

    # Check whether values differ by no more than the chosen relative and absolute
    # tolerances

    # exp_x is rounded to about eight decimal places, so use an absolute tolerance of
    # 5e-9 with no relative tolerance
    np.testing.assert_allclose(X[: len(exp_x)], exp_x, rtol=0, atol=5e-9)

    # Use a relative tolerance for exp_y because most values are very small
    np.testing.assert_allclose(y[: len(exp_y)], exp_y, rtol=1e-7, atol=0)
