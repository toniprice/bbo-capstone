"""Test data-related utilites."""

from bbo.bo_data import load_data


def test_load_data():
    """The input data can be successfully loaded."""

    X, y = load_data("function_1")

    assert X.shape == (10, 2)
    assert y.shape == (10,)
