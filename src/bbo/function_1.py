"""Bayesian Optimisation for Function 1"""

from bbo.bo_data import load_data, show_data


def main():
    """
    Main function to model Function 1.
    """

    subdir = "function_1"

    X, y = load_data(subdir)

    show_data(X, y, precision_val=6)


if __name__ == "__main__":
    main()
