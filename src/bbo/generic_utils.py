"""Generic utility functions."""

from datetime import UTC, datetime


def coalesce[T](value: T | None, fallback: T) -> T:
    """Return a specified fallback only when the supplied value is None.

    Other false-like values, including `0`, `False`, and empty strings,
    are returned unchanged.

    Args:
        value: Candidate value to check.
        fallback: Value to use when `value` is `None`.

    Raises:
        TypeError: If `fallback` is `None`.

    Returns:
        `value` if it is not `None`; otherwise, `fallback`.
    """
    if fallback is None:
        raise TypeError("fallback cannot be None")
    return fallback if value is None else value


def show_visual_sep(
    length: int = 80,
    char: str = "-",
    nl_before: bool = True,
    nl_after: bool = True,
) -> None:
    """Print a visual separator to the console.

    Args:
        length: Number of characters in the separator line.
        char: Character used to draw the separator.
        nl_before: Print a newline before the separator.
        nl_after: Print a newline after the separator.

    Returns:
        None. A separator is printed to the console.
    """
    prefix = "\n" if nl_before else ""
    suffix = "\n" if nl_after else ""
    print(f"{prefix}{char * length}{suffix}")


def get_current_timestamp() -> str:
    """Get the current UTC timestamp with seconds precision.

    Returns:
        str: The current UTC timestamp (timezone-aware) in ISO 8601 format with seconds
        precision.
    """

    timestamp = datetime.now(UTC).isoformat(timespec="seconds")

    return timestamp


def main():
    """Example usage of some utility functions."""

    print("Coalesce example:", coalesce(None, "fallback"))

    print("\nVisual separator:")
    show_visual_sep(length=40, char="*", nl_before=False, nl_after=True)

    print("Current timestamp:", get_current_timestamp())


if __name__ == "__main__":
    main()
