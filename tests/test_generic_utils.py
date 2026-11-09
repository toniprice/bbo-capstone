"""Test generic utilites."""

from datetime import UTC, datetime

from bbo.generic_utils import coalesce, get_current_timestamp


def test_coalesce_with_none_fallback():
    """coalesce() raises an error when both value and fallback are None."""

    try:
        coalesce(None, None)
    except TypeError as error:
        assert str(error) == "fallback cannot be None"
    else:
        raise AssertionError("Expected TypeError was not raised")


def test_coalesce():
    """coalesce() sets the correct value."""

    assert coalesce(None, 42) == 42
    assert coalesce(0, 42) == 0
    assert coalesce(False, True) is False
    assert coalesce("", "default") == ""


def test_timestamp_format():
    """get_current_timestamp() returns a valid ISO 8601 timestamp."""

    timestamp_str = get_current_timestamp()
    timestamp = datetime.fromisoformat(timestamp_str)

    assert timestamp.tzinfo == UTC
