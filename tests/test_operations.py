
import pytest

from vector_service.operations import (
    ComputationError,
    compute,
)


def test_add():

    result = compute(
        "add",
        [1, 2, 3],
        [4, 5, 6],
    )

    assert result == [5.0, 7.0, 9.0]
    assert isinstance(result, list)
    assert all(isinstance(x, float) for x in result)


def test_multiply():

    result = compute(
        "multiply",
        [1, 2, 3],
        [4, 5, 6],
    )

    assert result == [4.0, 10.0, 18.0]


def test_dot():

    result = compute(
        "dot",
        [1, 2, 3],
        [4, 5, 6],
    )

    assert result == 32.0
    assert isinstance(result, float)


def test_decimal_values():

    result = compute(
        "add",
        [0.1, 0.2],
        [0.2, 0.3],
    )

    assert result == pytest.approx([0.3, 0.5])


def test_negative_values():

    result = compute(
        "multiply",
        [-1, 2, -3],
        [4, -5, -6],
    )

    assert result == [-4.0, -10.0, 18.0]


def test_single_element():

    result = compute(
        "dot",
        [2],
        [3],
    )

    assert result == 6.0


def test_empty_vectors():

    with pytest.raises(ComputationError):
        compute("add", [], [])


def test_mismatched_lengths():

    with pytest.raises(ComputationError):
        compute("add", [1, 2, 3], [4])


def test_invalid_dimensions():

    with pytest.raises(ComputationError):
        compute("add", [[1, 2]], [[3, 4]])


def test_unsupported_operation():

    with pytest.raises(ComputationError):
        compute("divide", [1, 2], [3, 4])


def test_non_finite_input():

    with pytest.raises(ComputationError):
        compute("add", [float("inf")], [1])


def test_multiply_overflow():

    with pytest.raises(ComputationError):
        compute("multiply", [1e308], [1e308])


def test_dot_overflow():

    with pytest.raises(ComputationError):
        compute("dot", [1e308], [1e308])
