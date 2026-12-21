
"""Unit tests for SetupComputation data contracts."""

from uuid import uuid4

import pytest
from pydantic import ValidationError

from setup_service.schemas import (
    MAX_VECTOR_LENGTH,
    ComputationRequest,
    ComputationResponse,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
)


# ============================================================
# ComputationRequest Tests
# ============================================================


@pytest.mark.parametrize(
    "operation",
    ["add", "multiply", "dot"],
)
def test_valid_computation_request(operation):
    """All supported operations should be accepted."""
    request = ComputationRequest(
        operation=operation,
        vector_a=[1, 2, 3],
        vector_b=[4, 5, 6],
    )

    assert request.operation == operation
    assert request.vector_a == [1.0, 2.0, 3.0]
    assert request.vector_b == [4.0, 5.0, 6.0]
    assert request.vector_length == 3


@pytest.mark.parametrize(
    "length",
    [1, MAX_VECTOR_LENGTH],
)
def test_valid_vector_length_boundaries(length):
    """Minimum and maximum vector lengths are valid."""
    request = ComputationRequest(
        operation="add",
        vector_a=[1.0] * length,
        vector_b=[2.0] * length,
    )

    assert request.vector_length == length


@pytest.mark.parametrize(
    "length",
    [0, MAX_VECTOR_LENGTH + 1],
)
def test_invalid_vector_length_boundaries(length):
    """Empty and oversized vectors must be rejected."""
    with pytest.raises(ValidationError):
        ComputationRequest(
            operation="add",
            vector_a=[1.0] * length,
            vector_b=[2.0] * length,
        )


def test_mismatched_vector_lengths():
    """Both vectors must have the same length."""
    with pytest.raises(
        ValidationError,
        match="Vector A and Vector B must have the same length",
    ):
        ComputationRequest(
            operation="add",
            vector_a=[1, 2, 3],
            vector_b=[4, 5],
        )


def test_unsupported_operation():
    """Unsupported operations must be rejected."""
    with pytest.raises(ValidationError):
        ComputationRequest(
            operation="divide",
            vector_a=[1, 2, 3],
            vector_b=[4, 5, 6],
        )


@pytest.mark.parametrize(
    "field",
    ["vector_a", "vector_b"],
)
@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
    ids=["nan", "positive_inf", "negative_inf"],
)
def test_non_finite_vector_values(field, value):
    """Both vectors must contain only finite numbers."""
    payload = {
        "operation": "add",
        "vector_a": [1.0, 2.0, 3.0],
        "vector_b": [4.0, 5.0, 6.0],
    }

    payload[field][0] = value

    with pytest.raises(ValidationError):
        ComputationRequest(**payload)


# ============================================================
# ComputationResponse Tests
# ============================================================


@pytest.fixture
def valid_response_payload():
    """Provide a fresh valid response for each test."""
    job_id = uuid4()

    return {
        "job_id": job_id,
        "status": "COMPLETED",
        "operation": "add",
        "result": [5.0, 7.0, 9.0],
        "result_file": f"results/{job_id}.json",
        "attempts": 1,
        "cleanup_success": True,
    }


@pytest.mark.parametrize(
    ("operation", "result"),
    [
        ("add", [5.0, 7.0, 9.0]),
        ("multiply", [4.0, 10.0, 18.0]),
        ("dot", 32.0),
    ],
)
def test_valid_computation_response(
    valid_response_payload,
    operation,
    result,
):
    """Each operation must accept its expected result type."""
    valid_response_payload["operation"] = operation
    valid_response_payload["result"] = result

    response = ComputationResponse(
        **valid_response_payload
    )

    assert response.status == "COMPLETED"
    assert response.operation == operation
    assert response.result == result
    assert response.attempts == 1
    assert response.cleanup_success is True

    if operation == "dot":
        assert isinstance(response.result, float)
    else:
        assert isinstance(response.result, list)

    serialized = response.model_dump(mode="json")

    assert serialized["job_id"] == str(response.job_id)
    assert serialized["result"] == result


@pytest.mark.parametrize(
    ("operation", "result"),
    [
        ("add", 5.0),
        ("multiply", 4.0),
        ("dot", [32.0]),
    ],
)
def test_invalid_computation_result_type(
    valid_response_payload,
    operation,
    result,
):
    """Reject scalar/vector result type mismatches."""
    valid_response_payload["operation"] = operation
    valid_response_payload["result"] = result

    with pytest.raises(ValidationError):
        ComputationResponse(
            **valid_response_payload
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("attempts", 0),
        ("result_file", ""),
        ("status", "FAILED"),
    ],
)
def test_invalid_computation_response_fields(
    valid_response_payload,
    field,
    value,
):
    """Reject invalid response metadata."""
    valid_response_payload[field] = value

    with pytest.raises(ValidationError):
        ComputationResponse(
            **valid_response_payload
        )


@pytest.mark.parametrize(
    ("operation", "result"),
    [
        ("add", [float("inf")]),
        ("dot", float("nan")),
    ],
)
def test_non_finite_computation_result(
    valid_response_payload,
    operation,
    result,
):
    """Computation results must contain finite numbers."""
    valid_response_payload["operation"] = operation
    valid_response_payload["result"] = result

    with pytest.raises(ValidationError):
        ComputationResponse(
            **valid_response_payload
        )


# ============================================================
# ErrorResponse Tests
# ============================================================


def test_error_response_serialization():
    """Verify the standard nested error contract."""
    response = ErrorResponse(
        error=ErrorDetail(
            code="NO_PROCESSOR_AVAILABLE",
            message="No processor is currently available.",
            retryable=True,
        )
    )

    assert response.model_dump(mode="json") == {
        "error": {
            "code": "NO_PROCESSOR_AVAILABLE",
            "message": "No processor is currently available.",
            "retryable": True,
        }
    }


# ============================================================
# HealthResponse Tests
# ============================================================


def test_health_response_defaults():
    """Verify the default SetupComputation health contract."""
    response = HealthResponse()

    assert response.model_dump(mode="json") == {
        "service": "SetupComputation",
        "status": "UP",
    }
