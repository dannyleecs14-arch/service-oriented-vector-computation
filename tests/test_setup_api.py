
"""API contract tests for the SetupComputation service."""

from unittest.mock import Mock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from setup_service.main import create_app
from setup_service.schemas import (
    ComputationRequest,
    ComputationResponse,
)
from setup_service.workflow import (
    ComputationWorkflow,
    WorkflowError,
)


JOB_ID = UUID("12345678-1234-5678-1234-567812345678")


def make_request(operation="add"):
    """Create a valid computation request payload."""
    return {
        "operation": operation,
        "vector_a": [1.0, 2.0, 3.0],
        "vector_b": [4.0, 5.0, 6.0],
    }


@pytest.fixture
def api_context(tmp_path):
    """Create an isolated application and mocked workflow."""
    result_dir = tmp_path / "results"

    app = create_app(
        provider_url="http://127.0.0.1:8001",
        result_dir=result_dir,
    )

    mock_workflow = Mock(spec=ComputationWorkflow)

    dependency = app.state.workflow_dependency

    app.dependency_overrides[dependency] = (
        lambda: mock_workflow
    )

    try:
        with TestClient(app) as client:
            yield client, mock_workflow, result_dir
    finally:
        app.dependency_overrides.pop(dependency, None)


def test_health(api_context):
    client, workflow, _ = api_context

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "service": "SetupComputation",
        "status": "UP",
    }

    workflow.execute.assert_not_called()


@pytest.mark.parametrize(
    "operation, expected_result",
    [
        ("add", [5.0, 7.0, 9.0]),
        ("multiply", [4.0, 10.0, 18.0]),
        ("dot", 32.0),
    ],
)
def test_successful_computation(
    api_context,
    operation,
    expected_result,
):
    client, workflow, result_dir = api_context

    result_file = (
        result_dir / f"{JOB_ID}.json"
    ).as_posix()

    workflow.execute.return_value = ComputationResponse(
        job_id=JOB_ID,
        operation=operation,
        result=expected_result,
        result_file=result_file,
        attempts=1,
        cleanup_success=True,
    )

    payload = make_request(operation)

    response = client.post(
        "/computations",
        json=payload,
    )

    assert response.status_code == 200

    assert response.json() == {
        "job_id": str(JOB_ID),
        "status": "COMPLETED",
        "operation": operation,
        "result": expected_result,
        "result_file": result_file,
        "attempts": 1,
        "cleanup_success": True,
    }

    workflow.execute.assert_called_once_with(
        ComputationRequest(**payload)
    )


@pytest.mark.parametrize(
    "payload",
    [
        {
            **make_request(),
            "operation": "divide",
        },
        {
            **make_request(),
            "vector_b": [4.0, 5.0],
        },
        {
            **make_request(),
            "vector_a": [],
            "vector_b": [],
        },
        {
            "operation": "add",
            "vector_a": [1.0, 2.0, 3.0],
        },
        {
            **make_request(),
            "unexpected_field": True,
        },
        {
            **make_request(),
            "vector_a": ["invalid", 2.0, 3.0],
        },
    ],
    ids=[
        "unsupported_operation",
        "mismatched_vector_lengths",
        "empty_vectors",
        "missing_vector_b",
        "extra_field",
        "invalid_vector_value",
    ],
)
def test_request_validation(api_context, payload):
    client, workflow, _ = api_context

    response = client.post(
        "/computations",
        json=payload,
    )

    assert response.status_code == 422

    body = response.json()

    assert set(body) == {"error"}
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert body["error"]["retryable"] is False
    assert isinstance(body["error"]["message"], str)
    assert body["error"]["message"]

    assert "Retry-After" not in response.headers

    workflow.execute.assert_not_called()


@pytest.mark.parametrize(
    "status_code, error_code, retryable",
    [
        (500, "COMPUTATION_FAILED", False),
        (500, "RESULT_STORAGE_FAILED", False),
        (500, "INTERNAL_ERROR", False),
        (502, "UPSTREAM_SERVICE_ERROR", False),
        (503, "NO_PROCESSOR_AVAILABLE", True),
        (503, "SERVICE_UNAVAILABLE", True),
        (504, "UPSTREAM_TIMEOUT", True),
        (504, "COMPUTATION_OUTCOME_UNKNOWN", False),
    ],
)
def test_workflow_error_mapping(
    api_context,
    status_code,
    error_code,
    retryable,
):
    client, workflow, _ = api_context

    message = f"Simulated workflow error: {error_code}"

    workflow.execute.side_effect = WorkflowError(
        code=error_code,
        message=message,
        status_code=status_code,
        retryable=retryable,
        attempts=3,
        job_id=JOB_ID,
        cleanup_success=True,
    )

    response = client.post(
        "/computations",
        json=make_request(),
    )

    assert response.status_code == status_code

    assert response.json() == {
        "error": {
            "code": error_code,
            "message": message,
            "retryable": retryable,
        }
    }

    if status_code == 503 and retryable:
        assert response.headers["Retry-After"] == "1"
    else:
        assert "Retry-After" not in response.headers

    workflow.execute.assert_called_once()


def test_non_retryable_503_has_no_retry_after(api_context):
    client, workflow, _ = api_context

    workflow.execute.side_effect = WorkflowError(
        code="SERVICE_UNAVAILABLE",
        message="Safe restart cannot be guaranteed.",
        status_code=503,
        retryable=False,
        attempts=1,
        job_id=JOB_ID,
        cleanup_success=False,
    )

    response = client.post(
        "/computations",
        json=make_request(),
    )

    assert response.status_code == 503
    assert response.json()["error"]["retryable"] is False
    assert "Retry-After" not in response.headers

    workflow.execute.assert_called_once()


def test_cleanup_failure_after_success(api_context):
    client, workflow, result_dir = api_context

    result_file = (
        result_dir / f"{JOB_ID}.json"
    ).as_posix()

    workflow.execute.return_value = ComputationResponse(
        job_id=JOB_ID,
        operation="add",
        result=[5.0, 7.0, 9.0],
        result_file=result_file,
        attempts=1,
        cleanup_success=False,
    )

    response = client.post(
        "/computations",
        json=make_request(),
    )

    assert response.status_code == 200

    body = response.json()

    assert body["status"] == "COMPLETED"
    assert body["result"] == [5.0, 7.0, 9.0]
    assert body["result_file"] == result_file
    assert body["cleanup_success"] is False

    workflow.execute.assert_called_once()


def test_openapi_contract(api_context):
    client, workflow, _ = api_context

    response = client.get("/openapi.json")

    assert response.status_code == 200

    document = response.json()

    assert document["info"]["title"] == "SetupComputation"
    assert document["info"]["version"] == "1.0.0"

    paths = document["paths"]

    assert set(paths) == {
        "/health",
        "/computations",
    }

    assert "get" in paths["/health"]
    assert "post" in paths["/computations"]

    computation = paths["/computations"]["post"]

    assert computation["requestBody"]["required"] is True

    expected_statuses = {
        "200",
        "422",
        "500",
        "502",
        "503",
        "504",
    }

    assert expected_statuses.issubset(
        computation["responses"]
    )

    schemas = document["components"]["schemas"]

    expected_schemas = {
        "ComputationRequest",
        "ComputationResponse",
        "ErrorDetail",
        "ErrorResponse",
        "HealthResponse",
    }

    assert expected_schemas.issubset(schemas)

    workflow.execute.assert_not_called()
