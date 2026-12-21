
"""Unit tests for the VectorProcService HTTP client."""

import json
from unittest.mock import patch
from uuid import uuid4

import pytest
import requests

from setup_service.service_client import (
    ServiceClientError,
    VectorServiceClient,
)


BASE_URL = "http://vector-service.test:8001"
TIMEOUT = (2.0, 5.0)


# ============================================================
# Test Helpers and Fixtures
# ============================================================


def make_response(status_code, payload=None, raw_body=None):
    """Build a real requests.Response without network access."""
    response = requests.Response()
    response.status_code = status_code
    response.encoding = "utf-8"
    response.headers["Content-Type"] = "application/json"

    if raw_body is not None:
        response._content = raw_body
    elif status_code == 204:
        response._content = b""
    else:
        response._content = json.dumps(payload).encode("utf-8")

    return response


@pytest.fixture
def client_and_session():
    """Replace requests.Session with an isolated mock."""
    with patch(
        "setup_service.service_client.requests.Session"
    ) as session_factory:

        session = session_factory.return_value

        with VectorServiceClient(
            base_url=BASE_URL,
            timeout=TIMEOUT,
        ) as client:
            yield client, session


def assert_http_request(
    session,
    method,
    path,
    json_body=None,
):
    """Verify the outgoing HTTP request contract."""
    session.request.assert_called_once_with(
        method=method,
        url=f"{BASE_URL}{path}",
        json=json_body,
        timeout=TIMEOUT,
        allow_redirects=False,
    )


# ============================================================
# Successful HTTP Operation Tests
# ============================================================


def test_health(client_and_session):
    client, session = client_and_session

    session.request.return_value = make_response(
        200,
        {
            "service": "VectorProcService",
            "status": "UP",
        },
    )

    result = client.health()

    assert result.service == "VectorProcService"
    assert result.status == "UP"

    assert_http_request(
        session,
        "GET",
        "/health",
    )


def test_check_availability(client_and_session):
    client, session = client_and_session

    session.request.return_value = make_response(
        200,
        {
            "available": True,
            "total_processors": 2,
            "available_processors": 2,
        },
    )

    result = client.check_availability()

    assert result.available is True
    assert result.total_processors == 2
    assert result.available_processors == 2

    assert_http_request(
        session,
        "GET",
        "/availability",
    )


@pytest.mark.parametrize("status_code", [200, 201])
def test_allocate(client_and_session, status_code):
    client, session = client_and_session
    job_id = uuid4()

    session.request.return_value = make_response(
        status_code,
        {
            "job_id": str(job_id),
            "processor_id": 1,
            "status": "ALLOCATED",
        },
    )

    result = client.allocate(
        job_id=job_id,
        operation="add",
        vector_length=3,
    )

    assert result.job_id == job_id
    assert result.processor_id == 1
    assert result.status == "ALLOCATED"

    assert_http_request(
        session,
        "POST",
        "/jobs",
        {
            "job_id": str(job_id),
            "operation": "add",
            "vector_length": 3,
        },
    )


def test_initialize(client_and_session):
    client, session = client_and_session
    job_id = uuid4()

    vector_a = [1.0, 2.0, 3.0]
    vector_b = [4.0, 5.0, 6.0]

    session.request.return_value = make_response(
        200,
        {
            "job_id": str(job_id),
            "status": "INITIALIZED",
            "vector_length": 3,
        },
    )

    result = client.initialize(
        job_id=job_id,
        vector_a=vector_a,
        vector_b=vector_b,
    )

    assert result.job_id == job_id
    assert result.status == "INITIALIZED"
    assert result.vector_length == 3

    assert_http_request(
        session,
        "PUT",
        f"/jobs/{job_id}/data",
        {
            "vector_a": vector_a,
            "vector_b": vector_b,
        },
    )


def test_compute(client_and_session):
    client, session = client_and_session
    job_id = uuid4()

    session.request.return_value = make_response(
        200,
        {
            "job_id": str(job_id),
            "status": "COMPLETED",
        },
    )

    result = client.compute(job_id)

    assert result.job_id == job_id
    assert result.status == "COMPLETED"

    assert_http_request(
        session,
        "POST",
        f"/jobs/{job_id}/compute",
    )


@pytest.mark.parametrize(
    ("operation", "expected_result"),
    [
        ("add", [5.0, 7.0, 9.0]),
        ("dot", 32.0),
    ],
)
def test_get_result(
    client_and_session,
    operation,
    expected_result,
):
    client, session = client_and_session
    job_id = uuid4()

    session.request.return_value = make_response(
        200,
        {
            "job_id": str(job_id),
            "status": "COMPLETED",
            "operation": operation,
            "result": expected_result,
        },
    )

    result = client.get_result(job_id)

    assert result.job_id == job_id
    assert result.status == "COMPLETED"
    assert result.operation == operation
    assert result.result == expected_result

    assert_http_request(
        session,
        "GET",
        f"/jobs/{job_id}/result",
    )


def test_get_job_status(client_and_session):
    client, session = client_and_session
    job_id = uuid4()

    session.request.return_value = make_response(
        200,
        {
            "job_id": str(job_id),
            "processor_id": 1,
            "status": "RUNNING",
            "operation": "multiply",
        },
    )

    result = client.get_job_status(job_id)

    assert result.job_id == job_id
    assert result.processor_id == 1
    assert result.status == "RUNNING"
    assert result.operation == "multiply"

    assert_http_request(
        session,
        "GET",
        f"/jobs/{job_id}",
    )


def test_cleanup_no_content(client_and_session):
    client, session = client_and_session
    job_id = uuid4()

    session.request.return_value = make_response(204)

    result = client.cleanup(job_id)

    assert result is None

    assert_http_request(
        session,
        "DELETE",
        f"/jobs/{job_id}",
    )


# ============================================================
# Network Error Mapping Tests
# ============================================================


@pytest.mark.parametrize(
    (
        "exception_type",
        "expected_code",
        "expected_status",
        "expected_retryable",
    ),
    [
        (
            requests.exceptions.ConnectionError,
            "SERVICE_UNAVAILABLE",
            503,
            True,
        ),
        (
            requests.exceptions.ConnectTimeout,
            "UPSTREAM_TIMEOUT",
            504,
            True,
        ),
        (
            requests.exceptions.ReadTimeout,
            "UPSTREAM_TIMEOUT",
            504,
            True,
        ),
        (
            requests.exceptions.RequestException,
            "UPSTREAM_SERVICE_ERROR",
            502,
            False,
        ),
    ],
)
def test_network_error_mapping(
    client_and_session,
    exception_type,
    expected_code,
    expected_status,
    expected_retryable,
):
    client, session = client_and_session

    session.request.side_effect = exception_type(
        "Simulated network failure"
    )

    with pytest.raises(ServiceClientError) as exc_info:
        client.check_availability()

    error = exc_info.value

    assert error.code == expected_code
    assert error.status_code == expected_status
    assert error.retryable is expected_retryable
    assert error.upstream_status is None

    # The workflow, not the client, owns retry decisions.
    assert session.request.call_count == 1


# ============================================================
# Provider Error Mapping Tests
# ============================================================


@pytest.mark.parametrize(
    ("status_code", "code", "message", "retryable"),
    [
        (
            503,
            "NO_PROCESSOR_AVAILABLE",
            "No processor is currently available.",
            True,
        ),
        (
            500,
            "COMPUTATION_FAILED",
            "Numerical overflow or invalid computation.",
            False,
        ),
    ],
)
def test_structured_provider_error(
    client_and_session,
    status_code,
    code,
    message,
    retryable,
):
    client, session = client_and_session
    job_id = uuid4()

    session.request.return_value = make_response(
        status_code,
        {
            "error": {
                "code": code,
                "message": message,
                "retryable": retryable,
            }
        },
    )

    with pytest.raises(ServiceClientError) as exc_info:
        if status_code == 503:
            client.allocate(job_id, "add", 3)
        else:
            client.compute(job_id)

    error = exc_info.value

    assert error.code == code
    assert error.message == message
    assert error.status_code == status_code
    assert error.upstream_status == status_code
    assert error.retryable is retryable
    assert session.request.call_count == 1


# ============================================================
# Response Contract Validation Tests
# ============================================================


def assert_contract_error(error):
    """Verify the standard invalid upstream response error."""
    assert error.code == "UPSTREAM_SERVICE_ERROR"
    assert error.status_code == 502
    assert error.retryable is False


def test_invalid_json_response(client_and_session):
    client, session = client_and_session

    session.request.return_value = make_response(
        200,
        raw_body=b"not valid JSON",
    )

    with pytest.raises(ServiceClientError) as exc_info:
        client.check_availability()

    assert_contract_error(exc_info.value)


def test_non_object_json_response(client_and_session):
    client, session = client_and_session

    session.request.return_value = make_response(
        200,
        [1, 2, 3],
    )

    with pytest.raises(ServiceClientError) as exc_info:
        client.check_availability()

    assert_contract_error(exc_info.value)


@pytest.mark.parametrize(
    "payload",
    [
        {
            "available": True,
            "total_processors": 2,
            "available_processors": 3,
        },
        {
            "available": False,
            "total_processors": 2,
            "available_processors": 1,
        },
    ],
    ids=[
        "capacity_exceeded",
        "inconsistent_availability",
    ],
)
def test_invalid_availability_schema(
    client_and_session,
    payload,
):
    client, session = client_and_session

    session.request.return_value = make_response(
        200,
        payload,
    )

    with pytest.raises(ServiceClientError) as exc_info:
        client.check_availability()

    assert_contract_error(exc_info.value)


def test_job_id_mismatch(client_and_session):
    client, session = client_and_session

    expected_job_id = uuid4()
    unexpected_job_id = uuid4()

    session.request.return_value = make_response(
        201,
        {
            "job_id": str(unexpected_job_id),
            "processor_id": 1,
            "status": "ALLOCATED",
        },
    )

    with pytest.raises(ServiceClientError) as exc_info:
        client.allocate(
            expected_job_id,
            "add",
            3,
        )

    assert_contract_error(exc_info.value)


def test_initialized_vector_length_mismatch(
    client_and_session,
):
    client, session = client_and_session
    job_id = uuid4()

    session.request.return_value = make_response(
        200,
        {
            "job_id": str(job_id),
            "status": "INITIALIZED",
            "vector_length": 2,
        },
    )

    with pytest.raises(ServiceClientError) as exc_info:
        client.initialize(
            job_id,
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        )

    assert_contract_error(exc_info.value)


def test_invalid_computation_status(client_and_session):
    client, session = client_and_session
    job_id = uuid4()

    session.request.return_value = make_response(
        200,
        {
            "job_id": str(job_id),
            "status": "RUNNING",
        },
    )

    with pytest.raises(ServiceClientError) as exc_info:
        client.compute(job_id)

    assert_contract_error(exc_info.value)


def test_malformed_provider_error(client_and_session):
    client, session = client_and_session

    session.request.return_value = make_response(
        503,
        {
            "detail": "Service unavailable",
        },
    )

    with pytest.raises(ServiceClientError) as exc_info:
        client.check_availability()

    assert_contract_error(exc_info.value)


# ============================================================
# Session Lifecycle Tests
# ============================================================


def test_session_closed_by_context_manager():
    with patch(
        "setup_service.service_client.requests.Session"
    ) as session_factory:

        session = session_factory.return_value

        with VectorServiceClient(
            base_url=BASE_URL,
            timeout=TIMEOUT,
        ) as client:
            assert isinstance(
                client,
                VectorServiceClient,
            )

            session.close.assert_not_called()

        session_factory.assert_called_once()
        session.close.assert_called_once()
        session.request.assert_not_called()
