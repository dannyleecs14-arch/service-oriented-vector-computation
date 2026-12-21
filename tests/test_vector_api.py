
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from vector_service.main import create_app


@pytest.fixture
def client():

    with TestClient(
        create_app(processor_count=2)
    ) as test_client:

        yield test_client


def make_job(operation="add", vector_length=3):

    return {
        "job_id": str(uuid4()),
        "operation": operation,
        "vector_length": vector_length,
    }


def initialize_job(client, job_id):

    return client.put(
        f"/jobs/{job_id}/data",
        json={
            "vector_a": [1, 2, 3],
            "vector_b": [4, 5, 6],
        },
    )


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "service": "VectorProcService",
        "status": "UP",
    }


def test_availability(client):

    response = client.get("/availability")

    assert response.status_code == 200

    assert response.json() == {
        "available": True,
        "total_processors": 2,
        "available_processors": 2,
    }


@pytest.mark.parametrize(
    "operation, expected",
    [
        ("add", [5.0, 7.0, 9.0]),
        ("multiply", [4.0, 10.0, 18.0]),
        ("dot", 32.0),
    ],
)
def test_complete_workflow(client, operation, expected):

    request = make_job(operation)
    job_id = request["job_id"]

    response = client.post("/jobs", json=request)

    assert response.status_code == 201
    assert response.json()["status"] == "ALLOCATED"

    response = initialize_job(client, job_id)

    assert response.status_code == 200
    assert response.json()["status"] == "INITIALIZED"

    response = client.post(f"/jobs/{job_id}/compute")

    assert response.status_code == 200
    assert response.json()["status"] == "COMPLETED"

    response = client.get(f"/jobs/{job_id}/result")

    assert response.status_code == 200
    assert response.json()["result"] == expected

    response = client.get(f"/jobs/{job_id}")

    assert response.status_code == 200
    assert response.json()["status"] == "COMPLETED"

    response = client.get("/availability")

    assert response.json()["available_processors"] == 2

    response = client.delete(f"/jobs/{job_id}")

    assert response.status_code == 204
    assert response.content == b""

    response = client.get(f"/jobs/{job_id}")

    assert response.status_code == 404


def test_duplicate_allocate(client):

    request = make_job()

    first = client.post("/jobs", json=request)
    second = client.post("/jobs", json=request)

    assert first.status_code == 201
    assert second.status_code == 200

    assert first.json() == second.json()

    response = client.get("/availability")

    assert response.json()["available_processors"] == 1


def test_no_processor_available(client):

    client.post("/jobs", json=make_job())
    client.post("/jobs", json=make_job())

    response = client.post("/jobs", json=make_job())

    assert response.status_code == 503

    error = response.json()["error"]

    assert error["code"] == "NO_PROCESSOR_AVAILABLE"
    assert error["retryable"] is True

    assert response.headers["Retry-After"] == "1"


def test_invalid_operation(client):

    response = client.post(
        "/jobs",
        json=make_job("divide"),
    )

    assert response.status_code == 422

    assert (
        response.json()["error"]["code"]
        == "VALIDATION_ERROR"
    )


def test_invalid_job_state(client):

    request = make_job()
    job_id = request["job_id"]

    client.post("/jobs", json=request)

    response = client.post(f"/jobs/{job_id}/compute")

    assert response.status_code == 409

    assert (
        response.json()["error"]["code"]
        == "INVALID_JOB_STATE"
    )


def test_invalid_vector_length(client):

    request = make_job()
    job_id = request["job_id"]

    client.post("/jobs", json=request)

    response = client.put(
        f"/jobs/{job_id}/data",
        json={
            "vector_a": [1, 2],
            "vector_b": [3, 4],
        },
    )

    assert response.status_code == 422

    assert (
        response.json()["error"]["code"]
        == "INVALID_VECTOR_DATA"
    )


def test_computation_failure(client):

    request = make_job("multiply", vector_length=1)
    job_id = request["job_id"]

    response = client.post("/jobs", json=request)

    assert response.status_code == 201

    response = client.put(
        f"/jobs/{job_id}/data",
        json={
            "vector_a": [1e308],
            "vector_b": [1e308],
        },
    )

    assert response.status_code == 200

    response = client.post(f"/jobs/{job_id}/compute")

    assert response.status_code == 500

    error = response.json()["error"]

    assert error["code"] == "COMPUTATION_FAILED"
    assert error["retryable"] is False

    response = client.get(f"/jobs/{job_id}")

    assert response.json()["status"] == "FAILED"

    response = client.get("/availability")

    assert response.json()["available_processors"] == 2


def test_duplicate_compute(client):

    request = make_job()
    job_id = request["job_id"]

    client.post("/jobs", json=request)
    initialize_job(client, job_id)

    first = client.post(f"/jobs/{job_id}/compute")
    second = client.post(f"/jobs/{job_id}/compute")

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json() == second.json()

    response = client.get(f"/jobs/{job_id}/result")

    assert response.json()["result"] == [5.0, 7.0, 9.0]


def test_cleanup_is_idempotent(client):

    request = make_job()
    job_id = request["job_id"]

    client.post("/jobs", json=request)

    first = client.delete(f"/jobs/{job_id}")
    second = client.delete(f"/jobs/{job_id}")

    assert first.status_code == 204
    assert second.status_code == 204

    response = client.get("/availability")

    assert response.json()["available_processors"] == 2


def test_job_not_found(client):

    response = client.get(f"/jobs/{uuid4()}")

    assert response.status_code == 404

    assert (
        response.json()["error"]["code"]
        == "JOB_NOT_FOUND"
    )


def test_openapi_contract(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    expected = [
        ("/availability", "get"),
        ("/jobs", "post"),
        ("/jobs/{job_id}/data", "put"),
        ("/jobs/{job_id}/compute", "post"),
        ("/jobs/{job_id}/result", "get"),
        ("/jobs/{job_id}", "delete"),
        ("/health", "get"),
        ("/jobs/{job_id}", "get"),
    ]

    for path, method in expected:
        assert path in paths
        assert method in paths[path]
