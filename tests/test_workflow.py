import json
from pathlib import Path
from unittest.mock import Mock, call

import pytest

from setup_service.schemas import ComputationRequest
from setup_service.service_client import (
    AllocateResponse,
    AvailabilityResponse,
    ComputeResponse,
    InitializeResponse,
    JobStatusResponse,
    ResultResponse,
    ServiceClientError,
    VectorServiceClient,
)
from setup_service.workflow import (
    ComputationWorkflow,
    RetryPolicy,
    WorkflowError,
)


@pytest.fixture
def request_data():
    return ComputationRequest(
        operation="add",
        vector_a=[1.0, 2.0, 3.0],
        vector_b=[4.0, 5.0, 6.0],
    )


@pytest.fixture
def retry_policy():
    return RetryPolicy(
        max_attempts=3,
        retry_delay=0,
        recovery_checks=3,
        recovery_delay=0,
        cleanup_attempts=2,
    )


@pytest.fixture
def client():
    """Create an isolated mock of VectorServiceClient."""

    mock = Mock(spec=VectorServiceClient)

    mock.check_availability.return_value = AvailabilityResponse(
        available=True,
        total_processors=2,
        available_processors=2,
    )

    mock.allocate.side_effect = (
        lambda job_id, operation, vector_length:
        AllocateResponse(
            job_id=job_id,
            processor_id=1,
            status="ALLOCATED",
        )
    )

    mock.initialize.side_effect = (
        lambda job_id, vector_a, vector_b:
        InitializeResponse(
            job_id=job_id,
            status="INITIALIZED",
            vector_length=len(vector_a),
        )
    )

    mock.compute.side_effect = (
        lambda job_id:
        ComputeResponse(
            job_id=job_id,
            status="COMPLETED",
        )
    )

    mock.get_result.side_effect = (
        lambda job_id:
        ResultResponse(
            job_id=job_id,
            status="COMPLETED",
            operation="add",
            result=[5.0, 7.0, 9.0],
        )
    )

    mock.cleanup.return_value = None

    return mock


@pytest.fixture
def workflow(client, tmp_path, retry_policy):
    return ComputationWorkflow(
        client=client,
        result_dir=tmp_path,
        retry_policy=retry_policy,
    )


def timeout_error():
    return ServiceClientError(
        code="UPSTREAM_TIMEOUT",
        message="Simulated upstream timeout.",
        status_code=504,
        retryable=True,
    )


def unavailable_error():
    return ServiceClientError(
        code="SERVICE_UNAVAILABLE",
        message="Simulated service unavailable.",
        status_code=503,
        retryable=True,
    )


def assert_no_result_files(tmp_path):
    assert list(tmp_path.glob("*.json")) == []
    assert list(tmp_path.glob("*.tmp")) == []


# W01: Successful workflow


@pytest.mark.parametrize(
    "operation, expected_result",
    [
        ("add", [5.0, 7.0, 9.0]),
        ("multiply", [4.0, 10.0, 18.0]),
        ("dot", 32.0),
    ],
)
def test_successful_workflow(
    workflow,
    client,
    tmp_path,
    operation,
    expected_result,
):
    request = ComputationRequest(
        operation=operation,
        vector_a=[1.0, 2.0, 3.0],
        vector_b=[4.0, 5.0, 6.0],
    )

    client.get_result.side_effect = (
        lambda job_id:
        ResultResponse(
            job_id=job_id,
            status="COMPLETED",
            operation=operation,
            result=expected_result,
        )
    )

    response = workflow.execute(request)

    assert response.status == "COMPLETED"
    assert response.operation == operation
    assert response.result == expected_result
    assert response.attempts == 1
    assert response.cleanup_success is True

    result_file = Path(response.result_file)

    assert result_file == tmp_path / f"{response.job_id}.json"
    assert result_file.is_file()

    stored = json.loads(
        result_file.read_text(encoding="utf-8")
    )

    assert stored["job_id"] == str(response.job_id)
    assert stored["status"] == "COMPLETED"
    assert stored["operation"] == operation
    assert stored["result"] == expected_result
    assert stored["attempts"] == 1
    assert stored["stored_at"]

    assert len(list(tmp_path.glob("*.json"))) == 1
    assert list(tmp_path.glob("*.tmp")) == []

    client.cleanup.assert_called_once_with(response.job_id)


# W02: Service invocation order


def test_service_invocation_order(
    workflow,
    client,
    request_data,
):
    def verify_storage_before_cleanup(job_id):
        result_file = (
            workflow.result_dir / f"{job_id}.json"
        )

        assert result_file.is_file()

    client.cleanup.side_effect = verify_storage_before_cleanup

    response = workflow.execute(request_data)
    job_id = response.job_id

    assert client.mock_calls == [
        call.check_availability(),
        call.allocate(
            job_id=job_id,
            operation="add",
            vector_length=3,
        ),
        call.initialize(
            job_id=job_id,
            vector_a=[1.0, 2.0, 3.0],
            vector_b=[4.0, 5.0, 6.0],
        ),
        call.compute(job_id),
        call.get_result(job_id),
        call.cleanup(job_id),
    ]


# W03: Processor unavailable


def test_processor_unavailable(
    workflow,
    client,
    request_data,
    tmp_path,
):
    client.check_availability.return_value = (
        AvailabilityResponse(
            available=False,
            total_processors=2,
            available_processors=0,
        )
    )

    with pytest.raises(WorkflowError) as exc_info:
        workflow.execute(request_data)

    error = exc_info.value

    assert error.code == "NO_PROCESSOR_AVAILABLE"
    assert error.status_code == 503
    assert error.retryable is True
    assert error.attempts == 3
    assert error.job_id is None

    assert client.check_availability.call_count == 3

    client.allocate.assert_not_called()
    client.compute.assert_not_called()
    client.cleanup.assert_not_called()

    assert_no_result_files(tmp_path)


# W04: Availability recovery


def test_availability_recovery(
    workflow,
    client,
    request_data,
):
    client.check_availability.side_effect = [
        AvailabilityResponse(
            available=False,
            total_processors=2,
            available_processors=0,
        ),
        AvailabilityResponse(
            available=True,
            total_processors=2,
            available_processors=1,
        ),
    ]

    response = workflow.execute(request_data)

    assert response.attempts == 2
    assert response.status == "COMPLETED"
    assert response.cleanup_success is True

    assert client.check_availability.call_count == 2
    assert client.allocate.call_count == 1
    assert client.compute.call_count == 1
    assert client.cleanup.call_count == 1


# W05: Data transfer failure and workflow restart


def test_data_transfer_restart(
    workflow,
    client,
    request_data,
    tmp_path,
):
    original_initialize = client.initialize.side_effect

    def initialize(job_id, vector_a, vector_b):
        if client.initialize.call_count == 1:
            raise timeout_error()

        return original_initialize(
            job_id,
            vector_a,
            vector_b,
        )

    client.initialize.side_effect = initialize

    response = workflow.execute(request_data)

    assert response.attempts == 2
    assert response.cleanup_success is True

    assert client.allocate.call_count == 2
    assert client.initialize.call_count == 2
    assert client.compute.call_count == 1
    assert client.cleanup.call_count == 2

    first_job = (
        client.allocate.call_args_list[0].kwargs["job_id"]
    )

    second_job = (
        client.allocate.call_args_list[1].kwargs["job_id"]
    )

    assert first_job != second_job
    assert response.job_id == second_job

    assert client.cleanup.call_args_list == [
        call(first_job),
        call(second_job),
    ]

    assert client.mock_calls.index(
        call.cleanup(first_job)
    ) < client.mock_calls.index(
        call.allocate(
            job_id=second_job,
            operation="add",
            vector_length=3,
        )
    )

    client.compute.assert_called_once_with(second_job)

    assert len(list(tmp_path.glob("*.json"))) == 1
    assert not (tmp_path / f"{first_job}.json").exists()


# W06: Allocation response recovery


def test_allocation_recovery(
    workflow,
    client,
    request_data,
):
    client.allocate.side_effect = timeout_error()

    client.get_job_status.side_effect = (
        lambda job_id:
        JobStatusResponse(
            job_id=job_id,
            processor_id=1,
            status="ALLOCATED",
            operation="add",
        )
    )

    response = workflow.execute(request_data)

    assert response.attempts == 1
    assert response.status == "COMPLETED"
    assert response.cleanup_success is True

    assert client.allocate.call_count == 1

    client.get_job_status.assert_called_once_with(
        response.job_id
    )

    client.compute.assert_called_once_with(
        response.job_id
    )


# W07: Computation completed before timeout


def test_completed_computation_recovery(
    workflow,
    client,
    request_data,
):
    client.compute.side_effect = timeout_error()

    client.get_job_status.side_effect = (
        lambda job_id:
        JobStatusResponse(
            job_id=job_id,
            processor_id=1,
            status="COMPLETED",
            operation="add",
        )
    )

    response = workflow.execute(request_data)

    assert response.status == "COMPLETED"
    assert response.attempts == 1
    assert response.cleanup_success is True

    assert client.allocate.call_count == 1

    client.compute.assert_called_once_with(
        response.job_id
    )

    client.get_job_status.assert_called_once_with(
        response.job_id
    )

    client.get_result.assert_called_once_with(
        response.job_id
    )


# W08: Retry computation using the same job


def test_retry_computation_on_same_job(
    workflow,
    client,
    request_data,
):
    original_compute = client.compute.side_effect

    def compute(job_id):
        if client.compute.call_count == 1:
            raise timeout_error()

        return original_compute(job_id)

    client.compute.side_effect = compute

    client.get_job_status.side_effect = (
        lambda job_id:
        JobStatusResponse(
            job_id=job_id,
            processor_id=1,
            status="INITIALIZED",
            operation="add",
        )
    )

    response = workflow.execute(request_data)

    assert response.status == "COMPLETED"
    assert response.attempts == 1
    assert response.cleanup_success is True

    assert client.allocate.call_count == 1

    assert client.compute.call_args_list == [
        call(response.job_id),
        call(response.job_id),
    ]


# W09: Unknown computation outcome


def test_unknown_computation_outcome(
    workflow,
    client,
    request_data,
    tmp_path,
):
    client.compute.side_effect = timeout_error()

    client.get_job_status.side_effect = (
        lambda job_id:
        JobStatusResponse(
            job_id=job_id,
            processor_id=1,
            status="RUNNING",
            operation="add",
        )
    )

    client.cleanup.side_effect = ServiceClientError(
        code="INVALID_JOB_STATE",
        message="Cannot delete a running job.",
        status_code=409,
        retryable=False,
    )

    with pytest.raises(WorkflowError) as exc_info:
        workflow.execute(request_data)

    error = exc_info.value

    assert error.code == "COMPUTATION_OUTCOME_UNKNOWN"
    assert error.status_code == 504
    assert error.retryable is False
    assert error.attempts == 1
    assert error.cleanup_success is False

    assert client.allocate.call_count == 1
    assert client.compute.call_count == 1
    assert client.get_job_status.call_count == 3
    assert client.cleanup.call_count == 1

    client.get_result.assert_not_called()

    assert_no_result_files(tmp_path)


# W10: Non-retryable computation failure


def test_computation_failure(
    workflow,
    client,
    request_data,
    tmp_path,
):
    client.compute.side_effect = ServiceClientError(
        code="COMPUTATION_FAILED",
        message="Simulated computation failure.",
        status_code=500,
        retryable=False,
    )

    with pytest.raises(WorkflowError) as exc_info:
        workflow.execute(request_data)

    error = exc_info.value

    assert error.code == "COMPUTATION_FAILED"
    assert error.status_code == 500
    assert error.attempts == 1
    assert error.retryable is False
    assert error.cleanup_success is True

    assert client.allocate.call_count == 1
    assert client.compute.call_count == 1

    client.get_result.assert_not_called()
    client.cleanup.assert_called_once_with(error.job_id)

    assert_no_result_files(tmp_path)


# W11: Result retrieval recovery


def test_result_retrieval_recovery(
    workflow,
    client,
    request_data,
):
    original_get_result = client.get_result.side_effect

    def get_result(job_id):
        if client.get_result.call_count == 1:
            raise timeout_error()

        return original_get_result(job_id)

    client.get_result.side_effect = get_result

    response = workflow.execute(request_data)

    assert response.status == "COMPLETED"
    assert response.attempts == 1
    assert response.cleanup_success is True

    assert client.allocate.call_count == 1
    assert client.compute.call_count == 1

    assert client.get_result.call_args_list == [
        call(response.job_id),
        call(response.job_id),
    ]


# W12: Result retrieval retry exhaustion


def test_result_retrieval_exhaustion(
    workflow,
    client,
    request_data,
    tmp_path,
):
    client.get_result.side_effect = timeout_error()

    with pytest.raises(WorkflowError) as exc_info:
        workflow.execute(request_data)

    error = exc_info.value

    assert error.code == "UPSTREAM_TIMEOUT"
    assert error.status_code == 504
    assert error.retryable is False
    assert error.attempts == 1
    assert error.cleanup_success is True

    assert client.allocate.call_count == 1
    assert client.compute.call_count == 1
    assert client.get_result.call_count == 3

    client.cleanup.assert_called_once_with(error.job_id)

    assert_no_result_files(tmp_path)


# W13: Result contract mismatch


@pytest.mark.parametrize(
    "operation, result",
    [
        ("multiply", [4.0, 10.0, 18.0]),
        ("add", [5.0, 7.0]),
    ],
    ids=[
        "operation_mismatch",
        "vector_length_mismatch",
    ],
)
def test_result_contract_mismatch(
    workflow,
    client,
    request_data,
    tmp_path,
    operation,
    result,
):
    client.get_result.side_effect = (
        lambda job_id:
        ResultResponse(
            job_id=job_id,
            status="COMPLETED",
            operation=operation,
            result=result,
        )
    )

    with pytest.raises(WorkflowError) as exc_info:
        workflow.execute(request_data)

    error = exc_info.value

    assert error.code == "UPSTREAM_SERVICE_ERROR"
    assert error.status_code == 502
    assert error.retryable is False
    assert error.attempts == 1
    assert error.cleanup_success is True

    assert client.allocate.call_count == 1
    assert client.compute.call_count == 1

    client.cleanup.assert_called_once_with(error.job_id)

    assert_no_result_files(tmp_path)


# W14: Result storage failure


def test_result_storage_failure(
    client,
    request_data,
    tmp_path,
    retry_policy,
):
    invalid_directory = tmp_path / "not_a_directory"

    invalid_directory.write_text(
        "This is a file.",
        encoding="utf-8",
    )

    workflow = ComputationWorkflow(
        client=client,
        result_dir=invalid_directory,
        retry_policy=retry_policy,
    )

    with pytest.raises(WorkflowError) as exc_info:
        workflow.execute(request_data)

    error = exc_info.value

    assert error.code == "RESULT_STORAGE_FAILED"
    assert error.status_code == 500
    assert error.retryable is False
    assert error.attempts == 1
    assert error.cleanup_success is True

    assert client.allocate.call_count == 1
    assert client.compute.call_count == 1

    client.cleanup.assert_called_once_with(error.job_id)

    assert invalid_directory.is_file()
    assert_no_result_files(tmp_path)


# W15: Cleanup failure after successful computation


def test_cleanup_failure_after_success(
    workflow,
    client,
    request_data,
    tmp_path,
):
    client.cleanup.side_effect = unavailable_error()

    response = workflow.execute(request_data)

    assert response.status == "COMPLETED"
    assert response.result == [5.0, 7.0, 9.0]
    assert response.attempts == 1
    assert response.cleanup_success is False

    assert Path(response.result_file).is_file()

    assert client.allocate.call_count == 1
    assert client.compute.call_count == 1

    assert client.cleanup.call_args_list == [
        call(response.job_id),
        call(response.job_id),
    ]

    assert len(list(tmp_path.glob("*.json"))) == 1
    assert list(tmp_path.glob("*.tmp")) == []


# W16: Prevent unsafe workflow restart


def test_unsafe_restart_prevention(
    workflow,
    client,
    request_data,
    tmp_path,
):
    client.initialize.side_effect = timeout_error()
    client.cleanup.side_effect = unavailable_error()

    with pytest.raises(WorkflowError) as exc_info:
        workflow.execute(request_data)

    error = exc_info.value

    assert error.code == "UPSTREAM_TIMEOUT"
    assert error.status_code == 504
    assert error.retryable is False
    assert error.attempts == 1
    assert error.cleanup_success is False

    assert client.check_availability.call_count == 1
    assert client.allocate.call_count == 1
    assert client.initialize.call_count == 1
    assert client.cleanup.call_count == 2

    client.compute.assert_not_called()
    client.get_result.assert_not_called()

    assert_no_result_files(tmp_path)