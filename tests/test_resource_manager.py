
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from vector_service.resource_manager import (
    ResourceError,
    ResourceManager,
)

from vector_service.schemas import (
    AllocateRequest,
    InitializeRequest,
    JobStatus,
)


def make_request(operation="add"):

    return AllocateRequest(
        job_id=uuid4(),
        operation=operation,
        vector_length=3,
    )


def make_data():

    return InitializeRequest(
        vector_a=[1, 2, 3],
        vector_b=[4, 5, 6],
    )


@pytest.fixture
def manager():

    return ResourceManager(processor_count=2)


def test_initial_availability(manager):

    result = manager.check_availability()

    assert result.available is True
    assert result.total_processors == 2
    assert result.available_processors == 2


def test_allocate_and_capacity(manager):

    manager.allocate(make_request())
    manager.allocate(make_request())

    result = manager.check_availability()

    assert result.available is False
    assert result.available_processors == 0

    with pytest.raises(ResourceError) as exc:
        manager.allocate(make_request())

    assert exc.value.status_code == 503
    assert exc.value.code == "NO_PROCESSOR_AVAILABLE"


def test_duplicate_allocate(manager):

    request = make_request()

    first, created = manager.allocate(request)

    assert created is True

    second, created = manager.allocate(request)

    assert created is False
    assert first.processor_id == second.processor_id

    assert (
        manager.check_availability().available_processors
        == 1
    )


def test_conflicting_job_id(manager):

    request = make_request()

    manager.allocate(request)

    conflicting = AllocateRequest(
        job_id=request.job_id,
        operation="dot",
        vector_length=3,
    )

    with pytest.raises(ResourceError) as exc:
        manager.allocate(conflicting)

    assert exc.value.status_code == 409


def test_initialize(manager):

    request = make_request()

    manager.allocate(request)

    job = manager.initialize(
        request.job_id,
        make_data(),
    )

    assert job.status == JobStatus.INITIALIZED
    assert job.vector_a == [1, 2, 3]
    assert job.vector_b == [4, 5, 6]


def test_initialize_wrong_length(manager):

    request = make_request()

    manager.allocate(request)

    data = InitializeRequest(
        vector_a=[1, 2],
        vector_b=[3, 4],
    )

    with pytest.raises(ResourceError) as exc:
        manager.initialize(request.job_id, data)

    assert exc.value.status_code == 422

    assert (
        manager.get_job(request.job_id).status
        == JobStatus.ALLOCATED
    )


def test_compute_before_initialize(manager):

    request = make_request()

    manager.allocate(request)

    with pytest.raises(ResourceError) as exc:
        manager.begin_compute(request.job_id)

    assert exc.value.status_code == 409


def test_successful_lifecycle(manager):

    request = make_request()

    manager.allocate(request)
    manager.initialize(request.job_id, make_data())

    job, should_compute = manager.begin_compute(
        request.job_id
    )

    assert should_compute is True
    assert job.status == JobStatus.RUNNING

    manager.complete_compute(
        request.job_id,
        [5, 7, 9],
    )

    result = manager.get_result(request.job_id)

    assert result.status == JobStatus.COMPLETED
    assert result.result == [5, 7, 9]

    assert (
        manager.check_availability().available_processors
        == 2
    )

    _, should_compute = manager.begin_compute(
        request.job_id
    )

    assert should_compute is False


def test_compute_failure_releases_resource(manager):

    request = make_request()

    manager.allocate(request)
    manager.initialize(request.job_id, make_data())
    manager.begin_compute(request.job_id)

    job = manager.fail_compute(
        request.job_id,
        "Simulated computation failure",
    )

    assert job.status == JobStatus.FAILED
    assert job.result is None

    assert (
        manager.check_availability().available_processors
        == 2
    )


def test_cleanup_is_idempotent(manager):

    request = make_request()

    manager.allocate(request)

    manager.delete_job(request.job_id)
    manager.delete_job(request.job_id)

    assert (
        manager.check_availability().available_processors
        == 2
    )

    with pytest.raises(ResourceError) as exc:
        manager.get_job(request.job_id)

    assert exc.value.status_code == 404


def test_cleanup_does_not_release_other_job():

    manager = ResourceManager(processor_count=1)

    first = make_request()

    manager.allocate(first)
    manager.initialize(first.job_id, make_data())
    manager.begin_compute(first.job_id)
    manager.complete_compute(first.job_id, [5, 7, 9])

    second = make_request()

    manager.allocate(second)

    manager.delete_job(first.job_id)

    assert (
        manager.check_availability().available_processors
        == 0
    )

    assert (
        manager.get_job(second.job_id).status
        == JobStatus.ALLOCATED
    )


def test_running_job_cannot_be_deleted(manager):

    request = make_request()

    manager.allocate(request)
    manager.initialize(request.job_id, make_data())
    manager.begin_compute(request.job_id)

    with pytest.raises(ResourceError) as exc:
        manager.delete_job(request.job_id)

    assert exc.value.status_code == 409

    assert (
        manager.check_availability().available_processors
        == 1
    )


def test_deleted_job_cannot_be_recreated(manager):

    request = make_request()

    manager.delete_job(request.job_id)

    with pytest.raises(ResourceError) as exc:
        manager.allocate(request)

    assert exc.value.status_code == 409


def test_concurrent_allocation():

    manager = ResourceManager(processor_count=1)

    def allocate_one():

        try:
            manager.allocate(make_request())
            return 201

        except ResourceError as exc:
            return exc.status_code

    with ThreadPoolExecutor(max_workers=2) as executor:

        results = list(
            executor.map(
                lambda _: allocate_one(),
                range(2),
            )
        )

    assert sorted(results) == [201, 503]

    assert (
        manager.check_availability().available_processors
        == 0
    )
