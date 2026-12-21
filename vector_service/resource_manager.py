
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from uuid import UUID

from .schemas import (
    AllocateRequest,
    AvailabilityResponse,
    InitializeRequest,
    JobStatus,
    Operation,
    VectorResult,
)


# ============================================================
# Resource management exception
# ============================================================

class ResourceError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int,
        retryable: bool = False,
    ):
        super().__init__(message)

        self.code = code
        self.message = message
        self.status_code = status_code
        self.retryable = retryable


# ============================================================
# Internal job record
# ============================================================

@dataclass
class Job:
    job_id: UUID
    processor_id: int
    operation: Operation
    vector_length: int

    status: JobStatus = JobStatus.ALLOCATED

    vector_a: list[float] | None = None
    vector_b: list[float] | None = None

    result: VectorResult | None = None
    error: str | None = None

    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


# ============================================================
# Resource manager
# ============================================================

class ResourceManager:

    def __init__(self, processor_count: int = 2):

        if processor_count < 1:
            raise ValueError(
                "Processor count must be at least 1."
            )

        self._lock = Lock()

        self._processors: dict[int, UUID | None] = {
            processor_id: None
            for processor_id in range(1, processor_count + 1)
        }

        self._jobs: dict[UUID, Job] = {}

        self._deleted_jobs: set[UUID] = set()

    # --------------------------------------------------------
    # Internal helper methods
    # These methods must be called while holding the lock.
    # --------------------------------------------------------

    def _get_job(self, job_id: UUID) -> Job:

        job = self._jobs.get(job_id)

        if job is None:
            raise ResourceError(
                code="JOB_NOT_FOUND",
                message=f"Job {job_id} was not found.",
                status_code=404,
            )

        return job

    def _require_state(
        self,
        job: Job,
        expected: JobStatus,
    ) -> None:

        if job.status != expected:
            raise ResourceError(
                code="INVALID_JOB_STATE",
                message=(
                    f"Expected {expected.value}, "
                    f"but job is {job.status.value}."
                ),
                status_code=409,
            )

    def _release_processor(self, job: Job) -> None:

        current_owner = self._processors.get(
            job.processor_id
        )

        if current_owner == job.job_id:
            self._processors[job.processor_id] = None

    # --------------------------------------------------------
    # V01 - Check Availability
    # --------------------------------------------------------

    def check_availability(self) -> AvailabilityResponse:

        with self._lock:

            available_count = sum(
                owner is None
                for owner in self._processors.values()
            )

            return AvailabilityResponse(
                available=available_count > 0,
                total_processors=len(self._processors),
                available_processors=available_count,
            )

    # --------------------------------------------------------
    # V02 - Allocate Resources
    # --------------------------------------------------------

    def allocate(
        self,
        request: AllocateRequest,
    ) -> tuple[Job, bool]:

        with self._lock:

            if request.job_id in self._deleted_jobs:
                raise ResourceError(
                    code="JOB_ID_CONFLICT",
                    message="Deleted job IDs cannot be reused.",
                    status_code=409,
                )

            existing = self._jobs.get(request.job_id)

            if existing is not None:

                if (
                    existing.operation != request.operation
                    or existing.vector_length
                    != request.vector_length
                ):
                    raise ResourceError(
                        code="JOB_ID_CONFLICT",
                        message=(
                            "Job ID already exists "
                            "with different parameters."
                        ),
                        status_code=409,
                    )

                return deepcopy(existing), False

            processor_id = next(
                (
                    pid
                    for pid, owner in self._processors.items()
                    if owner is None
                ),
                None,
            )

            if processor_id is None:
                raise ResourceError(
                    code="NO_PROCESSOR_AVAILABLE",
                    message="No processor is available.",
                    status_code=503,
                    retryable=True,
                )

            job = Job(
                job_id=request.job_id,
                processor_id=processor_id,
                operation=request.operation,
                vector_length=request.vector_length,
            )

            self._jobs[job.job_id] = job
            self._processors[processor_id] = job.job_id

            return deepcopy(job), True

    # --------------------------------------------------------
    # V03 - Initialize System
    # --------------------------------------------------------

    def initialize(
        self,
        job_id: UUID,
        request: InitializeRequest,
    ) -> Job:

        with self._lock:

            job = self._get_job(job_id)

            if job.status == JobStatus.INITIALIZED:

                if (
                    job.vector_a == request.vector_a
                    and job.vector_b == request.vector_b
                ):
                    return deepcopy(job)

                raise ResourceError(
                    code="INVALID_JOB_STATE",
                    message=(
                        "Job has already been initialized "
                        "with different data."
                    ),
                    status_code=409,
                )

            self._require_state(
                job,
                JobStatus.ALLOCATED,
            )

            if (
                len(request.vector_a) != job.vector_length
                or len(request.vector_b) != job.vector_length
            ):
                raise ResourceError(
                    code="INVALID_VECTOR_DATA",
                    message=(
                        "Vector length does not match "
                        "the allocated job."
                    ),
                    status_code=422,
                )

            job.vector_a = list(request.vector_a)
            job.vector_b = list(request.vector_b)

            job.status = JobStatus.INITIALIZED

            return deepcopy(job)

    # --------------------------------------------------------
    # V04 - Compute: Begin
    # --------------------------------------------------------

    def begin_compute(
        self,
        job_id: UUID,
    ) -> tuple[Job, bool]:

        with self._lock:

            job = self._get_job(job_id)

            if job.status == JobStatus.COMPLETED:
                return deepcopy(job), False

            self._require_state(
                job,
                JobStatus.INITIALIZED,
            )

            job.status = JobStatus.RUNNING

            return deepcopy(job), True

    # --------------------------------------------------------
    # V04 - Compute: Success
    # --------------------------------------------------------

    def complete_compute(
        self,
        job_id: UUID,
        result: VectorResult,
    ) -> Job:

        with self._lock:

            job = self._get_job(job_id)

            self._require_state(
                job,
                JobStatus.RUNNING,
            )

            job.result = deepcopy(result)
            job.error = None

            job.status = JobStatus.COMPLETED

            self._release_processor(job)

            return deepcopy(job)

    # --------------------------------------------------------
    # V04 - Compute: Failure
    # --------------------------------------------------------

    def fail_compute(
        self,
        job_id: UUID,
        error: str,
    ) -> Job:

        with self._lock:

            job = self._get_job(job_id)

            self._require_state(
                job,
                JobStatus.RUNNING,
            )

            job.result = None
            job.error = error

            job.status = JobStatus.FAILED

            self._release_processor(job)

            return deepcopy(job)

    # --------------------------------------------------------
    # V05 - Return Results
    # --------------------------------------------------------

    def get_result(self, job_id: UUID) -> Job:

        with self._lock:

            job = self._get_job(job_id)

            self._require_state(
                job,
                JobStatus.COMPLETED,
            )

            return deepcopy(job)

    # --------------------------------------------------------
    # V06 - Cleanup / Cancel Job
    # --------------------------------------------------------

    def delete_job(self, job_id: UUID) -> None:

        with self._lock:

            job = self._jobs.get(job_id)

            if job is None:

                self._deleted_jobs.add(job_id)

                return

            if job.status == JobStatus.RUNNING:
                raise ResourceError(
                    code="INVALID_JOB_STATE",
                    message="Cannot delete a running job.",
                    status_code=409,
                )

            self._release_processor(job)

            del self._jobs[job_id]

            self._deleted_jobs.add(job_id)

    # --------------------------------------------------------
    # V08 - Get Job Status
    # --------------------------------------------------------

    def get_job(self, job_id: UUID) -> Job:

        with self._lock:

            job = self._get_job(job_id)

            return deepcopy(job)
