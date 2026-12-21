
import json
import logging
import os
import time

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from .schemas import (
    ComputationRequest,
    ComputationResponse,
)
from .service_client import (
    VectorServiceClient,
    ServiceClientError,
    ResultResponse,
    JobStatusResponse,
)


logger = logging.getLogger(__name__)


# ============================================================
# Workflow Configuration
# ============================================================

DEFAULT_RESULT_DIR = Path("results")


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded retry and recovery configuration."""

    max_attempts: int = 3
    retry_delay: float = 1.0

    recovery_checks: int = 3
    recovery_delay: float = 0.5

    cleanup_attempts: int = 2

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")

        if self.recovery_checks < 1:
            raise ValueError("recovery_checks must be at least 1.")

        if self.cleanup_attempts < 1:
            raise ValueError("cleanup_attempts must be at least 1.")

        if self.retry_delay < 0 or self.recovery_delay < 0:
            raise ValueError("Retry delays cannot be negative.")


# ============================================================
# Workflow Exception
# ============================================================

class WorkflowError(Exception):
    """Represents a failed computation workflow."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 500,
        retryable: bool = False,
        attempts: int = 1,
        job_id: UUID | None = None,
        cleanup_success: bool | None = None,
    ) -> None:
        super().__init__(message)

        self.code = code
        self.message = message
        self.status_code = status_code
        self.retryable = retryable
        self.attempts = attempts
        self.job_id = job_id
        self.cleanup_success = cleanup_success

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


# ============================================================
# Computation Workflow
# ============================================================

class ComputationWorkflow:
    """Orchestrates the complete SetupComputation workflow."""

    def __init__(
        self,
        client: VectorServiceClient,
        result_dir: str | Path = DEFAULT_RESULT_DIR,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        self.client = client
        self.result_dir = Path(result_dir)
        self.retry_policy = retry_policy or RetryPolicy()

    # --------------------------------------------------------
    # Internal Error Helpers
    # --------------------------------------------------------

    @staticmethod
    def _contract_error(message: str) -> ServiceClientError:
        return ServiceClientError(
            code="UPSTREAM_SERVICE_ERROR",
            message=message,
            status_code=502,
            retryable=False,
        )

    @staticmethod
    def _uncertain_compute_error(
        job_id: UUID,
    ) -> ServiceClientError:
        return ServiceClientError(
            code="COMPUTATION_OUTCOME_UNKNOWN",
            message=(
                f"Cannot confirm the computation outcome "
                f"for job {job_id}."
            ),
            status_code=504,
            retryable=False,
        )

    # --------------------------------------------------------
    # Remote Job Status Recovery
    # --------------------------------------------------------

    def _recover_job_status(
        self,
        job_id: UUID,
    ) -> JobStatusResponse | None:
        """Query remote state using a bounded recovery policy."""

        for check in range(
            1,
            self.retry_policy.recovery_checks + 1,
        ):
            try:
                status = self.client.get_job_status(job_id)

                logger.info(
                    "RECOVERY_STATUS job_id=%s check=%s status=%s",
                    job_id,
                    check,
                    status.status,
                )

                if status.status != "RUNNING":
                    return status

            except ServiceClientError as exc:
                logger.warning(
                    "RECOVERY_ERROR job_id=%s check=%s code=%s",
                    job_id,
                    check,
                    exc.code,
                )

                if exc.code == "JOB_NOT_FOUND":
                    return None

                if not exc.retryable:
                    return None

            if check < self.retry_policy.recovery_checks:
                time.sleep(self.retry_policy.recovery_delay)

        return None

    # --------------------------------------------------------
    # Step 1: Request Processor / Check Response
    # --------------------------------------------------------

    def _check_availability(self) -> None:
        availability = self.client.check_availability()

        logger.info(
            "CHECK_AVAILABILITY available=%s processors=%s/%s",
            availability.available,
            availability.available_processors,
            availability.total_processors,
        )

        if not availability.available:
            raise ServiceClientError(
                code="NO_PROCESSOR_AVAILABLE",
                message="No processor is currently available.",
                status_code=503,
                retryable=True,
            )

    # --------------------------------------------------------
    # Step 2: Set Up Job Parameters
    # --------------------------------------------------------

    def _allocate(
        self,
        job_id: UUID,
        request: ComputationRequest,
    ) -> None:
        logger.info(
            "ALLOCATE job_id=%s operation=%s vector_length=%s",
            job_id,
            request.operation,
            request.vector_length,
        )

        try:
            allocation = self.client.allocate(
                job_id=job_id,
                operation=request.operation,
                vector_length=request.vector_length,
            )

        except ServiceClientError as exc:
            # A network failure may occur after allocation.
            if exc.code not in {
                "UPSTREAM_TIMEOUT",
                "SERVICE_UNAVAILABLE",
            }:
                raise

            status = self._recover_job_status(job_id)

            if (
                status is not None
                and status.status == "ALLOCATED"
                and status.operation == request.operation
            ):
                logger.info(
                    "ALLOCATION_RECOVERED job_id=%s processor_id=%s",
                    job_id,
                    status.processor_id,
                )
                return

            raise

        if allocation.status != "ALLOCATED":
            raise self._contract_error(
                "New allocation did not return ALLOCATED status."
            )

    # --------------------------------------------------------
    # Step 3: Download / Transfer Data
    # --------------------------------------------------------

    def _initialize(
        self,
        job_id: UUID,
        request: ComputationRequest,
    ) -> None:
        logger.info("INITIALIZE job_id=%s", job_id)

        initialized = self.client.initialize(
            job_id=job_id,
            vector_a=request.vector_a,
            vector_b=request.vector_b,
        )

        if initialized.status != "INITIALIZED":
            raise self._contract_error(
                "Initialization did not return INITIALIZED status."
            )

    # --------------------------------------------------------
    # Step 4: Start Computation with Recovery
    # --------------------------------------------------------

    def _compute(self, job_id: UUID) -> None:
        logger.info("COMPUTE job_id=%s", job_id)

        try:
            self.client.compute(job_id)
            return

        except ServiceClientError as exc:
            if exc.code not in {
                "UPSTREAM_TIMEOUT",
                "SERVICE_UNAVAILABLE",
            }:
                raise

            logger.warning(
                "COMPUTE_RECOVERY job_id=%s code=%s",
                job_id,
                exc.code,
            )

            status = self._recover_job_status(job_id)

            if status is None:
                raise self._uncertain_compute_error(job_id) from exc

            if status.status == "COMPLETED":
                logger.info(
                    "COMPUTE_RECOVERED job_id=%s",
                    job_id,
                )
                return

            if status.status == "FAILED":
                raise ServiceClientError(
                    code="COMPUTATION_FAILED",
                    message="Remote computation failed.",
                    status_code=500,
                    retryable=False,
                ) from exc

            if status.status != "INITIALIZED":
                raise self._uncertain_compute_error(job_id) from exc

            # Retry only the same job, never create a new job.
            logger.info(
                "COMPUTE_RETRY_SAME_JOB job_id=%s",
                job_id,
            )

            try:
                self.client.compute(job_id)
                return

            except ServiceClientError as retry_exc:
                if retry_exc.code == "COMPUTATION_FAILED":
                    raise

                recovered = self._recover_job_status(job_id)

                if (
                    recovered is not None
                    and recovered.status == "COMPLETED"
                ):
                    return

                if (
                    recovered is not None
                    and recovered.status == "FAILED"
                ):
                    raise ServiceClientError(
                        code="COMPUTATION_FAILED",
                        message="Remote computation failed.",
                        status_code=500,
                        retryable=False,
                    ) from retry_exc

                raise self._uncertain_compute_error(
                    job_id
                ) from retry_exc

    # --------------------------------------------------------
    # Step 5: Retrieve and Validate Results
    # --------------------------------------------------------

    def _get_result(
        self,
        job_id: UUID,
        request: ComputationRequest,
    ) -> ResultResponse:
        for check in range(
            1,
            self.retry_policy.recovery_checks + 1,
        ):
            try:
                logger.info(
                    "GET_RESULT job_id=%s check=%s",
                    job_id,
                    check,
                )

                result = self.client.get_result(job_id)

            except ServiceClientError as exc:
                if (
                    not exc.retryable
                    or check >= self.retry_policy.recovery_checks
                ):
                    raise

                time.sleep(self.retry_policy.recovery_delay)
                continue

            if result.operation != request.operation:
                raise self._contract_error(
                    "Result operation does not match the request."
                )

            if isinstance(result.result, list):
                if len(result.result) != request.vector_length:
                    raise self._contract_error(
                        "Result vector length does not match the request."
                    )

            return result

        raise RuntimeError("Unreachable result retrieval state.")

    # --------------------------------------------------------
    # Step 6: Store Results on the Local Computer
    # --------------------------------------------------------

    def _store_result(
        self,
        result: ResultResponse,
        attempts: int,
    ) -> str:
        target = self.result_dir / f"{result.job_id}.json"
        temporary = target.with_suffix(".json.tmp")

        payload = {
            "job_id": str(result.job_id),
            "status": "COMPLETED",
            "operation": result.operation,
            "result": result.result,
            "attempts": attempts,
            "stored_at": datetime.now(timezone.utc).isoformat(),
        }

        try:
            self.result_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            with temporary.open(
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    payload,
                    file,
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
                file.write("\n")

            os.replace(temporary, target)

        except (OSError, ValueError) as exc:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                logger.warning(
                    "TEMP_FILE_CLEANUP_FAILED path=%s",
                    temporary,
                )

            raise WorkflowError(
                code="RESULT_STORAGE_FAILED",
                message="Cannot store computation results locally.",
                status_code=500,
                retryable=False,
                attempts=attempts,
                job_id=result.job_id,
            ) from exc

        logger.info(
            "STORE_RESULT job_id=%s path=%s",
            result.job_id,
            target,
        )

        return target.as_posix()

    # --------------------------------------------------------
    # Compensating Cleanup
    # --------------------------------------------------------

    def _cleanup(self, job_id: UUID) -> bool:
        for attempt in range(
            1,
            self.retry_policy.cleanup_attempts + 1,
        ):
            try:
                self.client.cleanup(job_id)

                logger.info(
                    "CLEANUP job_id=%s attempt=%s success=True",
                    job_id,
                    attempt,
                )

                return True

            except ServiceClientError as exc:
                logger.warning(
                    "CLEANUP_FAILED job_id=%s attempt=%s code=%s",
                    job_id,
                    attempt,
                    exc.code,
                )

                if not exc.retryable:
                    return False

                if attempt < self.retry_policy.cleanup_attempts:
                    time.sleep(
                        self.retry_policy.recovery_delay
                    )

        return False

    # --------------------------------------------------------
    # Main Workflow Orchestration
    # --------------------------------------------------------

    def execute(
        self,
        request: ComputationRequest,
    ) -> ComputationResponse:
        """Execute a complete computation workflow."""

        for attempt in range(
            1,
            self.retry_policy.max_attempts + 1,
        ):
            job_id: UUID | None = None
            result: ResultResponse | None = None
            result_file: str | None = None
            cleanup_success: bool | None = None

            error: ServiceClientError | WorkflowError | None = None

            # Once computation starts, do not restart
            # the entire workflow with a new job ID.
            computation_started = False

            logger.info(
                "ATTEMPT_START attempt=%s/%s operation=%s",
                attempt,
                self.retry_policy.max_attempts,
                request.operation,
            )

            try:
                # 1. Request processor and check response.
                self._check_availability()

                # 2. Generate job ID and allocate resources.
                job_id = uuid4()
                self._allocate(job_id, request)

                # 3. Transfer vector data.
                self._initialize(job_id, request)

                # 4. Start remote computation.
                computation_started = True
                self._compute(job_id)

                # 5. Retrieve and validate results.
                result = self._get_result(job_id, request)

                # 6. Store results locally.
                result_file = self._store_result(
                    result,
                    attempt,
                )

            except (ServiceClientError, WorkflowError) as exc:
                error = exc

            except Exception as exc:
                logger.exception(
                    "UNEXPECTED_WORKFLOW_ERROR job_id=%s",
                    job_id,
                )

                error = WorkflowError(
                    code="INTERNAL_ERROR",
                    message="Unexpected workflow failure.",
                    status_code=500,
                    retryable=False,
                    attempts=attempt,
                    job_id=job_id,
                )

                error.__cause__ = exc

            finally:
                # Cleanup even if allocation timed out.
                # The remote job may already exist.
                if job_id is not None:
                    cleanup_success = self._cleanup(job_id)

            # 7. Report completion.
            if error is None:
                assert result is not None
                assert result_file is not None

                response = ComputationResponse(
                    job_id=result.job_id,
                    operation=result.operation,
                    result=result.result,
                    result_file=result_file,
                    attempts=attempt,
                    cleanup_success=cleanup_success is True,
                )

                logger.info(
                    "WORKFLOW_COMPLETED job_id=%s "
                    "attempts=%s cleanup_success=%s",
                    response.job_id,
                    response.attempts,
                    response.cleanup_success,
                )

                return response

            # Restart only before computation has started,
            # and only after confirming remote cleanup.
            safe_to_restart = (
                error.retryable
                and not computation_started
                and (
                    job_id is None
                    or cleanup_success is True
                )
            )

            if (
                safe_to_restart
                and attempt < self.retry_policy.max_attempts
            ):
                logger.warning(
                    "RETRY attempt=%s code=%s delay=%s",
                    attempt,
                    error.code,
                    self.retry_policy.retry_delay,
                )

                time.sleep(self.retry_policy.retry_delay)
                continue

            logger.error(
                "WORKFLOW_FAILED job_id=%s attempt=%s "
                "code=%s cleanup_success=%s",
                job_id,
                attempt,
                error.code,
                cleanup_success,
            )

            raise WorkflowError(
                code=error.code,
                message=error.message,
                status_code=error.status_code,
                retryable=safe_to_restart,
                attempts=attempt,
                job_id=job_id,
                cleanup_success=cleanup_success,
            ) from error

        raise RuntimeError("Unreachable workflow state.")
