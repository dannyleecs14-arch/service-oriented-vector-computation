
import logging
from uuid import UUID

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .operations import ComputationError, compute
from .resource_manager import ResourceError, ResourceManager

from .schemas import (
    AllocateRequest,
    AvailabilityResponse,
    ComputeResponse,
    HealthResponse,
    InitializeRequest,
    InitializeResponse,
    JobResponse,
    JobStatusResponse,
    ResultResponse,
)


# ============================================================
# Logging and error response models
# ============================================================

logger = logging.getLogger("uvicorn.error")


class ErrorDetail(BaseModel):
    code: str
    message: str
    retryable: bool = False


class ErrorResponse(BaseModel):
    error: ErrorDetail


# ============================================================
# Application factory
# ============================================================

def create_app(processor_count: int = 2) -> FastAPI:

    app = FastAPI(
        title="VectorProcService",
        description=(
            "A service-oriented vector processing service "
            "supporting resource allocation, initialization, "
            "computation, and result retrieval."
        ),
        version="1.0.0",
    )

    manager = ResourceManager(
        processor_count=processor_count
    )

    # --------------------------------------------------------
    # Exception handlers
    # --------------------------------------------------------

    @app.exception_handler(ResourceError)
    async def handle_resource_error(
        request: Request,
        exc: ResourceError,
    ) -> JSONResponse:

        headers = {}

        if exc.status_code == 503 and exc.retryable:
            headers["Retry-After"] = "1"

        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "retryable": exc.retryable,
                }
            },
            headers=headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:

        messages = []

        for error in exc.errors():

            location = ".".join(
                str(part) for part in error["loc"]
            )

            messages.append(
                f"{location}: {error['msg']}"
            )

        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "; ".join(messages),
                    "retryable": False,
                }
            },
        )

    # --------------------------------------------------------
    # V01 - Check Availability
    # --------------------------------------------------------

    @app.get(
        "/availability",
        response_model=AvailabilityResponse,
        tags=["Workflow"],
    )
    def check_availability():

        return manager.check_availability()

    # --------------------------------------------------------
    # V02 - Allocate Resources
    # --------------------------------------------------------

    @app.post(
        "/jobs",
        response_model=JobResponse,
        status_code=201,
        tags=["Workflow"],
        responses={
            200: {
                "model": JobResponse,
                "description": "Existing job returned",
            },
            409: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    def allocate_resources(
        request: AllocateRequest,
        response: Response,
    ):

        job, created = manager.allocate(request)

        if not created:
            response.status_code = 200

        logger.info(
            "Allocate: job=%s processor=%s created=%s",
            job.job_id,
            job.processor_id,
            created,
        )

        return JobResponse(
            job_id=job.job_id,
            processor_id=job.processor_id,
            status=job.status,
        )

    # --------------------------------------------------------
    # V03 - Initialize System
    # --------------------------------------------------------

    @app.put(
        "/jobs/{job_id}/data",
        response_model=InitializeResponse,
        tags=["Workflow"],
        responses={
            404: {"model": ErrorResponse},
            409: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
        },
    )
    def initialize_system(
        job_id: UUID,
        request: InitializeRequest,
    ):

        job = manager.initialize(job_id, request)

        logger.info(
            "Initialize: job=%s length=%s",
            job.job_id,
            job.vector_length,
        )

        return InitializeResponse(
            job_id=job.job_id,
            status=job.status,
            vector_length=job.vector_length,
        )

    # --------------------------------------------------------
    # V04 - Compute
    # --------------------------------------------------------

    @app.post(
        "/jobs/{job_id}/compute",
        response_model=ComputeResponse,
        tags=["Workflow"],
        responses={
            404: {"model": ErrorResponse},
            409: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
    )
    def start_computation(job_id: UUID):

        job, should_compute = manager.begin_compute(
            job_id
        )

        # A completed job must not be computed again.
        if not should_compute:
            return ComputeResponse(
                job_id=job.job_id,
                status=job.status,
            )

        logger.info(
            "Compute started: job=%s operation=%s",
            job.job_id,
            job.operation,
        )

        try:

            if job.vector_a is None or job.vector_b is None:
                raise ComputationError(
                    "Job data has not been initialized."
                )

            result = compute(
                job.operation,
                job.vector_a,
                job.vector_b,
            )

        except ComputationError as exc:

            manager.fail_compute(
                job_id,
                str(exc),
            )

            logger.warning(
                "Compute failed: job=%s error=%s",
                job_id,
                exc,
            )

            raise ResourceError(
                code="COMPUTATION_FAILED",
                message=str(exc),
                status_code=500,
                retryable=False,
            ) from exc

        except Exception as exc:

            manager.fail_compute(
                job_id,
                "Unexpected computation error.",
            )

            logger.exception(
                "Unexpected compute failure: job=%s",
                job_id,
            )

            raise ResourceError(
                code="INTERNAL_ERROR",
                message="Unexpected computation error.",
                status_code=500,
                retryable=False,
            ) from exc

        job = manager.complete_compute(
            job_id,
            result,
        )

        logger.info(
            "Compute completed: job=%s processor released",
            job_id,
        )

        return ComputeResponse(
            job_id=job.job_id,
            status=job.status,
        )

    # --------------------------------------------------------
    # V05 - Return Results
    # --------------------------------------------------------

    @app.get(
        "/jobs/{job_id}/result",
        response_model=ResultResponse,
        tags=["Workflow"],
        responses={
            404: {"model": ErrorResponse},
            409: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
        },
    )
    def return_results(job_id: UUID):

        job = manager.get_result(job_id)

        logger.info(
            "Return result: job=%s",
            job_id,
        )

        return ResultResponse(
            job_id=job.job_id,
            status=job.status,
            operation=job.operation,
            result=job.result,
        )

    # --------------------------------------------------------
    # V06 - Cleanup
    # --------------------------------------------------------

    @app.delete(
        "/jobs/{job_id}",
        status_code=204,
        response_class=Response,
        tags=["Management"],
        responses={
            409: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
        },
    )
    def cleanup_job(job_id: UUID):

        manager.delete_job(job_id)

        logger.info(
            "Cleanup: job=%s",
            job_id,
        )

        return Response(status_code=204)

    # --------------------------------------------------------
    # V07 - Health Check
    # --------------------------------------------------------

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["Management"],
    )
    def health_check():

        return HealthResponse(
            service="VectorProcService",
            status="UP",
        )

    # --------------------------------------------------------
    # V08 - Get Job Status
    # --------------------------------------------------------

    @app.get(
        "/jobs/{job_id}",
        response_model=JobStatusResponse,
        tags=["Management"],
        responses={
            404: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
        },
    )
    def get_job_status(job_id: UUID):

        job = manager.get_job(job_id)

        return JobStatusResponse(
            job_id=job.job_id,
            status=job.status,
            processor_id=job.processor_id,
            operation=job.operation,
        )

    return app


# ============================================================
# ASGI application
# ============================================================

app = create_app()
