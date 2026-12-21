
import logging
import os

from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .schemas import (
    ComputationRequest,
    ComputationResponse,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
)
from .service_client import VectorServiceClient
from .workflow import (
    ComputationWorkflow,
    RetryPolicy,
    WorkflowError,
)


# ============================================================
# Application Configuration
# ============================================================

DEFAULT_PROVIDER_URL = "http://127.0.0.1:8001"
DEFAULT_RESULT_DIR = Path("results")

logger = logging.getLogger("uvicorn.error")


# ============================================================
# Application Factory
# ============================================================

def create_app(
    provider_url: str = DEFAULT_PROVIDER_URL,
    result_dir: str | Path = DEFAULT_RESULT_DIR,
    retry_policy: RetryPolicy | None = None,
) -> FastAPI:
    """Create the SetupComputation FastAPI application."""

    policy = retry_policy or RetryPolicy()
    storage_directory = Path(result_dir)

    application = FastAPI(
        title="SetupComputation",
        description=(
            "A composite service that orchestrates remote vector "
            "computation through VectorProcService, including "
            "bounded retries, failure recovery, local result "
            "storage, and resource cleanup."
        ),
        version="1.0.0",
    )

    # Route workflow logs through Uvicorn logging.
    workflow_logger = logging.getLogger("setup_service")

    if not workflow_logger.handlers:
        workflow_logger.addHandler(
            logging.StreamHandler()
        )

    workflow_logger.setLevel(logging.INFO)
    workflow_logger.propagate = False

    # --------------------------------------------------------
    # Dependency Injection
    # --------------------------------------------------------

    def get_workflow() -> Iterator[ComputationWorkflow]:
        """Create a request-scoped client and workflow."""

        with VectorServiceClient(
            base_url=provider_url,
        ) as client:
            yield ComputationWorkflow(
                client=client,
                result_dir=storage_directory,
                retry_policy=policy,
            )

    # Expose the dependency for automated test overrides.
    application.state.workflow_dependency = get_workflow

    # --------------------------------------------------------
    # Workflow Error Handler
    # --------------------------------------------------------

    @application.exception_handler(WorkflowError)
    async def handle_workflow_error(
        request: Request,
        exc: WorkflowError,
    ) -> JSONResponse:
        logger.warning(
            "WORKFLOW_REQUEST_FAILED path=%s code=%s "
            "status=%s attempts=%s job_id=%s cleanup=%s",
            request.url.path,
            exc.code,
            exc.status_code,
            exc.attempts,
            exc.job_id,
            exc.cleanup_success,
        )

        response = ErrorResponse(
            error=ErrorDetail(
                code=exc.code,
                message=exc.message,
                retryable=exc.retryable,
            )
        )

        headers = {}

        if exc.status_code == 503 and exc.retryable:
            headers["Retry-After"] = "1"

        return JSONResponse(
            status_code=exc.status_code,
            content=response.model_dump(mode="json"),
            headers=headers,
        )

    # --------------------------------------------------------
    # Request Validation Error Handler
    # --------------------------------------------------------

    @application.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        errors = exc.errors()

        if errors:
            first_error = errors[0]

            location = ".".join(
                str(part)
                for part in first_error.get("loc", ())
            )

            detail = first_error.get(
                "msg",
                "Invalid request data.",
            )

            message = (
                f"{location}: {detail}"
                if location
                else detail
            )

        else:
            message = "Invalid request data."

        logger.warning(
            "REQUEST_VALIDATION_FAILED path=%s",
            request.url.path,
        )

        response = ErrorResponse(
            error=ErrorDetail(
                code="VALIDATION_ERROR",
                message=message,
                retryable=False,
            )
        )

        return JSONResponse(
            status_code=422,
            content=response.model_dump(mode="json"),
        )

    # --------------------------------------------------------
    # Health Endpoint
    # --------------------------------------------------------

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["Health"],
        summary="Check SetupComputation health",
    )
    def health() -> HealthResponse:
        return HealthResponse()

    # --------------------------------------------------------
    # Computation Endpoint
    # --------------------------------------------------------

    @application.post(
        "/computations",
        response_model=ComputationResponse,
        status_code=200,
        tags=["Computations"],
        summary="Execute a complete computation workflow",
        responses={
            422: {
                "model": ErrorResponse,
                "description": "Invalid computation request.",
            },
            500: {
                "model": ErrorResponse,
                "description": (
                    "Computation, storage, or internal failure."
                ),
            },
            502: {
                "model": ErrorResponse,
                "description": "Invalid upstream service response.",
            },
            503: {
                "model": ErrorResponse,
                "description": (
                    "Processor or upstream service unavailable."
                ),
            },
            504: {
                "model": ErrorResponse,
                "description": (
                    "Upstream timeout or uncertain computation outcome."
                ),
            },
        },
    )
    def create_computation(
        request: ComputationRequest,
        workflow: Annotated[
            ComputationWorkflow,
            Depends(get_workflow),
        ],
    ) -> ComputationResponse:
        logger.info(
            "COMPUTATION_REQUEST operation=%s vector_length=%s",
            request.operation,
            request.vector_length,
        )

        return workflow.execute(request)

    return application


# ============================================================
# ASGI Application Entry Point
# ============================================================

app = create_app(
    provider_url=os.getenv(
        "VECTOR_SERVICE_URL",
        DEFAULT_PROVIDER_URL,
    ),
    result_dir=os.getenv(
        "RESULT_DIR",
        str(DEFAULT_RESULT_DIR),
    ),
)
