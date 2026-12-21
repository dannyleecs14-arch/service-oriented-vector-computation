
from typing import Literal, Self, TypeVar
from uuid import UUID

import requests
from pydantic import (
    BaseModel,
    Field,
    StrictBool,
    StrictInt,
    ValidationError,
    model_validator,
)

from .schemas import (
    ComputationResult,
    ErrorResponse,
    Operation,
    Vector,
)


# ============================================================
# Client Configuration
# ============================================================

DEFAULT_BASE_URL = "http://127.0.0.1:8001"
DEFAULT_TIMEOUT = (2.0, 5.0)

ResponseModel = TypeVar("ResponseModel", bound=BaseModel)

JobStatus = Literal[
    "ALLOCATED",
    "INITIALIZED",
    "RUNNING",
    "COMPLETED",
    "FAILED",
]


# ============================================================
# Provider Response Contracts
# ============================================================

class AvailabilityResponse(BaseModel):
    available: StrictBool
    total_processors: StrictInt = Field(ge=0)
    available_processors: StrictInt = Field(ge=0)

    @model_validator(mode="after")
    def validate_availability(self) -> Self:
        if self.available_processors > self.total_processors:
            raise ValueError("Invalid processor count.")

        if self.available != (self.available_processors > 0):
            raise ValueError("Inconsistent availability status.")

        return self


class AllocateResponse(BaseModel):
    job_id: UUID
    processor_id: StrictInt = Field(ge=1)
    status: JobStatus


class InitializeResponse(BaseModel):
    job_id: UUID
    status: JobStatus
    vector_length: StrictInt = Field(ge=1, le=10_000)


class ComputeResponse(BaseModel):
    job_id: UUID
    status: JobStatus


class ResultResponse(BaseModel):
    job_id: UUID
    status: Literal["COMPLETED"]
    operation: Operation
    result: ComputationResult

    @model_validator(mode="after")
    def validate_result_type(self) -> Self:
        if self.operation == "dot":
            if isinstance(self.result, list):
                raise ValueError(
                    "Dot product must return a scalar result."
                )
        elif not isinstance(self.result, list):
            raise ValueError(
                "Add and multiply must return vector results."
            )

        return self


class JobStatusResponse(BaseModel):
    job_id: UUID
    status: JobStatus
    processor_id: StrictInt = Field(ge=1)
    operation: Operation


class ProviderHealthResponse(BaseModel):
    service: Literal["VectorProcService"]
    status: Literal["UP"]


# ============================================================
# Unified Service Exception
# ============================================================

class ServiceClientError(Exception):
    """Represents an HTTP, network, or contract failure."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 502,
        retryable: bool = False,
        upstream_status: int | None = None,
    ) -> None:
        super().__init__(message)

        self.code = code
        self.message = message
        self.status_code = status_code
        self.retryable = retryable
        self.upstream_status = upstream_status

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


# ============================================================
# VectorProcService HTTP Client
# ============================================================

class VectorServiceClient:
    """HTTP adapter for the VectorProcService REST API."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        timeout: tuple[float, float] = DEFAULT_TIMEOUT,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

        self.session = requests.Session()
        self.session.headers.update(
            {"Accept": "application/json"}
        )

    # --------------------------------------------------------
    # Session Lifecycle
    # --------------------------------------------------------

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:
        self.close()

    def close(self) -> None:
        self.session.close()

    # --------------------------------------------------------
    # Internal Error Handling
    # --------------------------------------------------------

    @staticmethod
    def _contract_error(
        message: str,
        upstream_status: int | None = None,
    ) -> ServiceClientError:
        return ServiceClientError(
            code="UPSTREAM_SERVICE_ERROR",
            message=message,
            status_code=502,
            retryable=False,
            upstream_status=upstream_status,
        )

    def _parse_http_error(
        self,
        response: requests.Response,
    ) -> ServiceClientError:
        try:
            payload = ErrorResponse.model_validate(
                response.json()
            )
        except (ValueError, ValidationError):
            return self._contract_error(
                message=(
                    "VectorProcService returned an invalid "
                    "error response."
                ),
                upstream_status=response.status_code,
            )

        return ServiceClientError(
            code=payload.error.code,
            message=payload.error.message,
            status_code=response.status_code,
            retryable=payload.error.retryable,
            upstream_status=response.status_code,
        )

    # --------------------------------------------------------
    # Internal HTTP Request Handler
    # --------------------------------------------------------

    def _request(
        self,
        method: str,
        path: str,
        expected_status: tuple[int, ...],
        json_body: dict | None = None,
    ) -> dict | None:
        url = f"{self.base_url}{path}"

        try:
            response = self.session.request(
                method=method,
                url=url,
                json=json_body,
                timeout=self.timeout,
                allow_redirects=False,
            )

        except requests.exceptions.Timeout as exc:
            raise ServiceClientError(
                code="UPSTREAM_TIMEOUT",
                message="VectorProcService request timed out.",
                status_code=504,
                retryable=True,
            ) from exc

        except requests.exceptions.ConnectionError as exc:
            raise ServiceClientError(
                code="SERVICE_UNAVAILABLE",
                message="Cannot connect to VectorProcService.",
                status_code=503,
                retryable=True,
            ) from exc

        except requests.exceptions.RequestException as exc:
            raise self._contract_error(
                "VectorProcService HTTP request failed."
            ) from exc

        if response.status_code not in expected_status:
            if 400 <= response.status_code <= 599:
                raise self._parse_http_error(response)

            raise self._contract_error(
                message=(
                    "Unexpected HTTP status from "
                    f"VectorProcService: {response.status_code}."
                ),
                upstream_status=response.status_code,
            )

        if response.status_code == 204:
            return None

        try:
            payload = response.json()
        except ValueError as exc:
            raise self._contract_error(
                message="VectorProcService returned invalid JSON.",
                upstream_status=response.status_code,
            ) from exc

        if not isinstance(payload, dict):
            raise self._contract_error(
                message="Expected a JSON object from VectorProcService.",
                upstream_status=response.status_code,
            )

        return payload

    # --------------------------------------------------------
    # Internal Response Validation
    # --------------------------------------------------------

    def _validate(
        self,
        model: type[ResponseModel],
        payload: dict | None,
    ) -> ResponseModel:
        try:
            return model.model_validate(payload)

        except ValidationError as exc:
            raise self._contract_error(
                message=(
                    "VectorProcService response does not match "
                    f"the {model.__name__} contract."
                )
            ) from exc

    def _validate_job_id(
        self,
        expected: UUID,
        actual: UUID,
    ) -> None:
        if expected != actual:
            raise self._contract_error(
                "VectorProcService returned an unexpected job ID."
            )

    # --------------------------------------------------------
    # 1. Check Availability
    # --------------------------------------------------------

    def check_availability(self) -> AvailabilityResponse:
        payload = self._request(
            method="GET",
            path="/availability",
            expected_status=(200,),
        )

        return self._validate(
            AvailabilityResponse,
            payload,
        )

    # --------------------------------------------------------
    # 2. Allocate Resources
    # --------------------------------------------------------

    def allocate(
        self,
        job_id: UUID,
        operation: Operation,
        vector_length: int,
    ) -> AllocateResponse:
        payload = self._request(
            method="POST",
            path="/jobs",
            expected_status=(200, 201),
            json_body={
                "job_id": str(job_id),
                "operation": operation,
                "vector_length": vector_length,
            },
        )

        result = self._validate(
            AllocateResponse,
            payload,
        )

        self._validate_job_id(job_id, result.job_id)

        return result

    # --------------------------------------------------------
    # 3. Initialize System / Transfer Data
    # --------------------------------------------------------

    def initialize(
        self,
        job_id: UUID,
        vector_a: Vector,
        vector_b: Vector,
    ) -> InitializeResponse:
        payload = self._request(
            method="PUT",
            path=f"/jobs/{job_id}/data",
            expected_status=(200,),
            json_body={
                "vector_a": vector_a,
                "vector_b": vector_b,
            },
        )

        result = self._validate(
            InitializeResponse,
            payload,
        )

        self._validate_job_id(job_id, result.job_id)

        if result.vector_length != len(vector_a):
            raise self._contract_error(
                "Unexpected initialized vector length."
            )

        return result

    # --------------------------------------------------------
    # 4. Start Computation
    # --------------------------------------------------------

    def compute(
        self,
        job_id: UUID,
    ) -> ComputeResponse:
        payload = self._request(
            method="POST",
            path=f"/jobs/{job_id}/compute",
            expected_status=(200,),
        )

        result = self._validate(
            ComputeResponse,
            payload,
        )

        self._validate_job_id(job_id, result.job_id)

        if result.status != "COMPLETED":
            raise self._contract_error(
                "Computation did not return COMPLETED status."
            )

        return result

    # --------------------------------------------------------
    # 5. Return Results
    # --------------------------------------------------------

    def get_result(
        self,
        job_id: UUID,
    ) -> ResultResponse:
        payload = self._request(
            method="GET",
            path=f"/jobs/{job_id}/result",
            expected_status=(200,),
        )

        result = self._validate(
            ResultResponse,
            payload,
        )

        self._validate_job_id(job_id, result.job_id)

        return result

    # --------------------------------------------------------
    # 6. Cleanup Job
    # --------------------------------------------------------

    def cleanup(self, job_id: UUID) -> None:
        self._request(
            method="DELETE",
            path=f"/jobs/{job_id}",
            expected_status=(204,),
        )

    # --------------------------------------------------------
    # 7. Get Job Status
    # --------------------------------------------------------

    def get_job_status(
        self,
        job_id: UUID,
    ) -> JobStatusResponse:
        payload = self._request(
            method="GET",
            path=f"/jobs/{job_id}",
            expected_status=(200,),
        )

        result = self._validate(
            JobStatusResponse,
            payload,
        )

        self._validate_job_id(job_id, result.job_id)

        return result

    # --------------------------------------------------------
    # 8. Health Check
    # --------------------------------------------------------

    def health(self) -> ProviderHealthResponse:
        payload = self._request(
            method="GET",
            path="/health",
            expected_status=(200,),
        )

        return self._validate(
            ProviderHealthResponse,
            payload,
        )
