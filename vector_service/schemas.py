
from enum import StrEnum
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    model_validator,
)


# ============================================================
# Constants and common types
# ============================================================

MAX_VECTOR_LENGTH = 10_000

Operation = Literal["add", "multiply", "dot"]

Vector = Annotated[
    list[FiniteFloat],
    Field(
        min_length=1,
        max_length=MAX_VECTOR_LENGTH,
    ),
]

VectorResult = list[FiniteFloat] | FiniteFloat


# ============================================================
# Job states
# ============================================================

class JobStatus(StrEnum):
    ALLOCATED = "ALLOCATED"
    INITIALIZED = "INITIALIZED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


# ============================================================
# Request models
# ============================================================

class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AllocateRequest(RequestModel):
    job_id: UUID
    operation: Operation
    vector_length: int = Field(
        ge=1,
        le=MAX_VECTOR_LENGTH,
        strict=True,
    )


class InitializeRequest(RequestModel):
    vector_a: Vector
    vector_b: Vector

    @model_validator(mode="after")
    def validate_vector_lengths(self) -> Self:
        if len(self.vector_a) != len(self.vector_b):
            raise ValueError(
                "Vector A and Vector B must have the same length."
            )

        return self


# ============================================================
# Response models
# ============================================================

class AvailabilityResponse(BaseModel):
    available: bool
    total_processors: int
    available_processors: int


class JobResponse(BaseModel):
    job_id: UUID
    processor_id: int
    status: JobStatus


class InitializeResponse(BaseModel):
    job_id: UUID
    status: JobStatus
    vector_length: int


class ComputeResponse(BaseModel):
    job_id: UUID
    status: JobStatus


class ResultResponse(BaseModel):
    job_id: UUID
    status: JobStatus
    operation: Operation
    result: VectorResult


class JobStatusResponse(BaseModel):
    job_id: UUID
    status: JobStatus
    processor_id: int
    operation: Operation


class HealthResponse(BaseModel):
    service: str
    status: Literal["UP"] = "UP"
