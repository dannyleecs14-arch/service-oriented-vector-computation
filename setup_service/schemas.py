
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
# Service Contract Types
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

ComputationResult = Vector | FiniteFloat


# ============================================================
# Request Schema
# ============================================================

class ComputationRequest(BaseModel):
    """Request for a complete vector computation workflow."""

    model_config = ConfigDict(extra="forbid")

    operation: Operation
    vector_a: Vector
    vector_b: Vector

    @model_validator(mode="after")
    def validate_vector_lengths(self) -> Self:
        if len(self.vector_a) != len(self.vector_b):
            raise ValueError(
                "Vector A and Vector B must have the same length."
            )

        return self

    @property
    def vector_length(self) -> int:
        return len(self.vector_a)


# ============================================================
# Response Schema
# ============================================================

class ComputationResponse(BaseModel):
    """Result of a successfully completed computation workflow."""

    job_id: UUID
    status: Literal["COMPLETED"] = "COMPLETED"
    operation: Operation
    result: ComputationResult

    result_file: str = Field(min_length=1)
    attempts: int = Field(ge=1)
    cleanup_success: bool

    @model_validator(mode="after")
    def validate_result_type(self) -> Self:
        if self.operation == "dot":
            if isinstance(self.result, list):
                raise ValueError(
                    "Dot product must return a scalar result."
                )
        else:
            if not isinstance(self.result, list):
                raise ValueError(
                    "Add and multiply must return vector results."
                )

        return self


# ============================================================
# Error Schemas
# ============================================================

class ErrorDetail(BaseModel):
    """Structured service error information."""

    code: str
    message: str
    retryable: bool = False


class ErrorResponse(BaseModel):
    """Standard error response."""

    error: ErrorDetail


# ============================================================
# Management Schema
# ============================================================

class HealthResponse(BaseModel):
    """SetupComputation health status."""

    service: Literal["SetupComputation"] = "SetupComputation"
    status: Literal["UP"] = "UP"
