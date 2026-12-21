
import numpy as np

from .schemas import Operation, VectorResult


# ============================================================
# Computation exception
# ============================================================

class ComputationError(Exception):
    pass


# ============================================================
# V04 - Vector computation
# ============================================================

def compute(
    operation: Operation,
    vector_a: list[float],
    vector_b: list[float],
) -> VectorResult:

    try:
        a = np.asarray(vector_a, dtype=np.float64)
        b = np.asarray(vector_b, dtype=np.float64)

        # Validate vector dimensions.
        if a.ndim != 1 or b.ndim != 1:
            raise ComputationError(
                "Inputs must be one-dimensional vectors."
            )

        # Validate vector lengths.
        if a.size == 0 or a.shape != b.shape:
            raise ComputationError(
                "Vectors must have the same non-zero length."
            )

        # Validate input values.
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ComputationError(
                "Input vectors must contain finite values."
            )

        # Execute the requested vector operation.
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
            under="ignore",
        ):

            if operation == "add":
                result = np.add(a, b)

            elif operation == "multiply":
                result = np.multiply(a, b)

            elif operation == "dot":
                result = np.dot(a, b)

            else:
                raise ComputationError(
                    f"Unsupported operation: {operation}"
                )

        # Validate the computation result.
        if not np.isfinite(result).all():
            raise ComputationError(
                "Computation produced a non-finite result."
            )

        # Convert NumPy values into JSON-compatible Python values.
        if operation == "dot":
            return float(result)

        return result.tolist()

    except (FloatingPointError, OverflowError) as exc:
        raise ComputationError(
            "Numerical overflow or invalid computation."
        ) from exc

    except (ValueError, TypeError) as exc:
        raise ComputationError(
            "Invalid vector data."
        ) from exc
