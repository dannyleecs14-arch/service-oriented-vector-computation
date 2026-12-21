# Service-Oriented Vector Computation System

![Python](https://img.shields.io/badge/Python-3.12.10-blue)
![Framework](https://img.shields.io/badge/Framework-FastAPI-009688)
![Architecture](https://img.shields.io/badge/Architecture-SOA-blueviolet)
![Tests](https://img.shields.io/badge/Tests-135%20passed-brightgreen)
![Integration](https://img.shields.io/badge/Integration-12%2F12-brightgreen)

## Overview

This project implements a service-oriented vector computation
system based on the SetupComputation and VectorProcService
workflows presented in Ian Sommerville's Software Engineering,
10th Edition, Chapter 18.

The system demonstrates service composition, processor resource
management, remote computation, bounded retries, failure handling,
result persistence, and service recovery.

Developed as an academic assignment for the Service-Oriented
Architecture course at National Yang Ming Chiao Tung University
(NYCU), course number 1151.535521.

## Key Features

- Two independently running HTTP services.
- REST-style APIs with JSON request and response bodies.
- Centralized workflow orchestration.
- Thread-safe simulated processor allocation.
- Vector addition, element-wise multiplication, and dot product.
- Explicit job lifecycle management.
- Bounded retries and service failure recovery.
- Local JSON result persistence.
- Resource cleanup and structured error responses.
- Interactive OpenAPI documentation.
- 135 automated tests and 12 integration checks.

## System Architecture

```mermaid
flowchart TD
    A[Client Application]
    B[SetupComputation - Port 8000]
    C[Workflow Orchestrator]
    D[Retry and Recovery]
    E[HTTP Service Client]
    F[VectorProcService - Port 8001]
    G[Resource Manager]
    H[NumPy Computation]
    I[(Local JSON Results)]

    A -->|HTTP JSON| B
    B --> C
    C --> D
    C --> E
    E <-->|HTTP JSON| F
    F --> G
    F --> H
    C --> I
```

### Service Responsibilities

| Service | Port | Responsibility |
| --- | --- | --- |
| SetupComputation | 8000 | Workflow orchestration, retries, result storage |
| VectorProcService | 8001 | Resource allocation, initialization, computation |

The services communicate through HTTP and JSON rather than
directly importing each other's implementation modules.

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python 3.12.10 | Programming language |
| FastAPI | HTTP API framework |
| Uvicorn | ASGI server |
| Pydantic | Data validation |
| NumPy | Vector computation |
| Requests | Inter-service HTTP communication |
| pytest | Automated testing |
| HTTPX | API testing through TestClient |
| JSON | Result persistence |
| Git | Version control |

## Project Structure

```text
.
|-- vector_service/
|   |-- __init__.py
|   |-- schemas.py
|   |-- resource_manager.py
|   |-- operations.py
|   `-- main.py
|-- setup_service/
|   |-- __init__.py
|   |-- schemas.py
|   |-- service_client.py
|   |-- workflow.py
|   `-- main.py
|-- tests/
|   |-- test_resource_manager.py
|   |-- test_operations.py
|   |-- test_vector_api.py
|   |-- test_setup_schemas.py
|   |-- test_service_client.py
|   |-- test_workflow.py
|   `-- test_setup_api.py
|-- results/              # Generated at runtime
|-- .gitignore
|-- requirements.txt
`-- README.md
```

## Installation

### Prerequisites

- Python 3.12 (tested with Python 3.12.10)
- Git
- Windows PowerShell or a compatible terminal

After cloning the repository, open a terminal in the project root.

### Create a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
python -m pip install -r requirements.txt
python -m pip check
```

## Running the Services

Open two terminals in the project root and activate the
virtual environment in both terminals.

### Terminal A: VectorProcService

```powershell
python -m uvicorn vector_service.main:app --host 127.0.0.1 --port 8001 --workers 1
```

### Terminal B: SetupComputation

```powershell
python -m uvicorn setup_service.main:app --host 127.0.0.1 --port 8000 --workers 1
```

### Interactive API Documentation

| Service | Swagger UI | OpenAPI Schema |
| --- | --- | --- |
| Provider | http://127.0.0.1:8001/docs | http://127.0.0.1:8001/openapi.json |
| Consumer | http://127.0.0.1:8000/docs | http://127.0.0.1:8000/openapi.json |

### Health Checks

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8001/availability
```

The default provider configuration contains two simulated
processors.

## Configuration

The consumer supports the following environment variables.

| Variable | Default |
| --- | --- |
| VECTOR_SERVICE_URL | http://127.0.0.1:8001 |
| RESULT_DIR | results |

Example:

```powershell
$env:VECTOR_SERVICE_URL = "http://127.0.0.1:8001"
$env:RESULT_DIR = "results"
```

Set these variables before starting SetupComputation.

## Supported Operations

For vectors A = [1, 2, 3] and B = [4, 5, 6]:

| Operation | Description | Result |
| --- | --- | --- |
| add | Element-wise addition | [5, 7, 9] |
| multiply | Element-wise multiplication | [4, 10, 18] |
| dot | Dot product | 32 |

## Usage Example

Submit a computation request to SetupComputation.

```powershell
$body = @{
    operation = "add"
    vector_a = @(1, 2, 3)
    vector_b = @(4, 5, 6)
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/computations" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body |
    ConvertTo-Json -Depth 5
```

Illustrative response:

```json
{
  "job_id": "00000000-0000-4000-8000-000000000001",
  "status": "COMPLETED",
  "operation": "add",
  "result": [5.0, 7.0, 9.0],
  "result_file": "results/00000000-0000-4000-8000-000000000001.json",
  "attempts": 1,
  "cleanup_success": true
}
```

Actual job identifiers are generated dynamically.

## API Reference

### SetupComputation

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | /health | Consumer liveness |
| POST | /computations | Execute a complete workflow |

### VectorProcService

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | /health | Provider liveness |
| GET | /availability | Check processor availability |
| POST | /jobs | Allocate a processor |
| PUT | /jobs/{job_id}/data | Initialize vector data |
| POST | /jobs/{job_id}/compute | Execute computation |
| GET | /jobs/{job_id}/result | Retrieve computation result |
| GET | /jobs/{job_id} | Retrieve job status |
| DELETE | /jobs/{job_id} | Clean up a job |

## Workflow Composition

```mermaid
flowchart TD
    A[Receive computation request] --> B[Check availability]
    B --> C{Processor available?}
    C -->|No| D{Retry budget remaining?}
    D -->|Yes| E[Wait and retry]
    E --> B
    D -->|No| F[Report failure]
    C -->|Yes| G[Allocate processor]
    G --> H[Initialize vector data]
    H --> I[Execute computation]
    I --> J[Retrieve result]
    J --> K[Store result locally]
    K --> L[Clean up remote job]
    L --> M[Report completion]
```

This diagram illustrates the primary execution path and
processor-availability retry branch. Additional failure recovery
and cleanup logic is implemented in the workflow module.

The original data-download step is implemented as an HTTP
data-transfer operation from the consumer to the provider.

## Job State Machine

```mermaid
stateDiagram-v2
    [*] --> ALLOCATED
    ALLOCATED --> INITIALIZED
    INITIALIZED --> RUNNING
    RUNNING --> COMPLETED
    RUNNING --> FAILED
    ALLOCATED --> [*]: Cleanup
    INITIALIZED --> [*]: Cleanup
    COMPLETED --> [*]: Cleanup
    FAILED --> [*]: Cleanup
```

Processors are released when computation completes or fails.
Cleanup removes the corresponding job record.

## Retry and Recovery Policy

| Parameter | Default |
| --- | --- |
| Maximum workflow attempts | 3 |
| Workflow retry delay | 1 second |
| HTTP connection timeout | 2 seconds |
| HTTP read timeout | 5 seconds |
| Maximum recovery checks | 3 |
| Recovery delay | 0.5 seconds |
| Maximum cleanup attempts | 2 |

The consumer may restart a workflow before computation begins
when the failure is retryable and cleanup conditions permit it.

Once computation has started, recovery uses the existing job
identifier rather than blindly creating another job.

If the computation outcome cannot be determined, the consumer
reports an explicit error instead of guaranteeing exactly-once
execution.

## Error Handling

| HTTP Status | Representative Error |
| --- | --- |
| 422 | VALIDATION_ERROR |
| 500 | COMPUTATION_FAILED |
| 500 | RESULT_STORAGE_FAILED |
| 502 | UPSTREAM_SERVICE_ERROR |
| 503 | NO_PROCESSOR_AVAILABLE |
| 503 | SERVICE_UNAVAILABLE |
| 504 | UPSTREAM_TIMEOUT |
| 504 | COMPUTATION_OUTCOME_UNKNOWN |

Example:

```json
{
  "error": {
    "code": "NO_PROCESSOR_AVAILABLE",
    "message": "No processor is currently available.",
    "retryable": true
  }
}
```

## Result Persistence

Successful results are stored in:

```text
results/<job_id>.json
```

The consumer writes results to a temporary file before replacing
the final destination file.

Generated results are excluded from Git version control.
The result directory is created automatically when required.

## Automated Testing

Run the complete test suite:

```powershell
python -m pytest -q
```

### Verified Test Results

| Test Category | Passed |
| --- | ---: |
| Resource Manager | 14 |
| Vector Operations | 13 |
| Provider API | 15 |
| Consumer Schemas | 28 |
| Service Client | 25 |
| Workflow | 19 |
| Consumer API | 21 |
| **Total** | **135** |

Final recorded regression result on December 21, 2026:

```text
135 passed, 1 warning in 0.92s
```

The execution time is an observed test result, not a
performance guarantee.

## Integration Testing

| ID | Test Scenario | Result |
| --- | --- | --- |
| IT-01 | Environment baseline | PASS |
| IT-02 | Vector addition | PASS |
| IT-03 | Element-wise multiplication | PASS |
| IT-04 | Dot product | PASS |
| IT-05 | Result persistence | PASS |
| IT-06 | Invalid request handling | PASS* |
| IT-07 | Processor exhaustion | PASS |
| IT-08 | Processor availability recovery | PASS |
| IT-09 | Computation failure and cleanup | PASS |
| IT-10 | Provider unavailable | PASS |
| IT-11 | Provider restart and recovery | PASS |
| IT-12 | Final regression | PASS |

*IT-06 passed functional assertions, but some server log
evidence was not fully collected.

### Selected Observed Results

| Scenario | HTTP | Attempts | Outcome |
| --- | ---: | ---: | --- |
| Processor exhaustion | 503 | 3 | Controlled failure |
| Processor recovery | 200 | 2 | Successful computation |
| Numerical overflow | 500 | 1 | Failure and cleanup |
| Provider unavailable | 504 | 3 | Retry exhaustion |
| Recovery during retry | 200 | 3 | Successful computation |
| Provider restarted | 200 | 1 | Dot product = 32 |

The persistent provider outage test completed in 8.031 seconds.
A supplementary test demonstrated recovery during the third
workflow attempt in 6.562 seconds.

Final regression checks confirmed:

- Both services operational.
- Two of two processors available.
- No broken Python dependencies.
- All 19 existing result files unchanged by SHA256 comparison.
- No temporary result files remaining.

The original 17-file hash baseline from an interrupted test
was not retained. Subsequent formal tests verified an 18-file
baseline, followed by the final 19-file regression snapshot.

## Demonstration

1. Start both services.
2. Open their Swagger UI pages.
3. Submit a vector addition request.
4. Inspect provider and consumer workflow logs.
5. Stop VectorProcService using Ctrl+C.
6. Submit another computation request.
7. Wait for the consumer to return HTTP 503 or 504.
8. Restart VectorProcService.
9. Submit a new dot product request.
10. Verify the result, cleanup, and processor availability.

Do not restart the provider before the outage request finishes
when demonstrating retry exhaustion.

## Known Limitations

- Processors represent simulated resources rather than physical
  distributed computing nodes.
- Service discovery uses a configured URL instead of a dynamic
  service registry.
- Provider job state is stored in memory.
- Provider state does not survive process restarts.
- Automatic job expiration and distributed coordination are
  not implemented.
- Exactly-once distributed execution is not guaranteed.
- Testing focuses on localhost and single-worker deployment.
- Large-scale performance and code coverage were not measured.
- Authentication and production deployment security are outside
  the scope of this academic prototype.
- One StarletteDeprecationWarning related to TestClient and HTTPX
  remains in the tested dependency environment.

## References

1. Sommerville, I. (2016). Software Engineering (10th ed.).
   Pearson. Chapter 18, Service-Oriented Software Engineering,
   Section 18.4, Figure 18.16.
2. [FastAPI Documentation](https://fastapi.tiangolo.com/)
3. [Python Documentation](https://docs.python.org/3/)
4. [NumPy Documentation](https://numpy.org/doc/)
5. [Requests Documentation](https://requests.readthedocs.io/)
6. [pytest Documentation](https://docs.pytest.org/)

## Academic Context

This repository contains an educational implementation of
service-oriented software engineering concepts.

It is an academic prototype rather than a production-ready
distributed computing platform.
