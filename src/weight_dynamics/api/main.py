from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Response returned by the API health endpoint."""

    status: Literal["ok"]
    service: str
    version: str


app = FastAPI(
    title="Weight Dynamics AI API",
    description=(
        "REST API for body-weight data management, forecasting, "
        "explainability, and personalized recommendations."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/api/openapi.json",
    openapi_tags=[
        {
            "name": "System",
            "description": "Service availability and technical status.",
        }
    ],
)


@app.get(
    "/api/v1/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Check API health",
)
async def health_check() -> HealthResponse:
    """Confirm that the API process is running and accepting requests."""

    return HealthResponse(
        status="ok",
        service="weight-dynamics-ai-api",
        version=app.version,
    )