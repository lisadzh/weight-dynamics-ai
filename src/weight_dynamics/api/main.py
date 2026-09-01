from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from weight_dynamics.core.config import get_settings


class HealthResponse(BaseModel):
    """Response returned by the API health endpoint."""

    status: Literal["ok"]
    service: str
    version: str


settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    description=(
        "REST API for body-weight data management, forecasting, "
        "explainability, and personalized recommendations."
    ),
    version=settings.app_version,
    debug=settings.debug,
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
    f"{settings.api_v1_prefix}/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Check API health",
)
async def health_check() -> HealthResponse:
    """Confirm that the API process is running and accepting requests."""

    return HealthResponse(
        status="ok",
        service="weight-dynamics-ai-api",
        version=settings.app_version,
    )