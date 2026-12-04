from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from weight_dynamics.api.routers import (
    auth_router,
    daily_health_records_router,
    users_router,
    weight_forecasts_router,
    weight_measurements_router,
)
from weight_dynamics.api.routers.activity_imports import (
    router as activity_imports_router,
)
from weight_dynamics.api.routers.admin import router as admin_router
from weight_dynamics.api.routers.research_activity_forecasts import (
    router as research_activity_forecasts_router,
)
from weight_dynamics.api.routers.support import router as support_router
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
            "name": "Authentication",
            "description": "User registration and access token operations.",
        },
        {
            "name": "Users",
            "description": "Authenticated user account and profile operations.",
        },
        {
            "name": "Weight Measurements",
            "description": "Authenticated body-weight history operations.",
        },
        {
            "name": "Daily Health Records",
            "description": (
                "Authenticated nutrition, activity, sleep, hydration, "
                "and stress history operations."
            ),
        },
        {
            "name": "Weight Forecasts",
            "description": ("Authenticated model inference and local explanation operations."),
        },
        {
            "name": "System",
            "description": "Service availability and technical status.",
        },
    ],
)

app.include_router(
    auth_router,
    prefix=settings.api_v1_prefix,
)

app.include_router(
    users_router,
    prefix=settings.api_v1_prefix,
)

app.include_router(
    weight_measurements_router,
    prefix=settings.api_v1_prefix,
)

app.include_router(
    daily_health_records_router,
    prefix=settings.api_v1_prefix,
)

app.include_router(
    weight_forecasts_router,
    prefix=settings.api_v1_prefix,
)


app.include_router(activity_imports_router, prefix=settings.api_v1_prefix)
app.include_router(admin_router, prefix=settings.api_v1_prefix)
app.include_router(support_router, prefix=settings.api_v1_prefix)
app.include_router(research_activity_forecasts_router, prefix=settings.api_v1_prefix)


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
