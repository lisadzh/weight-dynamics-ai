from weight_dynamics.api.routers.auth import router as auth_router
from weight_dynamics.api.routers.daily_health_records import (
    router as daily_health_records_router,
)
from weight_dynamics.api.routers.users import router as users_router
from weight_dynamics.api.routers.weight_forecasts import (
    router as weight_forecasts_router,
)
from weight_dynamics.api.routers.weight_measurements import (
    router as weight_measurements_router,
)

__all__ = [
    "auth_router",
    "daily_health_records_router",
    "users_router",
    "weight_measurements_router",
    "weight_forecasts_router",
]
