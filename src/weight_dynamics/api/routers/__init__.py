from weight_dynamics.api.routers.auth import router as auth_router
from weight_dynamics.api.routers.users import router as users_router
from weight_dynamics.api.routers.weight_measurements import (
    router as weight_measurements_router,
)

__all__ = [
    "auth_router",
    "users_router",
    "weight_measurements_router",
]
