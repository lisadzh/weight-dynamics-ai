from fastapi import APIRouter, HTTPException, Response

from weight_dynamics.api.dependencies import CurrentUser, DatabaseSession
from weight_dynamics.api.research_activity_dependencies import ResearchActivityForecastArtifact
from weight_dynamics.data_preparation.application_research_weight import (
    ResearchWeightSnapshotUnavailableError,
)
from weight_dynamics.data_preparation.research_weight_features import (
    ResearchWeightHistoryRequiredError,
)
from weight_dynamics.modeling.training_contract import UnsupportedWeightForecastHorizonError
from weight_dynamics.schemas.research_activity_forecast import (
    ResearchActivityForecastRequest,
    ResearchActivityForecastResponse,
)
from weight_dynamics.services.research_activity_forecast import (
    ResearchActivityForecastService,
    ResearchActivityHistoryRequiredError,
)

router = APIRouter(prefix="/weight-forecasts", tags=["Weight Forecasts"])


@router.post(
    "/research-activity",
    response_model=ResearchActivityForecastResponse,
    summary="Create a source-specific research WA forecast and Persistence comparison",
    responses={
        409: {"description": "A measurement snapshot changed; retry."},
        422: {"description": "Unsupported horizon or insufficient matching history."},
        503: {"description": "The research activity model or input is unavailable."},
    },
)
def create_research_activity_forecast(
    request: ResearchActivityForecastRequest,
    current_user: CurrentUser,
    session: DatabaseSession,
    artifact: ResearchActivityForecastArtifact,
    response: Response,
) -> ResearchActivityForecastResponse:
    try:
        result = ResearchActivityForecastService(session, artifact).forecast(
            current_user.id,
            horizon_days=request.horizon_days,
            source_kind=request.source_kind,
            source_name=request.source_name,
            timezone_name=current_user.profile.timezone if current_user.profile else "UTC",
        )
    except UnsupportedWeightForecastHorizonError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "unsupported_forecast_horizon",
                "supported_horizon_days": list(exc.supported_horizon_days),
            },
        ) from exc
    except ResearchWeightHistoryRequiredError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "research_weight_history_required",
                "minimum_weight_days": 5,
                "weight_window_days": 14,
                "maximum_weight_age_days": 7,
            },
        ) from exc
    except ResearchActivityHistoryRequiredError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "research_activity_history_required",
                "minimum_activity_days_per_mean": 5,
                "minimum_ready_activity_categories": 1,
                "message": "No qualifying activity mean for the selected source and profile timezone.",
            },
        ) from exc
    except ResearchWeightSnapshotUnavailableError as exc:
        raise HTTPException(
            status_code=409, detail={"code": "research_snapshot_changed_retry"}
        ) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=503, detail={"code": "research_activity_forecast_unavailable"}
        ) from exc
    response.headers["Cache-Control"] = "no-store"
    return result
