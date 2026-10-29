from fastapi import APIRouter, HTTPException, status

from weight_dynamics.api.dependencies import (
    CurrentUser,
    DatabaseSession,
    ResearchWeightForecastArtifact,
    WeightForecastArtifact,
)
from weight_dynamics.data_preparation.application_research_weight import (
    ResearchWeightSnapshotUnavailableError,
)
from weight_dynamics.data_preparation.research_weight_features import (
    ResearchWeightHistoryRequiredError,
)
from weight_dynamics.db.models import User
from weight_dynamics.modeling import (
    UnsupportedWeightForecastHorizonError,
    WeightForecastContractRequiredError,
    require_weight_forecast_training_contract,
    validate_weight_forecast_horizon,
)
from weight_dynamics.schemas import (
    WeightForecastFeatureImpactResponse,
    WeightForecastRequest,
    WeightForecastResponse,
)
from weight_dynamics.schemas.research_weight_forecast import ResearchWeightForecastResponse
from weight_dynamics.schemas.weight_forecast import WeightForecastContractResponse
from weight_dynamics.services import (
    WeightForecastHistoryRequiredError,
    WeightForecastService,
    WeightForecastUnavailableError,
)
from weight_dynamics.services.research_weight_forecast import ResearchWeightForecastService

router = APIRouter(
    prefix="/weight-forecasts",
    tags=["Weight Forecasts"],
)


def _timezone_name_for_user(user: User) -> str:
    """Return the profile timezone or UTC when no profile exists."""

    if user.profile is None:
        return "UTC"

    return user.profile.timezone


@router.post(
    "",
    response_model=WeightForecastResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": (
                "The requested horizon or weight history does not meet the model contract."
            ),
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": ("The configured forecast model or pipeline is unavailable."),
        },
    },
    summary="Create a current weight forecast",
)
def create_weight_forecast(
    request: WeightForecastRequest,
    current_user: CurrentUser,
    session: DatabaseSession,
    artifact: WeightForecastArtifact,
) -> WeightForecastResponse:
    """Create and explain one forecast for the authenticated user."""

    try:
        contract = require_weight_forecast_training_contract(artifact)
        validate_weight_forecast_horizon(contract, request.horizon_days)
        result = WeightForecastService(
            session,
            artifact,
        ).forecast(
            current_user.id,
            horizon_days=request.horizon_days,
            timezone_name=_timezone_name_for_user(current_user),
            explanation_top_n=request.explanation_top_n,
        )
    except WeightForecastContractRequiredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "forecast_contract_missing",
                "message": "Configured model must be rebuilt with an explicit training contract.",
            },
        ) from exc
    except UnsupportedWeightForecastHorizonError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "code": "unsupported_forecast_horizon",
                "requested_horizon_days": exc.requested_horizon_days,
                "supported_horizon_days": list(exc.supported_horizon_days),
            },
        ) from exc
    except WeightForecastHistoryRequiredError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "At least one weight measurement is required to create a forecast."
                if exc.minimum_weight_days == 1
                else {
                    "code": "weight_history_required",
                    "minimum_weight_days": exc.minimum_weight_days,
                }
            ),
        ) from exc
    except WeightForecastUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Weight forecast could not be created.",
        ) from exc

    explanation = result.explanations[0]

    return WeightForecastResponse(
        model_contract=WeightForecastContractResponse.model_validate(contract),
        artifact_format_version=result.artifact_format_version,
        model_kind=result.model_kind,
        explanation_top_n=result.top_n,
        feature_date=explanation.feature_date,
        target_date=explanation.target_date,
        horizon_days=explanation.horizon_days,
        predicted_weight_kg=explanation.predicted_weight_kg,
        reference_weight_kg=explanation.reference_weight_kg,
        prediction_change_from_reference_kg=(explanation.prediction_change_from_reference_kg),
        total_feature_impact_kg=(explanation.total_feature_impact_kg),
        interaction_residual_kg=(explanation.interaction_residual_kg),
        feature_impacts=[
            WeightForecastFeatureImpactResponse(
                feature_name=impact.feature_name,
                feature_value=impact.feature_value,
                impact_kg=impact.impact_kg,
                absolute_impact_kg=impact.absolute_impact_kg,
            )
            for impact in explanation.feature_impacts
        ],
    )


@router.post(
    "/research",
    response_model=ResearchWeightForecastResponse,
    summary="Create a research W forecast and Persistence comparison",
    responses={
        409: {"description": "A measurement changed during snapshot preparation; retry."},
        422: {"description": "Unsupported horizon or insufficient/recent weight history."},
        503: {"description": "Research model is not configured, unsupported or unavailable."},
    },
)
def create_research_weight_forecast(
    request: WeightForecastRequest,
    current_user: CurrentUser,
    session: DatabaseSession,
    artifact: ResearchWeightForecastArtifact,
) -> ResearchWeightForecastResponse:
    try:
        return ResearchWeightForecastService(session, artifact).forecast(
            current_user.id,
            horizon_days=request.horizon_days,
            timezone_name=_timezone_name_for_user(current_user),
            explanation_top_n=request.explanation_top_n,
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
    except ResearchWeightSnapshotUnavailableError as exc:
        raise HTTPException(
            status_code=409, detail={"code": "research_snapshot_changed_retry"}
        ) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=503, detail={"code": "research_forecast_unavailable"}
        ) from exc
