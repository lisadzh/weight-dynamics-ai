"""Serve a declared WA delta artifact using one cutoff for weight and activity."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from uuid import UUID

from sklearn.ensemble import RandomForestRegressor
from sqlalchemy.orm import Session

from weight_dynamics.data_preparation.application_research_activity import (
    activity_window,
    build_application_research_activity_features,
)
from weight_dynamics.data_preparation.application_research_weight import (
    ApplicationWeightSnapshot,
    build_application_research_weight_features,
)
from weight_dynamics.data_preparation.research_weight_features import RESEARCH_WEIGHT_FEATURE_NAMES
from weight_dynamics.modeling.research_artifact import (
    ResearchForecastArtifact,
    predict_research_weight,
    validate_research_artifact,
)
from weight_dynamics.modeling.training_contract import UnsupportedWeightForecastHorizonError
from weight_dynamics.repositories import WeightMeasurementRepository
from weight_dynamics.repositories.activity_import import ActivityImportRepository
from weight_dynamics.schemas.research_activity_forecast import (
    ActivityForecastPublicContract,
    ForecastActivityContext,
    ResearchActivityForecastResponse,
)
from weight_dynamics.schemas.research_activity_preview import ResearchActivityValues


class ResearchActivityHistoryRequiredError(ValueError):
    """No category has five observed days in the trained activity window."""


def validate_serving_activity_model(artifact: ResearchForecastArtifact) -> None:
    validate_research_artifact(artifact)
    contract = artifact.contract
    if (contract.source_kind, contract.feature_group, contract.target_definition) != (
        "pmdata",
        "WA",
        "weight_change_from_latest_kg",
    ):
        raise ValueError("Activity endpoint requires a declared PMData WA delta artifact.")


class ResearchActivityForecastService:
    def __init__(
        self,
        session: Session,
        artifact: ResearchForecastArtifact,
        *,
        measurement_repository=None,
        activity_repository=None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.artifact = artifact
        self.measurements = (
            measurement_repository
            if measurement_repository is not None
            else WeightMeasurementRepository(session)
        )
        self.activity = (
            activity_repository
            if activity_repository is not None
            else ActivityImportRepository(session)
        )
        self.clock = clock if clock is not None else lambda: datetime.now(UTC)

    def forecast(
        self,
        user_id: UUID,
        *,
        horizon_days: int,
        source_name: str,
        source_kind: str = "wearable_export",
        timezone_name: str = "UTC",
    ) -> ResearchActivityForecastResponse:
        validate_serving_activity_model(self.artifact)
        contract = self.artifact.contract
        if type(horizon_days) is not int or horizon_days != contract.horizon_days:
            raise UnsupportedWeightForecastHorizonError(horizon_days, (contract.horizon_days,))
        if source_kind not in ("wearable_export", "synthetic_demo"):
            raise ValueError("Unsupported activity source.")
        if not isinstance(source_name, str) or not source_name.strip() or len(source_name) > 120:
            raise ValueError("Choose an exact activity source name.")
        cutoff = self.clock()
        # Validate the clock and source timezone before querying either repository.
        activity_window(
            cutoff=cutoff, timezone_name=timezone_name, lag_days=contract.activity_lag_days
        )
        weight = build_application_research_weight_features(
            [
                ApplicationWeightSnapshot.from_record(record)
                for record in self.measurements.list_all_for_user(user_id)
            ],
            user_id=user_id,
            cutoff=cutoff,
            timezone_name=timezone_name,
        )
        activity = build_application_research_activity_features(
            self.activity.feature_snapshots(
                user_id,
                cutoff=cutoff,
                timezone_name=timezone_name,
                source_kind=source_kind,
                source_name=source_name,
                lag_days=contract.activity_lag_days,
            ),
            user_id=user_id,
            cutoff=cutoff,
            timezone_name=timezone_name,
            source_kind=source_kind,
            source_name=source_name,
            lag_days=contract.activity_lag_days,
        )
        activity_values = activity.numeric_values()
        missing = [
            name
            for name, value in activity_values.items()
            if name.endswith("_mean_7") and value is None
        ]
        if len(missing) == 4:
            raise ResearchActivityHistoryRequiredError(
                "One activity category needs at least five observed days."
            )
        # Map by name. A8 is interleaved, whereas WA14 uses W + means + counts.
        values = dict(
            zip(RESEARCH_WEIGHT_FEATURE_NAMES, weight.features.numeric_values(), strict=True)
        )
        values.update(activity_values)
        result = predict_research_weight(
            self.artifact,
            values,
            horizon_days=horizon_days,
            activity_lag_days=contract.activity_lag_days,
        )
        origin = weight.daily_rows[-1].record_date
        return ResearchActivityForecastResponse(
            model_contract=ActivityForecastPublicContract(
                source_name=contract.source_name, activity_lag_days=contract.activity_lag_days
            ),
            model_kind="random_forest"
            if isinstance(self.artifact.pipeline.named_steps["model"], RandomForestRegressor)
            else "ridge",
            generated_at=weight.cutoff,
            feature_date=origin,
            target_date=origin + timedelta(days=horizon_days),
            horizon_days=horizon_days,
            predicted_weight_kg=result.predicted_weight_kg,
            persistence_weight_kg=result.persistence_weight_kg,
            prediction_change_from_latest_kg=result.predicted_change_from_latest_kg,
            observed_weight_days_14=weight.features.observed_weight_days_14,
            latest_weight_age_days=weight.features.latest_weight_age_days,
            activity_context=ForecastActivityContext(
                source_kind=activity.source_kind,
                source_name=activity.source_name,
                timezone_name=activity.timezone_name,
                window_start=activity.window_start,
                window_end=activity.window_end,
                observed_calendar_days=activity.observed_calendar_days,
                used_import_ids=list(activity.used_import_ids),
                has_complete_means=not missing,
                missing_activity_mean_features=missing,
                features=ResearchActivityValues.model_validate(activity_values),
            ),
        )
