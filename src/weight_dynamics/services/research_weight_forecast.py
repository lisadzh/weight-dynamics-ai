"""Serve the exported W delta model from current user-owned measurement snapshots."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from uuid import UUID

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sqlalchemy.orm import Session

from weight_dynamics.data_preparation.application_research_weight import (
    ApplicationWeightSnapshot,
    build_application_research_weight_features,
)
from weight_dynamics.modeling.research_artifact import (
    ResearchForecastArtifact,
    predict_research_weight,
    research_input_vector,
    validate_research_artifact,
)
from weight_dynamics.modeling.training_contract import UnsupportedWeightForecastHorizonError
from weight_dynamics.repositories import WeightMeasurementRepository
from weight_dynamics.schemas.research_weight_forecast import (
    ResearchForecastPublicContract,
    ResearchWeightForecastResponse,
    ResearchWeightSensitivity,
)


def validate_serving_research_model(artifact: ResearchForecastArtifact) -> None:
    validate_research_artifact(artifact)
    contract = artifact.contract
    if (
        contract.source_kind,
        contract.feature_group,
        contract.activity_lag_days,
        contract.target_definition,
    ) != ("pmdata", "W", 0, "weight_change_from_latest_kg"):
        raise ValueError("Research endpoint supports only declared PMData W delta artifacts.")


class ResearchWeightForecastService:
    def __init__(
        self,
        session: Session,
        artifact: ResearchForecastArtifact,
        *,
        measurement_repository=None,
        clock: Callable[[], datetime] | None = None,
    ):
        self.artifact = artifact
        self.measurements = (
            measurement_repository
            if measurement_repository is not None
            else WeightMeasurementRepository(session)
        )
        self.clock = clock if clock is not None else lambda: datetime.now(UTC)

    def forecast(
        self,
        user_id: UUID,
        *,
        horizon_days: int,
        timezone_name: str = "UTC",
        explanation_top_n: int = 5,
    ) -> ResearchWeightForecastResponse:
        validate_serving_research_model(self.artifact)
        contract = self.artifact.contract
        if type(horizon_days) is not int or horizon_days != contract.horizon_days:
            raise UnsupportedWeightForecastHorizonError(horizon_days, (contract.horizon_days,))
        if type(explanation_top_n) is not int or not 1 <= explanation_top_n <= 184:
            raise ValueError("Invalid explanation count.")
        cutoff = self.clock()
        # Read the owner's complete current snapshot. Do not use the legacy
        # repository's exclusive measured_before filter for this inclusive cutoff.
        records = self.measurements.list_all_for_user(user_id)
        prepared = build_application_research_weight_features(
            [ApplicationWeightSnapshot.from_record(record) for record in records],
            user_id=user_id,
            cutoff=cutoff,
            timezone_name=timezone_name,
        )
        names = self.artifact.input_feature_names
        values = dict(zip(names, prepared.features.numeric_values(), strict=True))
        result = predict_research_weight(
            self.artifact, values, horizon_days=horizon_days, activity_lag_days=0
        )
        vector = research_input_vector(contract, values)
        medians = np.asarray(
            self.artifact.pipeline.named_steps["prepare"]
            .named_transformers_["original"]
            .named_steps["impute"]
            .statistics_,
            dtype=float,
        )
        if medians.shape != (6,) or not np.isfinite(medians).all():
            raise ValueError("Research explanation requires six finite training medians.")
        perturbed = np.repeat(vector, 6, axis=0)
        for index, reference in enumerate(medians):
            perturbed[index, index] = reference
        alternatives = np.asarray(self.artifact.pipeline.predict(perturbed), dtype=float)
        if alternatives.shape != (6,) or not np.isfinite(alternatives).all():
            raise ValueError("Invalid research sensitivity outputs.")
        # Explain delta only; keep the reconstruction's latest weight fixed.
        # These are local one-feature substitutions, not additive/causal SHAP values.
        impacts = [
            ResearchWeightSensitivity(
                feature_name=name,
                feature_value=values[name],
                reference_value=float(medians[index]),
                impact_kg=result.model_output - float(alternatives[index]),
            )
            for index, name in enumerate(names)
        ]
        impacts.sort(key=lambda row: abs(row.impact_kg), reverse=True)
        first = prepared.daily_rows[-1].record_date
        return ResearchWeightForecastResponse(
            model_contract=ResearchForecastPublicContract(source_name=contract.source_name),
            model_kind="random_forest"
            if isinstance(self.artifact.pipeline.named_steps["model"], RandomForestRegressor)
            else "ridge",
            generated_at=prepared.cutoff,
            feature_date=first,
            target_date=first + timedelta(days=horizon_days),
            horizon_days=horizon_days,
            predicted_weight_kg=result.predicted_weight_kg,
            persistence_weight_kg=result.persistence_weight_kg,
            prediction_change_from_latest_kg=result.predicted_change_from_latest_kg,
            observed_weight_days_14=prepared.features.observed_weight_days_14,
            latest_weight_age_days=prepared.features.latest_weight_age_days,
            feature_impacts=impacts[: min(explanation_top_n, 6)],
        )
