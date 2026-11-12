from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from math import isfinite
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from weight_dynamics.data_preparation import (
    WeightObservation,
    build_daily_dataset,
    build_daily_health_series,
    build_daily_weight_series,
    build_weight_forecast_dataset,
)
from weight_dynamics.db.models import User, WeightMeasurement
from weight_dynamics.modeling import (
    RandomForestConfiguration,
    WeightForecastTrainingContract,
    build_weight_forecast_model_artifact,
    build_weight_forecast_model_matrix,
    load_weight_forecast_model_artifact,
    preprocess_weight_forecast_split,
    save_weight_forecast_model_artifact,
    select_weight_forecast_model,
    split_weight_forecast_matrix,
    train_weight_forecast_baselines,
    train_weight_forecast_random_forest,
)
from weight_dynamics.services import WeightForecastService

pytestmark = pytest.mark.integration

FIRST_TIME = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
HISTORY_DAYS = 90
HORIZON_DAYS = 7
TOP_N = 5


def test_stored_history_produces_forecast_with_persisted_model(
    db_session: Session,
    tmp_path: Path,
) -> None:
    """Exercise preparation, training, persistence, and service inference."""

    user = User(
        email="forecast.pipeline@example.com",
        password_hash="test-password-hash",
    )
    db_session.add(user)
    db_session.flush()

    observations = []

    for day_offset in range(HISTORY_DAYS):
        measured_at = FIRST_TIME + timedelta(days=day_offset)
        weight_kg = (
            Decimal("76.00")
            - Decimal(day_offset) * Decimal("0.02")
            + Decimal(day_offset % 5) * Decimal("0.03")
        )

        observations.append(
            WeightObservation(
                user_id=user.id,
                measured_at=measured_at,
                weight_kg=weight_kg,
            )
        )
        db_session.add(
            WeightMeasurement(
                user_id=user.id,
                measured_at=measured_at,
                weight_kg=weight_kg,
            )
        )

    db_session.flush()

    first_date = FIRST_TIME.date()
    last_history_date = first_date + timedelta(days=HISTORY_DAYS - 1)

    weight_rows = build_daily_weight_series(
        observations,
        user_id=user.id,
        date_from=first_date,
        date_to=last_history_date,
        timezone_name="UTC",
    )
    health_rows = build_daily_health_series(
        [],
        user_id=user.id,
        date_from=first_date,
        date_to=last_history_date,
    )
    daily_rows = build_daily_dataset(
        weight_rows,
        health_rows,
        user_id=user.id,
    )
    forecast_rows = build_weight_forecast_dataset(
        daily_rows,
        user_id=user.id,
        horizon_days=HORIZON_DAYS,
    )
    matrix = build_weight_forecast_model_matrix(forecast_rows)
    temporal_split = split_weight_forecast_matrix(
        matrix,
        validation_start_date=first_date + timedelta(days=40),
        test_start_date=first_date + timedelta(days=65),
    )
    prepared_split = preprocess_weight_forecast_split(temporal_split)

    baselines = train_weight_forecast_baselines(
        prepared_split,
        ridge_alphas=(0.1, 1.0),
    )
    random_forest = train_weight_forecast_random_forest(
        prepared_split,
        configurations=(
            RandomForestConfiguration(
                n_estimators=8,
                max_depth=3,
                min_samples_leaf=1,
                max_features=0.75,
            ),
        ),
    )
    selection = select_weight_forecast_model(
        baselines,
        random_forest,
    )
    # These rows are generated above; declare their actual synthetic source.
    source_bytes = "\n".join(
        f"{row.measured_at.isoformat()},{row.weight_kg}" for row in observations
    ).encode("utf-8")
    training_contract = WeightForecastTrainingContract(
        source_kind="synthetic",
        source_name="integration_synthetic_weight_history_v1",
        source_sha256=sha256(source_bytes).hexdigest(),
        supported_horizon_days=(HORIZON_DAYS,),
    )
    artifact = build_weight_forecast_model_artifact(
        selection,
        training_contract=training_contract,
    )

    artifact_path = save_weight_forecast_model_artifact(
        artifact,
        tmp_path / "weight_forecast.joblib",
    )
    loaded_artifact = load_weight_forecast_model_artifact(artifact_path)

    # Forecast the day after the last measurement, with no known future target.
    current_time = FIRST_TIME + timedelta(
        days=HISTORY_DAYS,
        hours=4,
    )

    original_result = WeightForecastService(
        db_session,
        artifact,
        clock=lambda: current_time,
    ).forecast(
        user.id,
        horizon_days=HORIZON_DAYS,
        explanation_top_n=TOP_N,
    )
    loaded_result = WeightForecastService(
        db_session,
        loaded_artifact,
        clock=lambda: current_time,
    ).forecast(
        user.id,
        horizon_days=HORIZON_DAYS,
        explanation_top_n=TOP_N,
    )

    assert artifact_path.is_file()
    assert loaded_artifact is not artifact
    assert artifact.training_contract == training_contract
    assert loaded_artifact.training_contract == training_contract
    assert loaded_result == original_result
    assert loaded_result.model_kind is selection.selected_model_kind
    assert loaded_result.artifact_format_version == artifact.format_version
    assert loaded_result.top_n == TOP_N
    assert len(loaded_result.explanations) == 1

    explanation = loaded_result.explanations[0]

    assert explanation.user_id == user.id
    assert explanation.feature_date == current_time.date()
    assert explanation.target_date == (current_time.date() + timedelta(days=HORIZON_DAYS))
    assert explanation.horizon_days == HORIZON_DAYS
    assert isfinite(explanation.predicted_weight_kg)
    assert explanation.predicted_weight_kg > 0.0
    assert len(explanation.feature_impacts) == TOP_N

    assert explanation.predicted_weight_kg == pytest.approx(
        explanation.reference_weight_kg
        + explanation.total_feature_impact_kg
        + explanation.interaction_residual_kg
    )
    assert all(
        isfinite(impact.feature_value)
        and isfinite(impact.impact_kg)
        and isfinite(impact.absolute_impact_kg)
        for impact in explanation.feature_impacts
    )
