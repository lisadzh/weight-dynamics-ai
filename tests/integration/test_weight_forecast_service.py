from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from sqlalchemy.orm import Session

import weight_dynamics.services.weight_forecast as forecast_module
from weight_dynamics.db.models import (
    DailyHealthRecord,
    User,
    WeightMeasurement,
)
from weight_dynamics.modeling import (
    WeightForecastExplanationResult,
    WeightForecastModelArtifact,
    WeightForecastModelKind,
    WeightForecastModelMatrix,
    WeightForecastPredictionExplanation,
    WeightForecastTrainingContract,
)
from weight_dynamics.services import (
    WeightForecastHistoryRequiredError,
    WeightForecastService,
    WeightForecastUnavailableError,
)

pytestmark = pytest.mark.integration

FIXED_NOW = datetime(2026, 9, 10, 12, 0, tzinfo=UTC)


@pytest.fixture
def artifact() -> WeightForecastModelArtifact:
    """Provide an opaque artifact because the final model call is replaced."""

    return cast(
        WeightForecastModelArtifact,
        SimpleNamespace(
            training_contract=WeightForecastTrainingContract(
                source_kind="synthetic",
                source_name="service_test_fixture",
                source_sha256="a" * 64,
                supported_horizon_days=(1, 2, 7, 14),
            )
        ),
    )


def create_user(
    session: Session,
    *,
    email: str,
) -> User:
    """Create a user for a forecast service test."""

    user = User(
        email=email,
        password_hash="test-password-hash",
    )
    session.add(user)
    session.flush()

    return user


def add_measurement(
    session: Session,
    *,
    user: User,
    measured_at: datetime,
    weight_kg: str,
) -> WeightMeasurement:
    """Add one stored weight measurement."""

    measurement = WeightMeasurement(
        user_id=user.id,
        measured_at=measured_at,
        weight_kg=Decimal(weight_kg),
    )
    session.add(measurement)
    session.flush()

    return measurement


def add_health_record(
    session: Session,
    *,
    user: User,
    record_date: date,
    steps: int,
) -> DailyHealthRecord:
    """Add one stored daily health record."""

    record = DailyHealthRecord(
        user_id=user.id,
        record_date=record_date,
        steps=steps,
    )
    session.add(record)
    session.flush()

    return record


def install_fake_explainer(
    monkeypatch: pytest.MonkeyPatch,
    *,
    expected_artifact: WeightForecastModelArtifact,
    captured: dict[str, object],
) -> None:
    """Replace only the final model explanation call."""

    def fake_explain(
        matrix: WeightForecastModelMatrix,
        *,
        artifact: WeightForecastModelArtifact,
        top_n: int,
    ) -> WeightForecastExplanationResult:
        assert artifact is expected_artifact

        captured["matrix"] = matrix
        captured["top_n"] = top_n

        sample = matrix.samples[0]
        explanation = WeightForecastPredictionExplanation(
            user_id=sample.user_id,
            feature_date=sample.feature_date,
            target_date=sample.target_date,
            horizon_days=sample.horizon_days,
            predicted_weight_kg=73.8,
            reference_weight_kg=73.8,
            prediction_change_from_reference_kg=0.0,
            total_feature_impact_kg=0.0,
            interaction_residual_kg=0.0,
            feature_impacts=(),
        )

        return WeightForecastExplanationResult(
            artifact_format_version=1,
            model_kind=WeightForecastModelKind.DUMMY,
            top_n=top_n,
            explanations=(explanation,),
        )

    monkeypatch.setattr(
        forecast_module,
        "explain_weight_forecast",
        fake_explain,
    )


def test_forecast_builds_one_current_unlabeled_sample(
    db_session: Session,
    artifact: WeightForecastModelArtifact,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user = create_user(
        db_session,
        email="forecast.service@example.com",
    )
    add_measurement(
        db_session,
        user=user,
        measured_at=FIXED_NOW - timedelta(days=2),
        weight_kg="74.30",
    )
    add_measurement(
        db_session,
        user=user,
        measured_at=FIXED_NOW - timedelta(hours=1),
        weight_kg="74.00",
    )
    add_health_record(
        db_session,
        user=user,
        record_date=FIXED_NOW.date(),
        steps=8000,
    )
    captured: dict[str, object] = {}
    install_fake_explainer(
        monkeypatch,
        expected_artifact=artifact,
        captured=captured,
    )
    service = WeightForecastService(
        db_session,
        artifact,
        clock=lambda: FIXED_NOW,
    )

    result = service.forecast(
        user.id,
        horizon_days=7,
        explanation_top_n=5,
    )

    assert result.top_n == 5
    assert len(result.explanations) == 1

    explanation = result.explanations[0]
    assert explanation.user_id == user.id
    assert explanation.feature_date == date(2026, 9, 10)
    assert explanation.target_date == date(2026, 9, 17)
    assert explanation.horizon_days == 7

    matrix = cast(
        WeightForecastModelMatrix,
        captured["matrix"],
    )
    assert matrix.features.shape[0] == 1
    assert np.isnan(matrix.targets).all()
    assert matrix.samples[0].has_target_measurement is False
    assert captured["top_n"] == 5


def test_forecast_excludes_future_and_foreign_measurements(
    db_session: Session,
    artifact: WeightForecastModelArtifact,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = create_user(
        db_session,
        email="forecast.owner@example.com",
    )
    other_user = create_user(
        db_session,
        email="forecast.other@example.com",
    )
    add_measurement(
        db_session,
        user=owner,
        measured_at=FIXED_NOW - timedelta(hours=1),
        weight_kg="74.20",
    )
    add_measurement(
        db_session,
        user=owner,
        measured_at=FIXED_NOW + timedelta(hours=1),
        weight_kg="20.00",
    )
    add_measurement(
        db_session,
        user=other_user,
        measured_at=FIXED_NOW - timedelta(hours=1),
        weight_kg="99.00",
    )
    captured: dict[str, object] = {}
    install_fake_explainer(
        monkeypatch,
        expected_artifact=artifact,
        captured=captured,
    )
    service = WeightForecastService(
        db_session,
        artifact,
        clock=lambda: FIXED_NOW,
    )

    service.forecast(
        owner.id,
        horizon_days=1,
    )

    matrix = cast(
        WeightForecastModelMatrix,
        captured["matrix"],
    )
    current_weight_index = matrix.feature_names.index(
        "weight_current_kg",
    )

    assert matrix.features[0, current_weight_index] == pytest.approx(
        74.20,
    )


def test_forecast_requires_owned_weight_history(
    db_session: Session,
    artifact: WeightForecastModelArtifact,
) -> None:
    user = create_user(
        db_session,
        email="forecast.empty@example.com",
    )
    other_user = create_user(
        db_session,
        email="forecast.empty.other@example.com",
    )
    add_health_record(
        db_session,
        user=user,
        record_date=FIXED_NOW.date(),
        steps=5000,
    )
    add_measurement(
        db_session,
        user=other_user,
        measured_at=FIXED_NOW - timedelta(hours=1),
        weight_kg="80.00",
    )
    service = WeightForecastService(
        db_session,
        artifact,
        clock=lambda: FIXED_NOW,
    )

    with pytest.raises(WeightForecastHistoryRequiredError):
        service.forecast(
            user.id,
            horizon_days=7,
        )


def test_forecast_uses_current_date_in_user_timezone(
    db_session: Session,
    artifact: WeightForecastModelArtifact,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user = create_user(
        db_session,
        email="forecast.timezone@example.com",
    )
    fixed_now = datetime(
        2026,
        9,
        10,
        12,
        30,
        tzinfo=UTC,
    )
    add_measurement(
        db_session,
        user=user,
        measured_at=fixed_now - timedelta(minutes=30),
        weight_kg="74.00",
    )
    captured: dict[str, object] = {}
    install_fake_explainer(
        monkeypatch,
        expected_artifact=artifact,
        captured=captured,
    )
    service = WeightForecastService(
        db_session,
        artifact,
        clock=lambda: fixed_now,
    )

    result = service.forecast(
        user.id,
        horizon_days=2,
        timezone_name="Pacific/Kiritimati",
    )

    explanation = result.explanations[0]
    assert explanation.feature_date == date(2026, 9, 11)
    assert explanation.target_date == date(2026, 9, 13)


@pytest.mark.parametrize(
    "horizon_days",
    [
        True,
        1.5,
        "7",
        None,
    ],
)
def test_forecast_rejects_non_integer_horizon(
    db_session: Session,
    artifact: WeightForecastModelArtifact,
    horizon_days: object,
) -> None:
    user = create_user(
        db_session,
        email=f"forecast.horizon.type.{type(horizon_days).__name__}@example.com",
    )
    service = WeightForecastService(
        db_session,
        artifact,
        clock=lambda: FIXED_NOW,
    )

    with pytest.raises(
        TypeError,
        match="integer number of days",
    ):
        service.forecast(
            user.id,
            horizon_days=cast(int, horizon_days),
        )


@pytest.mark.parametrize(
    "horizon_days",
    [
        0,
        -1,
    ],
)
def test_forecast_rejects_non_positive_horizon(
    db_session: Session,
    artifact: WeightForecastModelArtifact,
    horizon_days: int,
) -> None:
    user = create_user(
        db_session,
        email=f"forecast.horizon.value.{horizon_days}@example.com",
    )
    service = WeightForecastService(
        db_session,
        artifact,
        clock=lambda: FIXED_NOW,
    )

    with pytest.raises(
        ValueError,
        match="greater than zero",
    ):
        service.forecast(
            user.id,
            horizon_days=horizon_days,
        )


def test_forecast_rejects_missing_current_pipeline_row(
    db_session: Session,
    artifact: WeightForecastModelArtifact,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user = create_user(
        db_session,
        email="forecast.pipeline@example.com",
    )
    add_measurement(
        db_session,
        user=user,
        measured_at=FIXED_NOW - timedelta(hours=1),
        weight_kg="74.00",
    )

    def empty_forecast_dataset(
        *args: object,
        **kwargs: object,
    ) -> list:
        return []

    monkeypatch.setattr(
        forecast_module,
        "build_weight_forecast_dataset",
        empty_forecast_dataset,
    )
    service = WeightForecastService(
        db_session,
        artifact,
        clock=lambda: FIXED_NOW,
    )

    with pytest.raises(WeightForecastUnavailableError):
        service.forecast(
            user.id,
            horizon_days=7,
        )
