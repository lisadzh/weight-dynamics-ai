from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from uuid import UUID
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session

from weight_dynamics.data_preparation import (
    DailyHealthObservation,
    WeightObservation,
    build_daily_dataset,
    build_daily_health_series,
    build_daily_weight_series,
    build_weight_forecast_dataset,
)
from weight_dynamics.db.models import (
    DailyHealthRecord,
    WeightMeasurement,
)
from weight_dynamics.modeling import (
    WeightForecastExplanationResult,
    WeightForecastModelArtifact,
    build_weight_forecast_model_matrix,
    explain_weight_forecast,
    require_weight_forecast_training_contract,
    validate_weight_forecast_horizon,
)
from weight_dynamics.repositories import (
    DailyHealthRecordRepository,
    WeightMeasurementRepository,
)


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""

    return datetime.now(UTC)


class WeightForecastHistoryRequiredError(Exception):
    """Raised when observed weight days do not meet the model requirement."""

    def __init__(self, minimum_weight_days: int = 1) -> None:
        self.minimum_weight_days = minimum_weight_days
        super().__init__("Insufficient observed weight days.")


class WeightForecastUnavailableError(Exception):
    """Raised when the forecast pipeline cannot build one current sample."""


class WeightForecastService:
    """Build and explain a forecast from a user's stored history."""

    def __init__(
        self,
        session: Session,
        artifact: WeightForecastModelArtifact,
        *,
        measurement_repository: WeightMeasurementRepository | None = None,
        health_repository: DailyHealthRecordRepository | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._artifact = artifact
        self._measurements = (
            measurement_repository
            if measurement_repository is not None
            else WeightMeasurementRepository(session)
        )
        self._health_records = (
            health_repository
            if health_repository is not None
            else DailyHealthRecordRepository(session)
        )
        self._clock = clock if clock is not None else utc_now

    def forecast(
        self,
        user_id: UUID,
        *,
        horizon_days: int,
        timezone_name: str = "UTC",
        explanation_top_n: int = 10,
    ) -> WeightForecastExplanationResult:
        """Build one current forecast and its local feature explanation."""

        if type(horizon_days) is not int:
            raise TypeError(
                "Forecast horizon must be an integer number of days.",
            )

        if horizon_days <= 0:
            raise ValueError(
                "Forecast horizon must be greater than zero.",
            )

        contract = require_weight_forecast_training_contract(self._artifact)
        validate_weight_forecast_horizon(contract, horizon_days)

        timezone = ZoneInfo(timezone_name)
        current_time = self._clock()
        feature_date = current_time.astimezone(timezone).date()
        target_date = feature_date + timedelta(days=horizon_days)
        measured_before = current_time.astimezone(UTC)

        measurements = self._measurements.list_all_for_user(
            user_id,
            measured_before=measured_before,
        )

        observed_days = {item.measured_at.astimezone(timezone).date() for item in measurements}
        if len(observed_days) < contract.minimum_weight_days:
            raise WeightForecastHistoryRequiredError(contract.minimum_weight_days)

        health_records = self._health_records.list_all_for_user(
            user_id,
            recorded_to=feature_date,
        )

        first_date = self._first_history_date(
            measurements=measurements,
            health_records=health_records,
            timezone=timezone,
        )

        weight_observations = [
            WeightObservation(
                user_id=measurement.user_id,
                measured_at=measurement.measured_at,
                weight_kg=measurement.weight_kg,
            )
            for measurement in measurements
        ]
        health_observations = [
            DailyHealthObservation(
                user_id=record.user_id,
                record_date=record.record_date,
                calories_kcal=record.calories_kcal,
                protein_g=record.protein_g,
                carbohydrates_g=record.carbohydrates_g,
                fat_g=record.fat_g,
                water_ml=record.water_ml,
                steps=record.steps,
                active_minutes=record.active_minutes,
                sleep_minutes=record.sleep_minutes,
                stress_level=record.stress_level,
            )
            for record in health_records
        ]

        weight_rows = build_daily_weight_series(
            weight_observations,
            user_id=user_id,
            date_from=first_date,
            date_to=target_date,
            timezone_name=timezone_name,
        )
        health_rows = build_daily_health_series(
            health_observations,
            user_id=user_id,
            date_from=first_date,
            date_to=target_date,
        )
        daily_rows = build_daily_dataset(
            weight_rows,
            health_rows,
            user_id=user_id,
        )
        forecast_rows = build_weight_forecast_dataset(
            daily_rows,
            user_id=user_id,
            horizon_days=horizon_days,
        )
        current_rows = [row for row in forecast_rows if row.feature_date == feature_date]

        if len(current_rows) != 1:
            raise WeightForecastUnavailableError

        matrix = build_weight_forecast_model_matrix(
            current_rows,
            include_unlabeled=True,
        )
        result = explain_weight_forecast(
            matrix,
            artifact=self._artifact,
            top_n=explanation_top_n,
        )

        if len(result.explanations) != 1:
            raise WeightForecastUnavailableError

        return result

    @staticmethod
    def _first_history_date(
        *,
        measurements: list[WeightMeasurement],
        health_records: list[DailyHealthRecord],
        timezone: ZoneInfo,
    ) -> date:
        """Return the earliest local date represented in stored history."""

        first_weight_date = measurements[0].measured_at.astimezone(timezone).date()

        if not health_records:
            return first_weight_date

        return min(
            first_weight_date,
            health_records[0].record_date,
        )
