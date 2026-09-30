"""Build a synthetic model artifact for local API demonstrations."""

import argparse
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from uuid import UUID

from weight_dynamics.data_preparation import (
    WeightObservation,
    build_daily_dataset,
    build_daily_health_series,
    build_daily_weight_series,
    build_weight_forecast_dataset,
)
from weight_dynamics.modeling import (
    RandomForestConfiguration,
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

DEMO_USER_ID = UUID("11111111-1111-1111-1111-111111111111")
FIRST_TIME = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
HISTORY_DAYS = 180
HORIZON_DAYS = 7


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/demo_weight_forecast.joblib"),
    )
    args = parser.parse_args()

    # Check before training; saving also rejects an existing file.
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    observations = [
        WeightObservation(
            user_id=DEMO_USER_ID,
            measured_at=FIRST_TIME + timedelta(days=offset),
            weight_kg=(
                Decimal("76.00")
                - Decimal(offset) * Decimal("0.01")
                + Decimal(offset % 5) * Decimal("0.03")
            ),
        )
        for offset in range(HISTORY_DAYS)
    ]
    first_date = FIRST_TIME.date()
    last_date = first_date + timedelta(days=HISTORY_DAYS - 1)

    weight_rows = build_daily_weight_series(
        observations,
        user_id=DEMO_USER_ID,
        date_from=first_date,
        date_to=last_date,
        timezone_name="UTC",
    )
    health_rows = build_daily_health_series(
        [],
        user_id=DEMO_USER_ID,
        date_from=first_date,
        date_to=last_date,
    )
    daily_rows = build_daily_dataset(
        weight_rows,
        health_rows,
        user_id=DEMO_USER_ID,
    )
    forecast_rows = build_weight_forecast_dataset(
        daily_rows,
        user_id=DEMO_USER_ID,
        horizon_days=HORIZON_DAYS,
    )
    matrix = build_weight_forecast_model_matrix(forecast_rows)
    split = split_weight_forecast_matrix(
        matrix,
        validation_start_date=first_date + timedelta(days=100),
        test_start_date=first_date + timedelta(days=140),
    )
    prepared = preprocess_weight_forecast_split(split)

    baselines = train_weight_forecast_baselines(prepared)
    random_forest = train_weight_forecast_random_forest(
        prepared,
        configurations=(
            RandomForestConfiguration(
                n_estimators=32,
                max_depth=4,
                min_samples_leaf=2,
                max_features=0.75,
            ),
        ),
    )
    selection = select_weight_forecast_model(
        baselines,
        random_forest,
    )
    artifact = build_weight_forecast_model_artifact(selection)
    saved_path = save_weight_forecast_model_artifact(
        artifact,
        args.output,
    )
    loaded = load_weight_forecast_model_artifact(saved_path)

    print("DEMO ONLY: trained on synthetic weight history.")
    print(f"Training horizon: {HORIZON_DAYS} days")
    print(f"Artifact: {saved_path.resolve()}")
    print(f"Selected model: {loaded.model_kind.value}")
    print(f"Input features: {len(loaded.input_feature_names)}")
    print(f"Output features: {len(loaded.output_feature_names)}")
    print("Saved artifact loaded and validated successfully.")


if __name__ == "__main__":
    main()
