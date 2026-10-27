from dataclasses import fields, replace
from datetime import UTC, date, datetime, timedelta

import joblib
import pytest

from weight_dynamics.modeling import (
    UnsupportedWeightForecastHorizonError,
    WeightForecastContractRequiredError,
    WeightForecastTrainingContract,
    require_weight_forecast_training_contract,
    validate_weight_forecast_horizon,
    validate_weight_forecast_training_contract,
)


def contract(**changes):
    return replace(
        WeightForecastTrainingContract(
            source_kind="synthetic",
            source_name="contract_test",
            source_sha256="a" * 64,
            supported_horizon_days=(7,),
        ),
        **changes,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"source_kind": "unknown"},
        {"source_name": " "},
        {"source_name": "x" * 121},
        {"source_sha256": "not-a-hash"},
        {"source_sha256": "A" * 64},
        {"supported_horizon_days": ()},
        {"supported_horizon_days": [7]},
        {"supported_horizon_days": (7, 7)},
        {"supported_horizon_days": (14, 7)},
        {"supported_horizon_days": (True,)},
        {"supported_horizon_days": (0,)},
        {"supported_horizon_days": (366,)},
        {"supported_horizon_days": (7.0,)},
        {"minimum_weight_days": 0},
        {"minimum_weight_days": True},
        {"contract_version": True},
        {"contract_version": 2},
        {"feature_schema": "pmdata_activity_v06"},
        {"target_definition": "weight_delta_kg"},
    ],
)
def test_contract_rejects_unsupported_declarations(changes):
    with pytest.raises((ValueError, TypeError)):
        validate_weight_forecast_training_contract(contract(**changes))


def test_contract_does_not_infer_legacy_provenance():
    with pytest.raises(WeightForecastContractRequiredError):
        require_weight_forecast_training_contract(object())


def test_horizon_error_identifies_supported_scope():
    value = contract()
    validate_weight_forecast_horizon(value, 7)
    with pytest.raises(UnsupportedWeightForecastHorizonError) as caught:
        validate_weight_forecast_horizon(value, 14)
    assert caught.value.requested_horizon_days == 14
    assert caught.value.supported_horizon_days == (7,)


def test_contract_cannot_be_mutated():
    from dataclasses import FrozenInstanceError

    with pytest.raises(FrozenInstanceError):
        contract().source_kind = "research"


@pytest.fixture
def small_artifact():
    from uuid import UUID

    import numpy as np
    from sklearn.dummy import DummyRegressor

    from weight_dynamics.modeling import (
        WEIGHT_FORECAST_ARTIFACT_FORMAT_VERSION,
        WEIGHT_FORECAST_FEATURE_NAMES,
        ForecastMatrixSample,
        WeightForecastModelArtifact,
        WeightForecastModelKind,
        WeightForecastModelMatrix,
        WeightForecastRegressionMetrics,
        fit_weight_forecast_preprocessor,
        transform_weight_forecast_matrix,
    )

    first = date(2024, 1, 1)
    matrix = WeightForecastModelMatrix(
        feature_names=WEIGHT_FORECAST_FEATURE_NAMES,
        features=np.ones((4, len(WEIGHT_FORECAST_FEATURE_NAMES))),
        targets=np.array([74.0, 75.0, 76.0, 75.0]),
        samples=tuple(
            ForecastMatrixSample(
                user_id=UUID(int=1),
                feature_date=first + timedelta(days=i),
                target_date=first + timedelta(days=i + 7),
                horizon_days=7,
                target_measurement_count=1,
                has_target_measurement=True,
            )
            for i in range(4)
        ),
    )
    prepared = fit_weight_forecast_preprocessor(matrix)
    transformed = transform_weight_forecast_matrix(matrix, preprocessor=prepared)
    model = DummyRegressor(strategy="median").fit(transformed.features, matrix.targets)
    metrics = WeightForecastRegressionMetrics(
        sample_count=4,
        mean_absolute_error_kg=0.5,
        root_mean_squared_error_kg=0.7,
        r2_score=None,
    )
    artifact = WeightForecastModelArtifact(
        format_version=WEIGHT_FORECAST_ARTIFACT_FORMAT_VERSION,
        created_at=datetime(2024, 6, 1, tzinfo=UTC),
        model_kind=WeightForecastModelKind.DUMMY,
        model=model,
        preprocessor=prepared,
        input_feature_names=prepared.input_feature_names,
        output_feature_names=prepared.output_feature_names,
        validation_start_date=date(2024, 3, 1),
        test_start_date=date(2024, 4, 1),
        train_metrics=metrics,
        validation_metrics=metrics,
        test_metrics=metrics,
        validation_mae_improvement_over_dummy_kg=0.0,
        training_contract=contract(),
    )
    return artifact, matrix


def test_contract_round_trip_preserves_declared_scope(small_artifact, tmp_path):
    from weight_dynamics.modeling import (
        load_weight_forecast_model_artifact,
        save_weight_forecast_model_artifact,
    )

    artifact, _ = small_artifact
    path = save_weight_forecast_model_artifact(artifact, tmp_path / "contract.joblib")
    loaded = load_weight_forecast_model_artifact(path)
    assert loaded.training_contract == artifact.training_contract


def test_artifact_validation_rejects_delta_contract(small_artifact):
    from weight_dynamics.modeling import validate_weight_forecast_model_artifact

    artifact, _ = small_artifact
    invalid = replace(artifact, training_contract=contract(target_definition="weight_delta_kg"))
    with pytest.raises(ValueError, match="absolute_weight_kg"):
        validate_weight_forecast_model_artifact(invalid)


def test_old_slotted_pickle_is_loaded_as_unverified(small_artifact, tmp_path, monkeypatch):
    from weight_dynamics.modeling import (
        WeightForecastModelArtifact,
        load_weight_forecast_model_artifact,
    )

    artifact, _ = small_artifact
    old_fields = [item.name for item in fields(artifact) if item.name != "training_contract"]
    with monkeypatch.context() as patch:
        patch.setattr(
            WeightForecastModelArtifact,
            "__getstate__",
            lambda self: [getattr(self, name) for name in old_fields],
        )
        joblib.dump(artifact, tmp_path / "legacy.joblib")
    loaded = load_weight_forecast_model_artifact(tmp_path / "legacy.joblib")
    assert loaded.training_contract is None
    with pytest.raises(WeightForecastContractRequiredError):
        require_weight_forecast_training_contract(loaded)


@pytest.mark.parametrize("method", ["predict", "explain"])
def test_prediction_rejects_untrained_horizon_before_model_call(
    small_artifact, monkeypatch, method
):
    from weight_dynamics.modeling import explain_weight_forecast, predict_weight_forecast

    artifact, matrix = small_artifact
    unsupported = replace(
        matrix,
        samples=tuple(
            replace(
                row,
                horizon_days=14,
                target_date=row.feature_date + timedelta(days=14),
            )
            for row in matrix.samples
        ),
    )

    def must_not_predict(*args, **kwargs):
        raise AssertionError("Model was called before horizon validation")

    monkeypatch.setattr(artifact.model, "predict", must_not_predict)
    operation = predict_weight_forecast if method == "predict" else explain_weight_forecast
    with pytest.raises(UnsupportedWeightForecastHorizonError):
        operation(unsupported, artifact=artifact)
