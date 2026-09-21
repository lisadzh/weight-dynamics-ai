from dataclasses import FrozenInstanceError, replace
from datetime import UTC, date, datetime, timedelta
from uuid import UUID

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

import weight_dynamics.modeling.inference as inference_module
from weight_dynamics.modeling import (
    WEIGHT_FORECAST_ARTIFACT_FORMAT_VERSION,
    WEIGHT_FORECAST_FEATURE_NAMES,
    ForecastMatrixSample,
    WeightForecastInferenceResult,
    WeightForecastModelArtifact,
    WeightForecastModelKind,
    WeightForecastModelMatrix,
    WeightForecastRegressionMetrics,
    fit_weight_forecast_preprocessor,
    predict_weight_forecast,
    transform_weight_forecast_matrix,
    validate_weight_forecast_inference_result,
    validate_weight_forecast_model_artifact,
)

USER_ID = UUID("11111111-1111-1111-1111-111111111111")
FIRST_DAY = date(2024, 1, 1)


def make_matrix(
    *,
    start_offset: int,
    row_count: int,
    targets_known: bool,
) -> WeightForecastModelMatrix:
    if row_count == 0:
        features = np.empty(
            (0, len(WEIGHT_FORECAST_FEATURE_NAMES)),
            dtype=np.float64,
        )
    else:
        features = np.asarray(
            [
                [
                    (((start_offset + row_index + 1) * (feature_index + 3)) % 31) / 10.0
                    + feature_index / 100.0
                    for feature_index in range(len(WEIGHT_FORECAST_FEATURE_NAMES))
                ]
                for row_index in range(row_count)
            ],
            dtype=np.float64,
        )

    if row_count > 0:
        features[0, 5] = np.nan

    if targets_known:
        targets = np.asarray(
            [70.0 + (start_offset + row_index) * 0.1 for row_index in range(row_count)],
            dtype=np.float64,
        )
    else:
        targets = np.full(
            shape=(row_count,),
            fill_value=np.nan,
            dtype=np.float64,
        )

    samples = tuple(
        ForecastMatrixSample(
            user_id=USER_ID,
            feature_date=(FIRST_DAY + timedelta(days=start_offset + row_index)),
            target_date=(FIRST_DAY + timedelta(days=start_offset + row_index + 7)),
            horizon_days=7,
            target_measurement_count=(1 if targets_known else 0),
            has_target_measurement=targets_known,
        )
        for row_index in range(row_count)
    )

    return WeightForecastModelMatrix(
        feature_names=WEIGHT_FORECAST_FEATURE_NAMES,
        features=features,
        targets=targets,
        samples=samples,
    )


@pytest.fixture(scope="module")
def artifact() -> WeightForecastModelArtifact:
    train_matrix = make_matrix(
        start_offset=0,
        row_count=10,
        targets_known=True,
    )
    preprocessor = fit_weight_forecast_preprocessor(train_matrix)
    transformed_train = transform_weight_forecast_matrix(
        train_matrix,
        preprocessor=preprocessor,
    )
    model = DummyRegressor(strategy="median").fit(
        transformed_train.features,
        transformed_train.targets,
    )
    metrics = WeightForecastRegressionMetrics(
        sample_count=10,
        mean_absolute_error_kg=0.25,
        root_mean_squared_error_kg=0.3,
        r2_score=0.5,
    )
    artifact = WeightForecastModelArtifact(
        format_version=WEIGHT_FORECAST_ARTIFACT_FORMAT_VERSION,
        created_at=datetime(
            2024,
            6,
            1,
            12,
            tzinfo=UTC,
        ),
        model_kind=WeightForecastModelKind.DUMMY,
        model=model,
        preprocessor=preprocessor,
        input_feature_names=preprocessor.input_feature_names,
        output_feature_names=preprocessor.output_feature_names,
        validation_start_date=date(2024, 4, 1),
        test_start_date=date(2024, 5, 1),
        train_metrics=metrics,
        validation_metrics=metrics,
        test_metrics=metrics,
        validation_mae_improvement_over_dummy_kg=0.0,
    )
    validate_weight_forecast_model_artifact(artifact)

    return artifact


@pytest.fixture(scope="module")
def future_matrix() -> WeightForecastModelMatrix:
    return make_matrix(
        start_offset=100,
        row_count=3,
        targets_known=False,
    )


@pytest.fixture(scope="module")
def inference_result(
    artifact: WeightForecastModelArtifact,
    future_matrix: WeightForecastModelMatrix,
) -> WeightForecastInferenceResult:
    return predict_weight_forecast(
        future_matrix,
        artifact=artifact,
    )


def test_inference_returns_complete_result(
    inference_result: WeightForecastInferenceResult,
    artifact: WeightForecastModelArtifact,
) -> None:
    assert inference_result.artifact_format_version == artifact.format_version
    assert inference_result.model_kind is artifact.model_kind
    assert len(inference_result.predictions) == 3


def test_predictions_preserve_sample_order_and_metadata(
    inference_result: WeightForecastInferenceResult,
    future_matrix: WeightForecastModelMatrix,
) -> None:
    for prediction, sample in zip(
        inference_result.predictions,
        future_matrix.samples,
        strict=True,
    ):
        assert prediction.user_id == sample.user_id
        assert prediction.feature_date == sample.feature_date
        assert prediction.target_date == sample.target_date
        assert prediction.horizon_days == sample.horizon_days


def test_predictions_match_direct_model_output(
    inference_result: WeightForecastInferenceResult,
    artifact: WeightForecastModelArtifact,
    future_matrix: WeightForecastModelMatrix,
) -> None:
    transformed_matrix = transform_weight_forecast_matrix(
        future_matrix,
        preprocessor=artifact.preprocessor,
    )
    expected_values = artifact.model.predict(transformed_matrix.features)
    actual_values = np.asarray(
        [prediction.predicted_weight_kg for prediction in inference_result.predictions],
        dtype=np.float64,
    )

    np.testing.assert_allclose(
        actual_values,
        expected_values,
        rtol=0.0,
        atol=0.0,
    )


def test_inference_accepts_unknown_targets(
    inference_result: WeightForecastInferenceResult,
    future_matrix: WeightForecastModelMatrix,
) -> None:
    assert np.all(np.isnan(future_matrix.targets))
    assert all(prediction.predicted_weight_kg > 0.0 for prediction in inference_result.predictions)


def test_targets_do_not_affect_predictions(
    artifact: WeightForecastModelArtifact,
    future_matrix: WeightForecastModelMatrix,
) -> None:
    known_targets_matrix = replace(
        future_matrix,
        targets=np.asarray(
            [1.0, 2.0, 3.0],
            dtype=np.float64,
        ),
    )

    unknown_result = predict_weight_forecast(
        future_matrix,
        artifact=artifact,
    )
    known_result = predict_weight_forecast(
        known_targets_matrix,
        artifact=artifact,
    )

    assert unknown_result.predictions == known_result.predictions


def test_inference_does_not_modify_input_arrays(
    artifact: WeightForecastModelArtifact,
    future_matrix: WeightForecastModelMatrix,
) -> None:
    original_features = future_matrix.features.copy()
    original_targets = future_matrix.targets.copy()

    predict_weight_forecast(
        future_matrix,
        artifact=artifact,
    )

    np.testing.assert_array_equal(
        future_matrix.features,
        original_features,
    )
    np.testing.assert_array_equal(
        future_matrix.targets,
        original_targets,
    )


def test_empty_matrix_returns_empty_result_without_model_call(
    artifact: WeightForecastModelArtifact,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_matrix = make_matrix(
        start_offset=100,
        row_count=0,
        targets_known=False,
    )

    def fail_predict(*args, **kwargs):
        raise AssertionError("model.predict must not be called for an empty matrix")

    monkeypatch.setattr(
        DummyRegressor,
        "predict",
        fail_predict,
    )

    result = predict_weight_forecast(
        empty_matrix,
        artifact=artifact,
    )

    assert result.predictions == ()


def test_result_and_prediction_are_immutable_and_use_slots(
    inference_result: WeightForecastInferenceResult,
) -> None:
    prediction = inference_result.predictions[0]

    with pytest.raises(FrozenInstanceError):
        inference_result.model_kind = WeightForecastModelKind.RIDGE

    with pytest.raises(FrozenInstanceError):
        prediction.predicted_weight_kg = 1.0

    assert not hasattr(inference_result, "__dict__")
    assert not hasattr(prediction, "__dict__")


def test_validate_accepts_complete_result(
    inference_result: WeightForecastInferenceResult,
) -> None:
    assert validate_weight_forecast_inference_result(inference_result) is None


def test_inference_rejects_invalid_matrix_type(
    artifact: WeightForecastModelArtifact,
) -> None:
    with pytest.raises(
        TypeError,
        match="matrix must be",
    ):
        predict_weight_forecast(
            object(),
            artifact=artifact,
        )


def test_inference_rejects_invalid_artifact(
    artifact: WeightForecastModelArtifact,
    future_matrix: WeightForecastModelMatrix,
) -> None:
    invalid_artifact = replace(
        artifact,
        format_version=2,
    )

    with pytest.raises(
        ValueError,
        match="unsupported",
    ):
        predict_weight_forecast(
            future_matrix,
            artifact=invalid_artifact,
        )


def test_inference_rejects_input_feature_schema_mismatch(
    artifact: WeightForecastModelArtifact,
    future_matrix: WeightForecastModelMatrix,
) -> None:
    invalid_matrix = replace(
        future_matrix,
        feature_names=(
            "changed_feature",
            *future_matrix.feature_names[1:],
        ),
    )

    with pytest.raises(
        ValueError,
        match="artifact input feature schema",
    ):
        predict_weight_forecast(
            invalid_matrix,
            artifact=artifact,
        )


def test_inference_rejects_transformed_feature_schema_mismatch(
    artifact: WeightForecastModelArtifact,
    future_matrix: WeightForecastModelMatrix,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transformed_matrix = transform_weight_forecast_matrix(
        future_matrix,
        preprocessor=artifact.preprocessor,
    )
    invalid_transformed_matrix = replace(
        transformed_matrix,
        feature_names=(
            "changed_feature",
            *transformed_matrix.feature_names[1:],
        ),
    )

    monkeypatch.setattr(
        inference_module,
        "transform_weight_forecast_matrix",
        lambda *args, **kwargs: invalid_transformed_matrix,
    )

    with pytest.raises(
        ValueError,
        match="artifact output feature schema",
    ):
        predict_weight_forecast(
            future_matrix,
            artifact=artifact,
        )


def test_inference_rejects_transformed_sample_count_mismatch(
    artifact: WeightForecastModelArtifact,
    future_matrix: WeightForecastModelMatrix,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transformed_matrix = transform_weight_forecast_matrix(
        future_matrix,
        preprocessor=artifact.preprocessor,
    )
    invalid_transformed_matrix = replace(
        transformed_matrix,
        samples=transformed_matrix.samples[:-1],
    )

    monkeypatch.setattr(
        inference_module,
        "transform_weight_forecast_matrix",
        lambda *args, **kwargs: invalid_transformed_matrix,
    )

    with pytest.raises(
        ValueError,
        match="sample count",
    ):
        predict_weight_forecast(
            future_matrix,
            artifact=artifact,
        )


@pytest.mark.parametrize(
    ("model_output", "message"),
    [
        (
            np.ones((3, 1), dtype=np.float64),
            "one-dimensional",
        ),
        (
            np.ones(2, dtype=np.float64),
            "prediction count",
        ),
        (
            np.asarray(
                [70.0, np.nan, 71.0],
                dtype=np.float64,
            ),
            "finite",
        ),
        (
            np.asarray(
                [70.0, np.inf, 71.0],
                dtype=np.float64,
            ),
            "finite",
        ),
        (
            np.asarray(
                [70.0, 0.0, 71.0],
                dtype=np.float64,
            ),
            "greater than zero",
        ),
        (
            np.asarray(
                [70.0, -1.0, 71.0],
                dtype=np.float64,
            ),
            "greater than zero",
        ),
    ],
)
def test_inference_rejects_invalid_model_output(
    artifact: WeightForecastModelArtifact,
    future_matrix: WeightForecastModelMatrix,
    monkeypatch: pytest.MonkeyPatch,
    model_output: np.ndarray,
    message: str,
) -> None:
    monkeypatch.setattr(
        DummyRegressor,
        "predict",
        lambda *args, **kwargs: model_output,
    )

    with pytest.raises(
        ValueError,
        match=message,
    ):
        predict_weight_forecast(
            future_matrix,
            artifact=artifact,
        )


def test_validate_rejects_invalid_result_type() -> None:
    with pytest.raises(
        TypeError,
        match="result must be",
    ):
        validate_weight_forecast_inference_result(object())


@pytest.mark.parametrize(
    "format_version",
    [
        True,
        1.0,
        "1",
        None,
    ],
)
def test_validate_rejects_invalid_format_version_type(
    inference_result: WeightForecastInferenceResult,
    format_version,
) -> None:
    invalid_result = replace(
        inference_result,
        artifact_format_version=format_version,
    )

    with pytest.raises(
        TypeError,
        match="artifact_format_version must be an integer",
    ):
        validate_weight_forecast_inference_result(invalid_result)


def test_validate_rejects_unsupported_format_version(
    inference_result: WeightForecastInferenceResult,
) -> None:
    invalid_result = replace(
        inference_result,
        artifact_format_version=2,
    )

    with pytest.raises(
        ValueError,
        match="unsupported",
    ):
        validate_weight_forecast_inference_result(invalid_result)


def test_validate_rejects_invalid_model_kind(
    inference_result: WeightForecastInferenceResult,
) -> None:
    invalid_result = replace(
        inference_result,
        model_kind="dummy",
    )

    with pytest.raises(
        TypeError,
        match="model_kind must be",
    ):
        validate_weight_forecast_inference_result(invalid_result)


def test_validate_rejects_non_tuple_predictions(
    inference_result: WeightForecastInferenceResult,
) -> None:
    invalid_result = replace(
        inference_result,
        predictions=list(inference_result.predictions),
    )

    with pytest.raises(
        TypeError,
        match="predictions must be a tuple",
    ):
        validate_weight_forecast_inference_result(invalid_result)


def test_validate_rejects_invalid_prediction_object(
    inference_result: WeightForecastInferenceResult,
) -> None:
    invalid_result = replace(
        inference_result,
        predictions=(object(),),
    )

    with pytest.raises(
        TypeError,
        match="WeightForecastPrediction",
    ):
        validate_weight_forecast_inference_result(invalid_result)


def test_validate_rejects_invalid_user_id(
    inference_result: WeightForecastInferenceResult,
) -> None:
    prediction = replace(
        inference_result.predictions[0],
        user_id=str(USER_ID),
    )
    invalid_result = replace(
        inference_result,
        predictions=(prediction,),
    )

    with pytest.raises(
        TypeError,
        match="user_id must be a UUID",
    ):
        validate_weight_forecast_inference_result(invalid_result)


@pytest.mark.parametrize(
    ("field_name", "field_value"),
    [
        (
            "feature_date",
            datetime(2024, 1, 1),
        ),
        (
            "target_date",
            "2024-01-08",
        ),
    ],
)
def test_validate_rejects_invalid_prediction_date(
    inference_result: WeightForecastInferenceResult,
    field_name: str,
    field_value,
) -> None:
    prediction = replace(
        inference_result.predictions[0],
        **{field_name: field_value},
    )
    invalid_result = replace(
        inference_result,
        predictions=(prediction,),
    )

    with pytest.raises(
        TypeError,
        match=f"{field_name} must be a date",
    ):
        validate_weight_forecast_inference_result(invalid_result)


@pytest.mark.parametrize(
    "horizon_days",
    [
        True,
        1.5,
        "7",
        None,
    ],
)
def test_validate_rejects_invalid_horizon_type(
    inference_result: WeightForecastInferenceResult,
    horizon_days,
) -> None:
    prediction = replace(
        inference_result.predictions[0],
        horizon_days=horizon_days,
    )
    invalid_result = replace(
        inference_result,
        predictions=(prediction,),
    )

    with pytest.raises(
        TypeError,
        match="horizon_days must be an integer",
    ):
        validate_weight_forecast_inference_result(invalid_result)


@pytest.mark.parametrize(
    "horizon_days",
    [
        0,
        -1,
    ],
)
def test_validate_rejects_non_positive_horizon(
    inference_result: WeightForecastInferenceResult,
    horizon_days: int,
) -> None:
    prediction = replace(
        inference_result.predictions[0],
        horizon_days=horizon_days,
    )
    invalid_result = replace(
        inference_result,
        predictions=(prediction,),
    )

    with pytest.raises(
        ValueError,
        match="horizon_days must be positive",
    ):
        validate_weight_forecast_inference_result(invalid_result)


def test_validate_rejects_target_date_not_after_feature_date(
    inference_result: WeightForecastInferenceResult,
) -> None:
    source_prediction = inference_result.predictions[0]
    prediction = replace(
        source_prediction,
        target_date=source_prediction.feature_date,
    )
    invalid_result = replace(
        inference_result,
        predictions=(prediction,),
    )

    with pytest.raises(
        ValueError,
        match="must be after feature_date",
    ):
        validate_weight_forecast_inference_result(invalid_result)


def test_validate_rejects_date_horizon_mismatch(
    inference_result: WeightForecastInferenceResult,
) -> None:
    prediction = replace(
        inference_result.predictions[0],
        horizon_days=14,
    )
    invalid_result = replace(
        inference_result,
        predictions=(prediction,),
    )

    with pytest.raises(
        ValueError,
        match="must match horizon_days",
    ):
        validate_weight_forecast_inference_result(invalid_result)


@pytest.mark.parametrize(
    "predicted_weight_kg",
    [
        True,
        "70.0",
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_validate_rejects_invalid_predicted_weight(
    inference_result: WeightForecastInferenceResult,
    predicted_weight_kg,
) -> None:
    prediction = replace(
        inference_result.predictions[0],
        predicted_weight_kg=predicted_weight_kg,
    )
    invalid_result = replace(
        inference_result,
        predictions=(prediction,),
    )

    with pytest.raises(
        TypeError,
        match="finite real number",
    ):
        validate_weight_forecast_inference_result(invalid_result)


@pytest.mark.parametrize(
    "predicted_weight_kg",
    [
        0.0,
        -1.0,
    ],
)
def test_validate_rejects_non_positive_predicted_weight(
    inference_result: WeightForecastInferenceResult,
    predicted_weight_kg: float,
) -> None:
    prediction = replace(
        inference_result.predictions[0],
        predicted_weight_kg=predicted_weight_kg,
    )
    invalid_result = replace(
        inference_result,
        predictions=(prediction,),
    )

    with pytest.raises(
        ValueError,
        match="greater than zero",
    ):
        validate_weight_forecast_inference_result(invalid_result)


def test_validate_rejects_duplicate_forecast_keys(
    inference_result: WeightForecastInferenceResult,
) -> None:
    prediction = inference_result.predictions[0]
    invalid_result = replace(
        inference_result,
        predictions=(
            prediction,
            prediction,
        ),
    )

    with pytest.raises(
        ValueError,
        match="duplicate forecast keys",
    ):
        validate_weight_forecast_inference_result(invalid_result)


def test_validate_accepts_empty_predictions() -> None:
    result = WeightForecastInferenceResult(
        artifact_format_version=(WEIGHT_FORECAST_ARTIFACT_FORMAT_VERSION),
        model_kind=WeightForecastModelKind.DUMMY,
        predictions=(),
    )

    assert validate_weight_forecast_inference_result(result) is None
