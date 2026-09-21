from dataclasses import FrozenInstanceError, replace
from datetime import UTC, date, datetime, timedelta
from uuid import UUID

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

import weight_dynamics.modeling.explanation as explanation_module
from weight_dynamics.modeling import (
    DEFAULT_WEIGHT_FORECAST_EXPLANATION_TOP_N,
    PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES,
    WEIGHT_FORECAST_ARTIFACT_FORMAT_VERSION,
    WEIGHT_FORECAST_FEATURE_NAMES,
    ForecastMatrixSample,
    WeightForecastExplanationResult,
    WeightForecastFeatureImpact,
    WeightForecastModelArtifact,
    WeightForecastModelKind,
    WeightForecastModelMatrix,
    WeightForecastRegressionMetrics,
    explain_weight_forecast,
    fit_weight_forecast_preprocessor,
    predict_weight_forecast,
    transform_weight_forecast_matrix,
    validate_weight_forecast_explanation_result,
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
                    (((start_offset + row_index + 1) * (feature_index + 5)) % 37) / 10.0
                    + feature_index / 200.0
                    for feature_index in range(len(WEIGHT_FORECAST_FEATURE_NAMES))
                ]
                for row_index in range(row_count)
            ],
            dtype=np.float64,
        )

    if row_count > 0:
        features[0, 7] = np.nan

    if targets_known:
        targets = np.asarray(
            [
                68.0 + (start_offset + row_index) * 0.12 + ((start_offset + row_index) % 3) * 0.05
                for row_index in range(row_count)
            ],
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
def train_matrix() -> WeightForecastModelMatrix:
    return make_matrix(
        start_offset=0,
        row_count=14,
        targets_known=True,
    )


@pytest.fixture(scope="module")
def future_matrix() -> WeightForecastModelMatrix:
    return make_matrix(
        start_offset=100,
        row_count=3,
        targets_known=False,
    )


@pytest.fixture(scope="module")
def artifacts(
    train_matrix: WeightForecastModelMatrix,
) -> dict[
    WeightForecastModelKind,
    WeightForecastModelArtifact,
]:
    preprocessor = fit_weight_forecast_preprocessor(train_matrix)
    transformed_train = transform_weight_forecast_matrix(
        train_matrix,
        preprocessor=preprocessor,
    )
    models = {
        WeightForecastModelKind.DUMMY: DummyRegressor(strategy="median"),
        WeightForecastModelKind.RIDGE: Ridge(alpha=1.0),
        WeightForecastModelKind.RANDOM_FOREST: (
            RandomForestRegressor(
                n_estimators=12,
                max_depth=4,
                min_samples_leaf=1,
                max_features=0.75,
                random_state=42,
                n_jobs=1,
            )
        ),
    }
    metrics = WeightForecastRegressionMetrics(
        sample_count=len(train_matrix.samples),
        mean_absolute_error_kg=0.25,
        root_mean_squared_error_kg=0.3,
        r2_score=0.5,
    )
    result = {}

    for model_kind, model in models.items():
        model.fit(
            transformed_train.features,
            transformed_train.targets,
        )
        artifact = WeightForecastModelArtifact(
            format_version=(WEIGHT_FORECAST_ARTIFACT_FORMAT_VERSION),
            created_at=datetime(
                2024,
                6,
                1,
                12,
                tzinfo=UTC,
            ),
            model_kind=model_kind,
            model=model,
            preprocessor=preprocessor,
            input_feature_names=(preprocessor.input_feature_names),
            output_feature_names=(preprocessor.output_feature_names),
            validation_start_date=date(2024, 4, 1),
            test_start_date=date(2024, 5, 1),
            train_metrics=metrics,
            validation_metrics=metrics,
            test_metrics=metrics,
            validation_mae_improvement_over_dummy_kg=0.0,
        )
        validate_weight_forecast_model_artifact(artifact)
        result[model_kind] = artifact

    return result


@pytest.fixture(scope="module")
def explanation_result(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
) -> WeightForecastExplanationResult:
    return explain_weight_forecast(
        future_matrix,
        artifact=artifacts[WeightForecastModelKind.RIDGE],
    )


def test_default_top_n_is_stable() -> None:
    assert DEFAULT_WEIGHT_FORECAST_EXPLANATION_TOP_N == 10


@pytest.mark.parametrize(
    "model_kind",
    list(WeightForecastModelKind),
)
def test_explanation_returns_complete_result_for_each_model(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
    model_kind: WeightForecastModelKind,
) -> None:
    artifact = artifacts[model_kind]

    result = explain_weight_forecast(
        future_matrix,
        artifact=artifact,
    )

    assert result.artifact_format_version == artifact.format_version
    assert result.model_kind is model_kind
    assert result.top_n == 10
    assert len(result.explanations) == 3
    assert all(len(explanation.feature_impacts) == 10 for explanation in result.explanations)


def test_explanations_preserve_sample_order_and_metadata(
    explanation_result: WeightForecastExplanationResult,
    future_matrix: WeightForecastModelMatrix,
) -> None:
    for explanation, sample in zip(
        explanation_result.explanations,
        future_matrix.samples,
        strict=True,
    ):
        assert explanation.user_id == sample.user_id
        assert explanation.feature_date == sample.feature_date
        assert explanation.target_date == sample.target_date
        assert explanation.horizon_days == sample.horizon_days


@pytest.mark.parametrize(
    "model_kind",
    list(WeightForecastModelKind),
)
def test_explained_predictions_match_inference(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
    model_kind: WeightForecastModelKind,
) -> None:
    artifact = artifacts[model_kind]
    explanation_result = explain_weight_forecast(
        future_matrix,
        artifact=artifact,
    )
    inference_result = predict_weight_forecast(
        future_matrix,
        artifact=artifact,
    )

    for explanation, prediction in zip(
        explanation_result.explanations,
        inference_result.predictions,
        strict=True,
    ):
        assert explanation.predicted_weight_kg == pytest.approx(prediction.predicted_weight_kg)


@pytest.mark.parametrize(
    "model_kind",
    list(WeightForecastModelKind),
)
def test_reference_weight_matches_zero_feature_prediction(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
    model_kind: WeightForecastModelKind,
) -> None:
    artifact = artifacts[model_kind]
    result = explain_weight_forecast(
        future_matrix,
        artifact=artifact,
    )
    expected_reference = artifact.model.predict(
        np.zeros(
            (
                1,
                len(artifact.output_feature_names),
            ),
            dtype=np.float64,
        )
    )[0]

    assert all(
        explanation.reference_weight_kg == pytest.approx(expected_reference)
        for explanation in result.explanations
    )


@pytest.mark.parametrize(
    "model_kind",
    list(WeightForecastModelKind),
)
def test_explanation_equation_reconstructs_prediction_change(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
    model_kind: WeightForecastModelKind,
) -> None:
    result = explain_weight_forecast(
        future_matrix,
        artifact=artifacts[model_kind],
    )

    for explanation in result.explanations:
        expected_change = explanation.predicted_weight_kg - explanation.reference_weight_kg
        reconstructed_change = (
            explanation.total_feature_impact_kg + explanation.interaction_residual_kg
        )

        assert explanation.prediction_change_from_reference_kg == pytest.approx(expected_change)
        assert reconstructed_change == pytest.approx(expected_change)


def test_dummy_has_zero_feature_impacts_and_residual(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
) -> None:
    result = explain_weight_forecast(
        future_matrix,
        artifact=artifacts[WeightForecastModelKind.DUMMY],
    )

    for explanation in result.explanations:
        assert explanation.prediction_change_from_reference_kg == pytest.approx(0.0)
        assert explanation.total_feature_impact_kg == pytest.approx(0.0)
        assert explanation.interaction_residual_kg == pytest.approx(0.0)
        assert all(impact.impact_kg == pytest.approx(0.0) for impact in explanation.feature_impacts)


def test_ridge_has_negligible_interaction_residual(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
) -> None:
    result = explain_weight_forecast(
        future_matrix,
        artifact=artifacts[WeightForecastModelKind.RIDGE],
    )

    assert all(
        abs(explanation.interaction_residual_kg) < 1e-9 for explanation in result.explanations
    )


@pytest.mark.parametrize(
    "model_kind",
    list(WeightForecastModelKind),
)
def test_impacts_are_sorted_and_have_unique_names(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
    model_kind: WeightForecastModelKind,
) -> None:
    result = explain_weight_forecast(
        future_matrix,
        artifact=artifacts[model_kind],
    )

    for explanation in result.explanations:
        absolute_impacts = [impact.absolute_impact_kg for impact in explanation.feature_impacts]
        feature_names = [impact.feature_name for impact in explanation.feature_impacts]

        assert absolute_impacts == sorted(
            absolute_impacts,
            reverse=True,
        )
        assert len(feature_names) == len(set(feature_names))
        assert set(feature_names).issubset(PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES)


@pytest.mark.parametrize(
    "top_n",
    [
        1,
        5,
        len(PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES),
    ],
)
def test_top_n_controls_returned_impact_count(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
    top_n: int,
) -> None:
    result = explain_weight_forecast(
        future_matrix,
        artifact=artifacts[WeightForecastModelKind.RIDGE],
        top_n=top_n,
    )

    assert result.top_n == top_n
    assert all(len(explanation.feature_impacts) == top_n for explanation in result.explanations)


def test_explanation_accepts_unknown_targets(
    explanation_result: WeightForecastExplanationResult,
    future_matrix: WeightForecastModelMatrix,
) -> None:
    assert np.all(np.isnan(future_matrix.targets))
    assert len(explanation_result.explanations) == 3


def test_targets_do_not_affect_explanations(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
) -> None:
    artifact = artifacts[WeightForecastModelKind.RIDGE]
    known_targets_matrix = replace(
        future_matrix,
        targets=np.asarray(
            [1.0, 2.0, 3.0],
            dtype=np.float64,
        ),
    )

    unknown_result = explain_weight_forecast(
        future_matrix,
        artifact=artifact,
    )
    known_result = explain_weight_forecast(
        known_targets_matrix,
        artifact=artifact,
    )

    assert unknown_result == known_result


def test_explanation_does_not_modify_input_arrays(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
) -> None:
    original_features = future_matrix.features.copy()
    original_targets = future_matrix.targets.copy()

    explain_weight_forecast(
        future_matrix,
        artifact=artifacts[WeightForecastModelKind.RIDGE],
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
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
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
        Ridge,
        "predict",
        fail_predict,
    )

    result = explain_weight_forecast(
        empty_matrix,
        artifact=artifacts[WeightForecastModelKind.RIDGE],
    )

    assert result.explanations == ()


def test_result_objects_are_immutable_and_use_slots(
    explanation_result: WeightForecastExplanationResult,
) -> None:
    explanation = explanation_result.explanations[0]
    impact = explanation.feature_impacts[0]

    with pytest.raises(FrozenInstanceError):
        explanation_result.top_n = 5

    with pytest.raises(FrozenInstanceError):
        explanation.predicted_weight_kg = 1.0

    with pytest.raises(FrozenInstanceError):
        impact.impact_kg = 1.0

    assert not hasattr(explanation_result, "__dict__")
    assert not hasattr(explanation, "__dict__")
    assert not hasattr(impact, "__dict__")


def test_validate_accepts_complete_result(
    explanation_result: WeightForecastExplanationResult,
) -> None:
    assert validate_weight_forecast_explanation_result(explanation_result) is None


def test_explain_rejects_invalid_matrix_type(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
) -> None:
    with pytest.raises(
        TypeError,
        match="matrix must be",
    ):
        explain_weight_forecast(
            object(),
            artifact=artifacts[WeightForecastModelKind.RIDGE],
        )


def test_explain_rejects_invalid_artifact(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
) -> None:
    invalid_artifact = replace(
        artifacts[WeightForecastModelKind.RIDGE],
        format_version=2,
    )

    with pytest.raises(
        ValueError,
        match="unsupported",
    ):
        explain_weight_forecast(
            future_matrix,
            artifact=invalid_artifact,
        )


@pytest.mark.parametrize(
    "top_n",
    [
        True,
        1.5,
        "10",
        None,
    ],
)
def test_explain_rejects_invalid_top_n_type(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
    top_n,
) -> None:
    with pytest.raises(
        TypeError,
        match="top_n must be an integer",
    ):
        explain_weight_forecast(
            future_matrix,
            artifact=artifacts[WeightForecastModelKind.RIDGE],
            top_n=top_n,
        )


@pytest.mark.parametrize(
    "top_n",
    [
        0,
        -1,
    ],
)
def test_explain_rejects_non_positive_top_n(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
    top_n: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="top_n must be positive",
    ):
        explain_weight_forecast(
            future_matrix,
            artifact=artifacts[WeightForecastModelKind.RIDGE],
            top_n=top_n,
        )


def test_explain_rejects_top_n_above_feature_count(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
) -> None:
    with pytest.raises(
        ValueError,
        match="must not exceed",
    ):
        explain_weight_forecast(
            future_matrix,
            artifact=artifacts[WeightForecastModelKind.RIDGE],
            top_n=(len(PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES) + 1),
        )


def test_explain_rejects_input_feature_schema_mismatch(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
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
        explain_weight_forecast(
            invalid_matrix,
            artifact=artifacts[WeightForecastModelKind.RIDGE],
        )


def test_explain_rejects_transformed_feature_schema_mismatch(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = artifacts[WeightForecastModelKind.RIDGE]
    transformed = transform_weight_forecast_matrix(
        future_matrix,
        preprocessor=artifact.preprocessor,
    )
    invalid_transformed = replace(
        transformed,
        feature_names=(
            "changed_feature",
            *transformed.feature_names[1:],
        ),
    )

    monkeypatch.setattr(
        explanation_module,
        "transform_weight_forecast_matrix",
        lambda *args, **kwargs: invalid_transformed,
    )

    with pytest.raises(
        ValueError,
        match="artifact output feature schema",
    ):
        explain_weight_forecast(
            future_matrix,
            artifact=artifact,
        )


def test_explain_rejects_transformed_feature_count_mismatch(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = artifacts[WeightForecastModelKind.RIDGE]
    transformed = transform_weight_forecast_matrix(
        future_matrix,
        preprocessor=artifact.preprocessor,
    )
    invalid_transformed = replace(
        transformed,
        features=transformed.features[:, :-1],
    )

    monkeypatch.setattr(
        explanation_module,
        "transform_weight_forecast_matrix",
        lambda *args, **kwargs: invalid_transformed,
    )

    with pytest.raises(
        ValueError,
        match="transformed feature count",
    ):
        explain_weight_forecast(
            future_matrix,
            artifact=artifact,
        )


def test_explain_rejects_transformed_sample_count_mismatch(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = artifacts[WeightForecastModelKind.RIDGE]
    transformed = transform_weight_forecast_matrix(
        future_matrix,
        preprocessor=artifact.preprocessor,
    )
    invalid_transformed = replace(
        transformed,
        samples=transformed.samples[:-1],
    )

    monkeypatch.setattr(
        explanation_module,
        "transform_weight_forecast_matrix",
        lambda *args, **kwargs: invalid_transformed,
    )

    with pytest.raises(
        ValueError,
        match="sample count",
    ):
        explain_weight_forecast(
            future_matrix,
            artifact=artifact,
        )


def test_explain_rejects_non_finite_transformed_features(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = artifacts[WeightForecastModelKind.RIDGE]
    transformed = transform_weight_forecast_matrix(
        future_matrix,
        preprocessor=artifact.preprocessor,
    )
    invalid_features = transformed.features.copy()
    invalid_features[0, 0] = np.nan
    invalid_transformed = replace(
        transformed,
        features=invalid_features,
    )

    monkeypatch.setattr(
        explanation_module,
        "transform_weight_forecast_matrix",
        lambda *args, **kwargs: invalid_transformed,
    )

    with pytest.raises(
        ValueError,
        match="transformed features",
    ):
        explain_weight_forecast(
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
            "expected row count",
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
                [70.0, 0.0, 71.0],
                dtype=np.float64,
            ),
            "greater than zero",
        ),
    ],
)
def test_explain_rejects_invalid_full_model_output(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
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
        explain_weight_forecast(
            future_matrix,
            artifact=artifacts[WeightForecastModelKind.DUMMY],
        )


def test_explain_rejects_invalid_reference_prediction(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = artifacts[WeightForecastModelKind.DUMMY]
    original_predict = artifact.model.predict

    def predict(features):
        if features.shape[0] == 1:
            return np.asarray(
                [np.nan],
                dtype=np.float64,
            )

        return original_predict(features)

    monkeypatch.setattr(
        artifact.model,
        "predict",
        predict,
    )

    with pytest.raises(
        ValueError,
        match="reference prediction.*finite",
    ):
        explain_weight_forecast(
            future_matrix,
            artifact=artifact,
        )


def test_explain_rejects_invalid_ablated_predictions(
    artifacts: dict[
        WeightForecastModelKind,
        WeightForecastModelArtifact,
    ],
    future_matrix: WeightForecastModelMatrix,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = artifacts[WeightForecastModelKind.DUMMY]
    original_predict = artifact.model.predict
    feature_count = len(artifact.output_feature_names)

    def predict(features):
        if features.shape[0] == feature_count:
            return np.full(
                shape=(feature_count,),
                fill_value=np.nan,
                dtype=np.float64,
            )

        return original_predict(features)

    monkeypatch.setattr(
        artifact.model,
        "predict",
        predict,
    )

    with pytest.raises(
        ValueError,
        match="ablated predictions.*finite",
    ):
        explain_weight_forecast(
            future_matrix,
            artifact=artifact,
        )


def test_validate_rejects_invalid_result_type() -> None:
    with pytest.raises(
        TypeError,
        match="result must be",
    ):
        validate_weight_forecast_explanation_result(object())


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
    explanation_result: WeightForecastExplanationResult,
    format_version,
) -> None:
    invalid_result = replace(
        explanation_result,
        artifact_format_version=format_version,
    )

    with pytest.raises(
        TypeError,
        match="artifact_format_version must be an integer",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


def test_validate_rejects_unsupported_format_version(
    explanation_result: WeightForecastExplanationResult,
) -> None:
    invalid_result = replace(
        explanation_result,
        artifact_format_version=2,
    )

    with pytest.raises(
        ValueError,
        match="unsupported",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


def test_validate_rejects_invalid_model_kind(
    explanation_result: WeightForecastExplanationResult,
) -> None:
    invalid_result = replace(
        explanation_result,
        model_kind="ridge",
    )

    with pytest.raises(
        TypeError,
        match="model_kind must be",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


def test_validate_rejects_non_tuple_explanations(
    explanation_result: WeightForecastExplanationResult,
) -> None:
    invalid_result = replace(
        explanation_result,
        explanations=list(explanation_result.explanations),
    )

    with pytest.raises(
        TypeError,
        match="explanations must be a tuple",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


def test_validate_rejects_invalid_explanation_object(
    explanation_result: WeightForecastExplanationResult,
) -> None:
    invalid_result = replace(
        explanation_result,
        explanations=(object(),),
    )

    with pytest.raises(
        TypeError,
        match="WeightForecastPredictionExplanation",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


def test_validate_rejects_duplicate_forecast_keys(
    explanation_result: WeightForecastExplanationResult,
) -> None:
    explanation = explanation_result.explanations[0]
    invalid_result = replace(
        explanation_result,
        explanations=(
            explanation,
            explanation,
        ),
    )

    with pytest.raises(
        ValueError,
        match="duplicate forecast keys",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


def test_validate_rejects_invalid_user_id(
    explanation_result: WeightForecastExplanationResult,
) -> None:
    explanation = replace(
        explanation_result.explanations[0],
        user_id=str(USER_ID),
    )
    invalid_result = replace(
        explanation_result,
        explanations=(explanation,),
    )

    with pytest.raises(
        TypeError,
        match="user_id must be a UUID",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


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
def test_validate_rejects_invalid_date(
    explanation_result: WeightForecastExplanationResult,
    field_name: str,
    field_value,
) -> None:
    explanation = replace(
        explanation_result.explanations[0],
        **{field_name: field_value},
    )
    invalid_result = replace(
        explanation_result,
        explanations=(explanation,),
    )

    with pytest.raises(
        TypeError,
        match=f"{field_name} must be a date",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


def test_validate_rejects_date_horizon_mismatch(
    explanation_result: WeightForecastExplanationResult,
) -> None:
    explanation = replace(
        explanation_result.explanations[0],
        horizon_days=14,
    )
    invalid_result = replace(
        explanation_result,
        explanations=(explanation,),
    )

    with pytest.raises(
        ValueError,
        match="dates must match horizon_days",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


@pytest.mark.parametrize(
    "field_name",
    [
        "predicted_weight_kg",
        "reference_weight_kg",
    ],
)
@pytest.mark.parametrize(
    "field_value",
    [
        True,
        None,
        float("nan"),
        float("inf"),
    ],
)
def test_validate_rejects_invalid_weight(
    explanation_result: WeightForecastExplanationResult,
    field_name: str,
    field_value,
) -> None:
    explanation = replace(
        explanation_result.explanations[0],
        **{field_name: field_value},
    )
    invalid_result = replace(
        explanation_result,
        explanations=(explanation,),
    )

    with pytest.raises(
        TypeError,
        match="finite real number",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


def test_validate_rejects_incorrect_prediction_change(
    explanation_result: WeightForecastExplanationResult,
) -> None:
    explanation = replace(
        explanation_result.explanations[0],
        prediction_change_from_reference_kg=999.0,
    )
    invalid_result = replace(
        explanation_result,
        explanations=(explanation,),
    )

    with pytest.raises(
        ValueError,
        match="must match predicted minus reference",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


def test_validate_rejects_incorrect_reconstruction(
    explanation_result: WeightForecastExplanationResult,
) -> None:
    source = explanation_result.explanations[0]
    explanation = replace(
        source,
        interaction_residual_kg=(source.interaction_residual_kg + 1.0),
    )
    invalid_result = replace(
        explanation_result,
        explanations=(explanation,),
    )

    with pytest.raises(
        ValueError,
        match="must reconstruct",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


def test_validate_rejects_non_tuple_feature_impacts(
    explanation_result: WeightForecastExplanationResult,
) -> None:
    explanation = replace(
        explanation_result.explanations[0],
        feature_impacts=list(explanation_result.explanations[0].feature_impacts),
    )
    invalid_result = replace(
        explanation_result,
        explanations=(explanation,),
    )

    with pytest.raises(
        TypeError,
        match="feature_impacts must be a tuple",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


def test_validate_rejects_feature_impact_count_mismatch(
    explanation_result: WeightForecastExplanationResult,
) -> None:
    explanation = replace(
        explanation_result.explanations[0],
        feature_impacts=(explanation_result.explanations[0].feature_impacts[:-1]),
    )
    invalid_result = replace(
        explanation_result,
        explanations=(explanation,),
    )

    with pytest.raises(
        ValueError,
        match="count must match top_n",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


def test_validate_rejects_invalid_feature_impact_object(
    explanation_result: WeightForecastExplanationResult,
) -> None:
    source = explanation_result.explanations[0]
    impacts = (
        object(),
        *source.feature_impacts[1:],
    )
    explanation = replace(
        source,
        feature_impacts=impacts,
    )
    invalid_result = replace(
        explanation_result,
        explanations=(explanation,),
    )

    with pytest.raises(
        TypeError,
        match="WeightForecastFeatureImpact",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


def test_validate_rejects_unknown_feature_name(
    explanation_result: WeightForecastExplanationResult,
) -> None:
    source = explanation_result.explanations[0]
    impact = replace(
        source.feature_impacts[0],
        feature_name="unknown_feature",
    )
    explanation = replace(
        source,
        feature_impacts=(
            impact,
            *source.feature_impacts[1:],
        ),
    )
    invalid_result = replace(
        explanation_result,
        explanations=(explanation,),
    )

    with pytest.raises(
        ValueError,
        match="preprocessed feature schema",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


def test_validate_rejects_duplicate_feature_names(
    explanation_result: WeightForecastExplanationResult,
) -> None:
    source = explanation_result.explanations[0]
    duplicate = replace(
        source.feature_impacts[1],
        feature_name=source.feature_impacts[0].feature_name,
    )
    explanation = replace(
        source,
        feature_impacts=(
            source.feature_impacts[0],
            duplicate,
            *source.feature_impacts[2:],
        ),
    )
    invalid_result = replace(
        explanation_result,
        explanations=(explanation,),
    )

    with pytest.raises(
        ValueError,
        match="duplicate feature names",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


def test_validate_rejects_incorrect_absolute_impact(
    explanation_result: WeightForecastExplanationResult,
) -> None:
    source = explanation_result.explanations[0]
    impact = replace(
        source.feature_impacts[0],
        absolute_impact_kg=(source.feature_impacts[0].absolute_impact_kg + 1.0),
    )
    explanation = replace(
        source,
        feature_impacts=(
            impact,
            *source.feature_impacts[1:],
        ),
    )
    invalid_result = replace(
        explanation_result,
        explanations=(explanation,),
    )

    with pytest.raises(
        ValueError,
        match=r"must equal abs\(impact_kg\)",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


def test_validate_rejects_unsorted_feature_impacts(
    explanation_result: WeightForecastExplanationResult,
) -> None:
    source = explanation_result.explanations[0]
    reversed_impacts = tuple(reversed(source.feature_impacts))
    explanation = replace(
        source,
        feature_impacts=reversed_impacts,
    )
    invalid_result = replace(
        explanation_result,
        explanations=(explanation,),
    )

    with pytest.raises(
        ValueError,
        match="must be sorted",
    ):
        validate_weight_forecast_explanation_result(invalid_result)


def test_validate_accepts_empty_explanations() -> None:
    result = WeightForecastExplanationResult(
        artifact_format_version=(WEIGHT_FORECAST_ARTIFACT_FORMAT_VERSION),
        model_kind=WeightForecastModelKind.RIDGE,
        top_n=10,
        explanations=(),
    )

    assert validate_weight_forecast_explanation_result(result) is None


def test_feature_impact_dataclass_can_represent_direction() -> None:
    positive = WeightForecastFeatureImpact(
        feature_name=(PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES[0]),
        feature_value=1.0,
        impact_kg=0.5,
        absolute_impact_kg=0.5,
    )
    negative = WeightForecastFeatureImpact(
        feature_name=(PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES[1]),
        feature_value=-1.0,
        impact_kg=-0.25,
        absolute_impact_kg=0.25,
    )

    assert positive.impact_kg > 0.0
    assert negative.impact_kg < 0.0
