from dataclasses import (
    FrozenInstanceError,
    fields,
    replace,
)
from datetime import date, datetime, timedelta
from uuid import UUID

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from weight_dynamics.modeling import (
    WEIGHT_FORECAST_FEATURE_NAMES,
    ForecastMatrixSample,
    RandomForestConfiguration,
    WeightForecastBaselineResult,
    WeightForecastCandidateComparison,
    WeightForecastModelEvaluation,
    WeightForecastModelKind,
    WeightForecastModelMatrix,
    WeightForecastModelSelectionResult,
    WeightForecastRandomForestResult,
    WeightForecastTemporalSplit,
    preprocess_weight_forecast_split,
    select_weight_forecast_model,
    train_weight_forecast_baselines,
    train_weight_forecast_random_forest,
)

USER_ID = UUID("11111111-1111-1111-1111-111111111111")
FIRST_DAY = date(2024, 1, 1)

SMALL_FOREST_CONFIGURATION = RandomForestConfiguration(
    n_estimators=8,
    max_depth=3,
    min_samples_leaf=1,
    max_features=1.0,
)

TrainedResults = tuple[
    WeightForecastBaselineResult,
    WeightForecastRandomForestResult,
]


def make_sample(
    offset: int,
) -> ForecastMatrixSample:
    feature_date = FIRST_DAY + timedelta(days=offset)

    return ForecastMatrixSample(
        user_id=USER_ID,
        feature_date=feature_date,
        target_date=feature_date + timedelta(days=1),
        horizon_days=1,
        target_measurement_count=1,
        has_target_measurement=True,
    )


def make_raw_matrix(
    feature_values: list[float],
    target_values: list[float],
    *,
    start_offset: int,
) -> WeightForecastModelMatrix:
    features = np.zeros(
        (
            len(feature_values),
            len(WEIGHT_FORECAST_FEATURE_NAMES),
        ),
        dtype=np.float64,
    )
    features[:, 0] = feature_values
    targets = np.asarray(
        target_values,
        dtype=np.float64,
    )
    samples = tuple(make_sample(start_offset + index) for index in range(len(feature_values)))

    return WeightForecastModelMatrix(
        feature_names=WEIGHT_FORECAST_FEATURE_NAMES,
        features=features,
        targets=targets,
        samples=samples,
    )


def make_preprocessed_split():
    raw_split = WeightForecastTemporalSplit(
        validation_start_date=FIRST_DAY + timedelta(days=100),
        test_start_date=FIRST_DAY + timedelta(days=200),
        train=make_raw_matrix(
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 1.0, 2.0, 3.0],
            start_offset=0,
        ),
        validation=make_raw_matrix(
            [4.0, 5.0],
            [4.0, 5.0],
            start_offset=100,
        ),
        test=make_raw_matrix(
            [6.0, 7.0],
            [6.0, 7.0],
            start_offset=200,
        ),
        purged_samples=(make_sample(99),),
    )

    return preprocess_weight_forecast_split(
        raw_split,
    )


def train_results() -> TrainedResults:
    split = make_preprocessed_split()

    baseline_result = train_weight_forecast_baselines(
        split,
        ridge_alphas=[1.0],
    )
    random_forest_result = train_weight_forecast_random_forest(
        split,
        configurations=[
            SMALL_FOREST_CONFIGURATION,
        ],
    )

    return baseline_result, random_forest_result


@pytest.fixture(scope="module")
def trained_results() -> TrainedResults:
    return train_results()


def replace_validation_mae(
    evaluation: WeightForecastModelEvaluation,
    value: float,
) -> WeightForecastModelEvaluation:
    validation_metrics = replace(
        evaluation.validation_metrics,
        mean_absolute_error_kg=value,
        root_mean_squared_error_kg=value,
    )

    return replace(
        evaluation,
        validation_metrics=validation_metrics,
    )


def replace_test_mae(
    evaluation: WeightForecastModelEvaluation,
    value: float,
) -> WeightForecastModelEvaluation:
    test_metrics = replace(
        evaluation.test_metrics,
        mean_absolute_error_kg=value,
        root_mean_squared_error_kg=value,
    )

    return replace(
        evaluation,
        test_metrics=test_metrics,
    )


def force_validation_maes(
    results: TrainedResults,
    *,
    dummy_mae: float,
    ridge_mae: float,
    random_forest_mae: float,
) -> TrainedResults:
    baseline_result, random_forest_result = results

    return (
        replace(
            baseline_result,
            dummy_evaluation=replace_validation_mae(
                baseline_result.dummy_evaluation,
                dummy_mae,
            ),
            ridge_evaluation=replace_validation_mae(
                baseline_result.ridge_evaluation,
                ridge_mae,
            ),
        ),
        replace(
            random_forest_result,
            evaluation=replace_validation_mae(
                random_forest_result.evaluation,
                random_forest_mae,
            ),
        ),
    )


def test_model_kind_values_are_stable() -> None:
    assert [model_kind.value for model_kind in WeightForecastModelKind] == [
        "dummy",
        "ridge",
        "random_forest",
    ]


def test_selection_returns_complete_result(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = trained_results

    result = select_weight_forecast_model(
        baseline_result,
        random_forest_result,
    )

    assert isinstance(
        result,
        WeightForecastModelSelectionResult,
    )
    assert len(result.candidates) == 3
    assert isinstance(
        result.selected_evaluation,
        WeightForecastModelEvaluation,
    )


def test_candidate_order_prefers_simpler_models(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = trained_results

    result = select_weight_forecast_model(
        baseline_result,
        random_forest_result,
    )

    assert tuple(candidate.model_kind for candidate in result.candidates) == (
        WeightForecastModelKind.DUMMY,
        WeightForecastModelKind.RIDGE,
        WeightForecastModelKind.RANDOM_FOREST,
    )


def test_comparison_entries_contain_validation_only() -> None:
    assert [field.name for field in fields(WeightForecastCandidateComparison)] == [
        "model_kind",
        "validation_metrics",
    ]


def test_dummy_can_win_selection(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = force_validation_maes(
        trained_results,
        dummy_mae=1.0,
        ridge_mae=2.0,
        random_forest_mae=3.0,
    )

    result = select_weight_forecast_model(
        baseline_result,
        random_forest_result,
    )

    assert result.selected_model_kind is WeightForecastModelKind.DUMMY
    assert result.selected_model is (baseline_result.dummy_model)
    assert result.selected_evaluation is (baseline_result.dummy_evaluation)
    assert isinstance(result.selected_model, DummyRegressor)


def test_ridge_can_win_selection(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = force_validation_maes(
        trained_results,
        dummy_mae=2.0,
        ridge_mae=1.0,
        random_forest_mae=3.0,
    )

    result = select_weight_forecast_model(
        baseline_result,
        random_forest_result,
    )

    assert result.selected_model_kind is WeightForecastModelKind.RIDGE
    assert result.selected_model is (baseline_result.ridge_model)
    assert result.selected_evaluation is (baseline_result.ridge_evaluation)
    assert isinstance(result.selected_model, Ridge)


def test_random_forest_can_win_selection(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = force_validation_maes(
        trained_results,
        dummy_mae=3.0,
        ridge_mae=2.0,
        random_forest_mae=1.0,
    )

    result = select_weight_forecast_model(
        baseline_result,
        random_forest_result,
    )

    assert result.selected_model_kind is WeightForecastModelKind.RANDOM_FOREST
    assert result.selected_model is (random_forest_result.model)
    assert result.selected_evaluation is (random_forest_result.evaluation)
    assert isinstance(
        result.selected_model,
        RandomForestRegressor,
    )


def test_complete_tie_selects_dummy(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = force_validation_maes(
        trained_results,
        dummy_mae=1.0,
        ridge_mae=1.0,
        random_forest_mae=1.0,
    )

    result = select_weight_forecast_model(
        baseline_result,
        random_forest_result,
    )

    assert result.selected_model_kind is WeightForecastModelKind.DUMMY


def test_learned_model_tie_selects_ridge(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = force_validation_maes(
        trained_results,
        dummy_mae=2.0,
        ridge_mae=1.0,
        random_forest_mae=1.0,
    )

    result = select_weight_forecast_model(
        baseline_result,
        random_forest_result,
    )

    assert result.selected_model_kind is WeightForecastModelKind.RIDGE


def test_improvement_over_dummy_is_calculated(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = force_validation_maes(
        trained_results,
        dummy_mae=3.5,
        ridge_mae=1.25,
        random_forest_mae=2.0,
    )

    result = select_weight_forecast_model(
        baseline_result,
        random_forest_result,
    )

    assert result.validation_mae_improvement_over_dummy_kg == pytest.approx(2.25)


def test_dummy_winner_has_zero_improvement(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = force_validation_maes(
        trained_results,
        dummy_mae=1.0,
        ridge_mae=2.0,
        random_forest_mae=3.0,
    )

    result = select_weight_forecast_model(
        baseline_result,
        random_forest_result,
    )

    assert result.validation_mae_improvement_over_dummy_kg == 0.0


def test_test_metrics_do_not_affect_selection(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = force_validation_maes(
        trained_results,
        dummy_mae=3.0,
        ridge_mae=1.0,
        random_forest_mae=2.0,
    )

    first_result = select_weight_forecast_model(
        baseline_result,
        random_forest_result,
    )

    changed_baseline_result = replace(
        baseline_result,
        dummy_evaluation=replace_test_mae(
            baseline_result.dummy_evaluation,
            0.0,
        ),
        ridge_evaluation=replace_test_mae(
            baseline_result.ridge_evaluation,
            1000.0,
        ),
    )
    changed_random_forest_result = replace(
        random_forest_result,
        evaluation=replace_test_mae(
            random_forest_result.evaluation,
            0.0,
        ),
    )

    second_result = select_weight_forecast_model(
        changed_baseline_result,
        changed_random_forest_result,
    )

    assert first_result.selected_model_kind is WeightForecastModelKind.RIDGE
    assert second_result.selected_model_kind is WeightForecastModelKind.RIDGE
    assert first_result.candidates == second_result.candidates


def test_result_preserves_common_metadata(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = trained_results

    result = select_weight_forecast_model(
        baseline_result,
        random_forest_result,
    )

    assert result.validation_start_date == baseline_result.validation_start_date
    assert result.test_start_date == baseline_result.test_start_date
    assert result.preprocessor is baseline_result.preprocessor
    assert result.baseline_result is baseline_result
    assert result.random_forest_result is random_forest_result


def test_result_and_candidates_are_immutable(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = trained_results

    result = select_weight_forecast_model(
        baseline_result,
        random_forest_result,
    )

    with pytest.raises(FrozenInstanceError):
        result.selected_model_kind = WeightForecastModelKind.DUMMY

    with pytest.raises(FrozenInstanceError):
        result.candidates[0].model_kind = WeightForecastModelKind.RIDGE

    assert not hasattr(result, "__dict__")
    assert not hasattr(result.candidates[0], "__dict__")


def test_selection_rejects_invalid_baseline_result(
    trained_results: TrainedResults,
) -> None:
    _, random_forest_result = trained_results

    with pytest.raises(
        TypeError,
        match="WeightForecastBaselineResult",
    ):
        select_weight_forecast_model(
            object(),
            random_forest_result,
        )


def test_selection_rejects_invalid_random_forest_result(
    trained_results: TrainedResults,
) -> None:
    baseline_result, _ = trained_results

    with pytest.raises(
        TypeError,
        match="WeightForecastRandomForestResult",
    ):
        select_weight_forecast_model(
            baseline_result,
            object(),
        )


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        (
            "validation_start_date",
            datetime(2024, 4, 10),
        ),
        (
            "test_start_date",
            datetime(2024, 7, 19),
        ),
    ],
)
def test_selection_rejects_datetime_boundaries(
    trained_results: TrainedResults,
    field_name: str,
    value: datetime,
) -> None:
    baseline_result, random_forest_result = trained_results
    invalid_baseline_result = replace(
        baseline_result,
        **{field_name: value},
    )

    with pytest.raises(
        TypeError,
        match="must be a date",
    ):
        select_weight_forecast_model(
            invalid_baseline_result,
            random_forest_result,
        )


def test_selection_rejects_reversed_boundaries(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = trained_results
    invalid_baseline_result = replace(
        baseline_result,
        validation_start_date=(baseline_result.test_start_date),
    )

    with pytest.raises(
        ValueError,
        match="must precede",
    ):
        select_weight_forecast_model(
            invalid_baseline_result,
            random_forest_result,
        )


def test_selection_rejects_different_boundaries(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = trained_results
    invalid_random_forest_result = replace(
        random_forest_result,
        test_start_date=(random_forest_result.test_start_date + timedelta(days=1)),
    )

    with pytest.raises(
        ValueError,
        match="identical temporal boundaries",
    ):
        select_weight_forecast_model(
            baseline_result,
            invalid_random_forest_result,
        )


def test_selection_rejects_different_preprocessors() -> None:
    first_baseline_result, _ = train_results()
    _, second_random_forest_result = train_results()

    with pytest.raises(
        ValueError,
        match="same fitted preprocessor",
    ):
        select_weight_forecast_model(
            first_baseline_result,
            second_random_forest_result,
        )


def test_selection_rejects_invalid_evaluation_type(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = trained_results
    invalid_baseline_result = replace(
        baseline_result,
        ridge_evaluation=object(),
    )

    with pytest.raises(
        TypeError,
        match="WeightForecastModelEvaluation",
    ):
        select_weight_forecast_model(
            invalid_baseline_result,
            random_forest_result,
        )


def test_selection_rejects_invalid_metrics_type(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = trained_results
    invalid_evaluation = replace(
        baseline_result.dummy_evaluation,
        validation_metrics=object(),
    )
    invalid_baseline_result = replace(
        baseline_result,
        dummy_evaluation=invalid_evaluation,
    )

    with pytest.raises(
        TypeError,
        match="WeightForecastRegressionMetrics",
    ):
        select_weight_forecast_model(
            invalid_baseline_result,
            random_forest_result,
        )


@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        True,
        1.5,
    ],
)
def test_selection_rejects_invalid_sample_count(
    trained_results: TrainedResults,
    value: object,
) -> None:
    baseline_result, random_forest_result = trained_results
    invalid_metrics = replace(
        baseline_result.dummy_evaluation.validation_metrics,
        sample_count=value,
    )
    invalid_evaluation = replace(
        baseline_result.dummy_evaluation,
        validation_metrics=invalid_metrics,
    )
    invalid_baseline_result = replace(
        baseline_result,
        dummy_evaluation=invalid_evaluation,
    )

    with pytest.raises(
        ValueError,
        match="sample_count",
    ):
        select_weight_forecast_model(
            invalid_baseline_result,
            random_forest_result,
        )


@pytest.mark.parametrize(
    "value",
    [
        True,
        "1",
        None,
    ],
)
def test_selection_rejects_non_numeric_mae(
    trained_results: TrainedResults,
    value: object,
) -> None:
    baseline_result, random_forest_result = trained_results
    invalid_metrics = replace(
        baseline_result.dummy_evaluation.validation_metrics,
        mean_absolute_error_kg=value,
    )
    invalid_evaluation = replace(
        baseline_result.dummy_evaluation,
        validation_metrics=invalid_metrics,
    )
    invalid_baseline_result = replace(
        baseline_result,
        dummy_evaluation=invalid_evaluation,
    )

    with pytest.raises(
        TypeError,
        match="mean_absolute_error_kg",
    ):
        select_weight_forecast_model(
            invalid_baseline_result,
            random_forest_result,
        )


@pytest.mark.parametrize(
    "value",
    [
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_selection_rejects_invalid_numeric_mae(
    trained_results: TrainedResults,
    value: float,
) -> None:
    baseline_result, random_forest_result = trained_results
    invalid_metrics = replace(
        baseline_result.dummy_evaluation.validation_metrics,
        mean_absolute_error_kg=value,
    )
    invalid_evaluation = replace(
        baseline_result.dummy_evaluation,
        validation_metrics=invalid_metrics,
    )
    invalid_baseline_result = replace(
        baseline_result,
        dummy_evaluation=invalid_evaluation,
    )

    with pytest.raises(
        ValueError,
        match="non-negative",
    ):
        select_weight_forecast_model(
            invalid_baseline_result,
            random_forest_result,
        )


@pytest.mark.parametrize(
    "value",
    [
        True,
        "1",
        object(),
    ],
)
def test_selection_rejects_non_numeric_r2(
    trained_results: TrainedResults,
    value: object,
) -> None:
    baseline_result, random_forest_result = trained_results
    invalid_metrics = replace(
        baseline_result.dummy_evaluation.validation_metrics,
        r2_score=value,
    )
    invalid_evaluation = replace(
        baseline_result.dummy_evaluation,
        validation_metrics=invalid_metrics,
    )
    invalid_baseline_result = replace(
        baseline_result,
        dummy_evaluation=invalid_evaluation,
    )

    with pytest.raises(
        TypeError,
        match="r2_score",
    ):
        select_weight_forecast_model(
            invalid_baseline_result,
            random_forest_result,
        )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_selection_rejects_non_finite_r2(
    trained_results: TrainedResults,
    value: float,
) -> None:
    baseline_result, random_forest_result = trained_results
    invalid_metrics = replace(
        baseline_result.dummy_evaluation.validation_metrics,
        r2_score=value,
    )
    invalid_evaluation = replace(
        baseline_result.dummy_evaluation,
        validation_metrics=invalid_metrics,
    )
    invalid_baseline_result = replace(
        baseline_result,
        dummy_evaluation=invalid_evaluation,
    )

    with pytest.raises(
        ValueError,
        match="r2_score must be finite",
    ):
        select_weight_forecast_model(
            invalid_baseline_result,
            random_forest_result,
        )


def test_selection_rejects_non_array_predictions(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = trained_results
    invalid_evaluation = replace(
        baseline_result.dummy_evaluation,
        validation_predictions=[1.0, 2.0],
    )
    invalid_baseline_result = replace(
        baseline_result,
        dummy_evaluation=invalid_evaluation,
    )

    with pytest.raises(
        TypeError,
        match="NumPy array",
    ):
        select_weight_forecast_model(
            invalid_baseline_result,
            random_forest_result,
        )


def test_selection_rejects_invalid_prediction_shape(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = trained_results
    invalid_predictions = baseline_result.dummy_evaluation.validation_predictions.reshape(-1, 1)
    invalid_evaluation = replace(
        baseline_result.dummy_evaluation,
        validation_predictions=invalid_predictions,
    )
    invalid_baseline_result = replace(
        baseline_result,
        dummy_evaluation=invalid_evaluation,
    )

    with pytest.raises(
        ValueError,
        match="one-dimensional",
    ):
        select_weight_forecast_model(
            invalid_baseline_result,
            random_forest_result,
        )


def test_selection_rejects_invalid_prediction_dtype(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = trained_results
    invalid_predictions = baseline_result.dummy_evaluation.validation_predictions.astype(np.float32)
    invalid_evaluation = replace(
        baseline_result.dummy_evaluation,
        validation_predictions=invalid_predictions,
    )
    invalid_baseline_result = replace(
        baseline_result,
        dummy_evaluation=invalid_evaluation,
    )

    with pytest.raises(
        TypeError,
        match="float64",
    ):
        select_weight_forecast_model(
            invalid_baseline_result,
            random_forest_result,
        )


def test_selection_rejects_prediction_count_mismatch(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = trained_results
    invalid_predictions = baseline_result.dummy_evaluation.validation_predictions[:-1]
    invalid_evaluation = replace(
        baseline_result.dummy_evaluation,
        validation_predictions=invalid_predictions,
    )
    invalid_baseline_result = replace(
        baseline_result,
        dummy_evaluation=invalid_evaluation,
    )

    with pytest.raises(
        ValueError,
        match="counts must match",
    ):
        select_weight_forecast_model(
            invalid_baseline_result,
            random_forest_result,
        )


def test_selection_rejects_non_finite_predictions(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = trained_results
    invalid_predictions = baseline_result.dummy_evaluation.validation_predictions.copy()
    invalid_predictions[0] = np.nan
    invalid_evaluation = replace(
        baseline_result.dummy_evaluation,
        validation_predictions=invalid_predictions,
    )
    invalid_baseline_result = replace(
        baseline_result,
        dummy_evaluation=invalid_evaluation,
    )

    with pytest.raises(
        ValueError,
        match="predictions must be finite",
    ):
        select_weight_forecast_model(
            invalid_baseline_result,
            random_forest_result,
        )


def test_selection_rejects_different_sample_counts(
    trained_results: TrainedResults,
) -> None:
    baseline_result, random_forest_result = trained_results
    original_evaluation = random_forest_result.evaluation
    extra_prediction = np.asarray(
        [
            *original_evaluation.validation_predictions,
            0.0,
        ],
        dtype=np.float64,
    )
    changed_validation_metrics = replace(
        original_evaluation.validation_metrics,
        sample_count=3,
    )
    changed_evaluation = replace(
        original_evaluation,
        validation_metrics=changed_validation_metrics,
        validation_predictions=extra_prediction,
    )
    invalid_random_forest_result = replace(
        random_forest_result,
        evaluation=changed_evaluation,
    )

    with pytest.raises(
        ValueError,
        match="identical sample counts",
    ):
        select_weight_forecast_model(
            baseline_result,
            invalid_random_forest_result,
        )
