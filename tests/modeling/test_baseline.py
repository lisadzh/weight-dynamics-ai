from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta
from math import sqrt
from uuid import UUID

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

from weight_dynamics.modeling import (
    DEFAULT_RIDGE_ALPHAS,
    PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES,
    WEIGHT_FORECAST_FEATURE_NAMES,
    FittedWeightForecastPreprocessor,
    ForecastMatrixSample,
    RidgeAlphaEvaluation,
    WeightForecastBaselineResult,
    WeightForecastModelEvaluation,
    WeightForecastModelMatrix,
    WeightForecastRegressionMetrics,
    WeightForecastTemporalSplit,
    preprocess_weight_forecast_split,
    train_weight_forecast_baselines,
)

USER_ID = UUID("11111111-1111-1111-1111-111111111111")
FIRST_DAY = date(2024, 1, 1)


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


def make_preprocessed_split(
    *,
    train_features: list[float] | None = None,
    train_targets: list[float] | None = None,
    validation_features: list[float] | None = None,
    validation_targets: list[float] | None = None,
    test_features: list[float] | None = None,
    test_targets: list[float] | None = None,
):
    raw_split = WeightForecastTemporalSplit(
        validation_start_date=FIRST_DAY + timedelta(days=100),
        test_start_date=FIRST_DAY + timedelta(days=200),
        train=make_raw_matrix(
            train_features or [0.0, 1.0, 2.0, 3.0],
            train_targets or [0.0, 1.0, 2.0, 3.0],
            start_offset=0,
        ),
        validation=make_raw_matrix(
            validation_features or [4.0, 5.0],
            validation_targets or [4.0, 5.0],
            start_offset=100,
        ),
        test=make_raw_matrix(
            test_features or [6.0, 7.0],
            test_targets or [6.0, 7.0],
            start_offset=200,
        ),
        purged_samples=(make_sample(99),),
    )

    return preprocess_weight_forecast_split(
        raw_split,
    )


def test_default_ridge_alphas_are_stable() -> None:
    assert DEFAULT_RIDGE_ALPHAS == (
        0.01,
        0.1,
        1.0,
        10.0,
        100.0,
    )


def test_training_returns_fitted_baseline_result() -> None:
    split = make_preprocessed_split()

    result = train_weight_forecast_baselines(split)

    assert isinstance(
        result,
        WeightForecastBaselineResult,
    )
    assert isinstance(result.dummy_model, DummyRegressor)
    assert isinstance(result.ridge_model, Ridge)
    assert isinstance(
        result.dummy_evaluation,
        WeightForecastModelEvaluation,
    )
    assert isinstance(
        result.ridge_evaluation,
        WeightForecastModelEvaluation,
    )


def test_dummy_model_predicts_training_median() -> None:
    result = train_weight_forecast_baselines(make_preprocessed_split())

    assert result.dummy_evaluation.train_predictions == pytest.approx([1.5, 1.5, 1.5, 1.5])
    assert result.dummy_evaluation.validation_predictions == pytest.approx([1.5, 1.5])
    assert result.dummy_evaluation.test_predictions == pytest.approx([1.5, 1.5])


def test_candidate_order_is_preserved() -> None:
    result = train_weight_forecast_baselines(
        make_preprocessed_split(),
        ridge_alphas=[10, 0.1, 1],
    )

    assert [candidate.alpha for candidate in result.ridge_candidates] == [10.0, 0.1, 1.0]
    assert all(isinstance(candidate, RidgeAlphaEvaluation) for candidate in result.ridge_candidates)


def test_selected_alpha_has_lowest_validation_mae() -> None:
    result = train_weight_forecast_baselines(
        make_preprocessed_split(),
    )

    expected_candidate = min(
        result.ridge_candidates,
        key=lambda candidate: (
            candidate.validation_metrics.mean_absolute_error_kg,
            candidate.alpha,
        ),
    )

    assert result.selected_ridge_alpha == expected_candidate.alpha
    assert result.ridge_model.alpha == expected_candidate.alpha


def test_equal_validation_errors_select_smallest_alpha() -> None:
    split = make_preprocessed_split(
        train_features=[0.0, 0.0, 0.0],
        train_targets=[1.0, 2.0, 3.0],
        validation_features=[0.0, 0.0],
        validation_targets=[2.0, 2.0],
        test_features=[0.0, 0.0],
        test_targets=[2.0, 2.0],
    )

    result = train_weight_forecast_baselines(
        split,
        ridge_alphas=[10, 0.1, 1],
    )

    assert result.selected_ridge_alpha == 0.1


def test_test_targets_do_not_affect_model_selection() -> None:
    first_result = train_weight_forecast_baselines(
        make_preprocessed_split(
            test_targets=[6.0, 7.0],
        )
    )
    second_result = train_weight_forecast_baselines(
        make_preprocessed_split(
            test_targets=[600.0, 700.0],
        )
    )

    assert first_result.selected_ridge_alpha == second_result.selected_ridge_alpha
    assert [candidate.validation_metrics for candidate in first_result.ridge_candidates] == [
        candidate.validation_metrics for candidate in second_result.ridge_candidates
    ]
    assert first_result.ridge_model.coef_ == pytest.approx(second_result.ridge_model.coef_)
    assert first_result.ridge_model.intercept_ == pytest.approx(
        second_result.ridge_model.intercept_
    )


def test_selected_model_is_fitted_only_on_train() -> None:
    first_result = train_weight_forecast_baselines(
        make_preprocessed_split(
            validation_targets=[4.0, 5.0],
            test_targets=[6.0, 7.0],
        ),
        ridge_alphas=[1.0],
    )
    second_result = train_weight_forecast_baselines(
        make_preprocessed_split(
            validation_targets=[400.0, 500.0],
            test_targets=[600.0, 700.0],
        ),
        ridge_alphas=[1.0],
    )

    assert first_result.ridge_model.coef_ == pytest.approx(second_result.ridge_model.coef_)
    assert first_result.ridge_model.intercept_ == pytest.approx(
        second_result.ridge_model.intercept_
    )
    assert first_result.dummy_model.constant_ == pytest.approx(second_result.dummy_model.constant_)


def test_dummy_metrics_are_calculated_in_kilograms() -> None:
    result = train_weight_forecast_baselines(make_preprocessed_split())
    evaluation = result.dummy_evaluation

    assert evaluation.train_metrics == (
        WeightForecastRegressionMetrics(
            sample_count=4,
            mean_absolute_error_kg=1.0,
            root_mean_squared_error_kg=pytest.approx(sqrt(1.25)),
            r2_score=0.0,
        )
    )
    assert evaluation.validation_metrics.mean_absolute_error_kg == pytest.approx(3.0)
    assert evaluation.validation_metrics.root_mean_squared_error_kg == pytest.approx(sqrt(9.25))
    assert evaluation.test_metrics.mean_absolute_error_kg == pytest.approx(5.0)


def test_single_sample_partition_has_no_r2_score() -> None:
    split = make_preprocessed_split(
        validation_features=[4.0],
        validation_targets=[4.0],
        test_features=[5.0],
        test_targets=[5.0],
    )

    result = train_weight_forecast_baselines(split)

    assert result.validation_start_date == (FIRST_DAY + timedelta(days=100))
    assert result.dummy_evaluation.validation_metrics.r2_score is None
    assert result.ridge_evaluation.test_metrics.r2_score is None


def test_result_preserves_split_metadata() -> None:
    split = make_preprocessed_split()

    result = train_weight_forecast_baselines(split)

    assert result.validation_start_date == split.validation_start_date
    assert result.test_start_date == split.test_start_date
    assert result.preprocessor is split.preprocessor


def test_prediction_arrays_are_float64_and_read_only() -> None:
    result = train_weight_forecast_baselines(make_preprocessed_split())

    prediction_arrays = (
        result.dummy_evaluation.train_predictions,
        result.dummy_evaluation.validation_predictions,
        result.dummy_evaluation.test_predictions,
        result.ridge_evaluation.train_predictions,
        result.ridge_evaluation.validation_predictions,
        result.ridge_evaluation.test_predictions,
    )

    for predictions in prediction_arrays:
        assert predictions.dtype == np.dtype(np.float64)
        assert predictions.ndim == 1
        assert predictions.flags.writeable is False


def test_training_does_not_modify_split_arrays() -> None:
    split = make_preprocessed_split()
    original_train_features = split.train.features.copy()
    original_train_targets = split.train.targets.copy()
    original_validation_features = split.validation.features.copy()
    original_test_features = split.test.features.copy()

    train_weight_forecast_baselines(split)

    assert np.array_equal(
        split.train.features,
        original_train_features,
    )
    assert np.array_equal(
        split.train.targets,
        original_train_targets,
    )
    assert np.array_equal(
        split.validation.features,
        original_validation_features,
    )
    assert np.array_equal(
        split.test.features,
        original_test_features,
    )


def test_training_accepts_alpha_generator() -> None:
    alphas = (value for value in [0.1, 1.0, 10.0])

    result = train_weight_forecast_baselines(
        make_preprocessed_split(),
        ridge_alphas=alphas,
    )

    assert len(result.ridge_candidates) == 3


def test_training_accepts_numpy_real_alphas() -> None:
    result = train_weight_forecast_baselines(
        make_preprocessed_split(),
        ridge_alphas=[
            np.float64("0.1"),
            np.float64("1"),
        ],
    )

    assert [candidate.alpha for candidate in result.ridge_candidates] == [0.1, 1.0]


def test_result_objects_are_immutable_and_use_slots() -> None:
    result = train_weight_forecast_baselines(make_preprocessed_split())

    with pytest.raises(FrozenInstanceError):
        result.selected_ridge_alpha = 100.0

    with pytest.raises(FrozenInstanceError):
        result.ridge_evaluation.test_metrics.r2_score = 1.0

    assert not hasattr(result, "__dict__")
    assert not hasattr(
        result.ridge_evaluation,
        "__dict__",
    )
    assert not hasattr(
        result.ridge_evaluation.test_metrics,
        "__dict__",
    )


@pytest.mark.parametrize(
    "ridge_alphas",
    [
        [],
        (),
    ],
)
def test_training_rejects_empty_alpha_collection(
    ridge_alphas: object,
) -> None:
    with pytest.raises(
        ValueError,
        match="at least one",
    ):
        train_weight_forecast_baselines(
            make_preprocessed_split(),
            ridge_alphas=ridge_alphas,
        )


@pytest.mark.parametrize(
    "value",
    [
        True,
        "1",
        None,
        object(),
    ],
)
def test_training_rejects_non_real_alpha(
    value: object,
) -> None:
    with pytest.raises(
        TypeError,
        match="real number",
    ):
        train_weight_forecast_baselines(
            make_preprocessed_split(),
            ridge_alphas=[value],
        )


@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_training_rejects_invalid_numeric_alpha(
    value: float,
) -> None:
    with pytest.raises(
        ValueError,
        match="greater than zero",
    ):
        train_weight_forecast_baselines(
            make_preprocessed_split(),
            ridge_alphas=[value],
        )


def test_training_rejects_duplicate_alphas() -> None:
    with pytest.raises(
        ValueError,
        match="must be unique",
    ):
        train_weight_forecast_baselines(
            make_preprocessed_split(),
            ridge_alphas=[1, 1.0],
        )


@pytest.mark.parametrize(
    "ridge_alphas",
    [
        "0.1",
        b"0.1",
        None,
    ],
)
def test_training_rejects_invalid_alpha_iterable(
    ridge_alphas: object,
) -> None:
    with pytest.raises(
        TypeError,
        match="iterable",
    ):
        train_weight_forecast_baselines(
            make_preprocessed_split(),
            ridge_alphas=ridge_alphas,
        )


def test_training_rejects_non_preprocessed_split() -> None:
    with pytest.raises(
        TypeError,
        match="PreprocessedWeightForecastSplit",
    ):
        train_weight_forecast_baselines(object())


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
def test_training_rejects_datetime_boundaries(
    field_name: str,
    value: datetime,
) -> None:
    invalid_split = replace(
        make_preprocessed_split(),
        **{field_name: value},
    )

    with pytest.raises(
        TypeError,
        match="must be a date",
    ):
        train_weight_forecast_baselines(invalid_split)


def test_training_rejects_reversed_boundaries() -> None:
    split = make_preprocessed_split()
    invalid_split = replace(
        split,
        validation_start_date=split.test_start_date,
    )

    with pytest.raises(
        ValueError,
        match="must precede",
    ):
        train_weight_forecast_baselines(invalid_split)


def test_training_rejects_invalid_preprocessor_type() -> None:
    invalid_split = replace(
        make_preprocessed_split(),
        preprocessor=object(),
    )

    with pytest.raises(
        TypeError,
        match="preprocessor must be fitted",
    ):
        train_weight_forecast_baselines(invalid_split)


def test_training_rejects_invalid_preprocessor_schema() -> None:
    split = make_preprocessed_split()
    invalid_preprocessor = replace(
        split.preprocessor,
        output_feature_names=("invalid",),
    )
    invalid_split = replace(
        split,
        preprocessor=invalid_preprocessor,
    )

    with pytest.raises(
        ValueError,
        match="invalid output schema",
    ):
        train_weight_forecast_baselines(invalid_split)


@pytest.mark.parametrize(
    "partition_name",
    [
        "train",
        "validation",
        "test",
    ],
)
def test_training_rejects_non_matrix_partition(
    partition_name: str,
) -> None:
    invalid_split = replace(
        make_preprocessed_split(),
        **{partition_name: object()},
    )

    with pytest.raises(
        TypeError,
        match="WeightForecastModelMatrix",
    ):
        train_weight_forecast_baselines(invalid_split)


def test_training_rejects_invalid_matrix_schema() -> None:
    split = make_preprocessed_split()
    invalid_matrix = replace(
        split.train,
        feature_names=("invalid",),
    )

    with pytest.raises(
        ValueError,
        match="preprocessed feature schema",
    ):
        train_weight_forecast_baselines(replace(split, train=invalid_matrix))


def test_training_rejects_invalid_feature_arrays() -> None:
    split = make_preprocessed_split()
    matrix = split.train
    feature_count = len(PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES)

    invalid_features = [
        matrix.features.tolist(),
        matrix.features[0],
        matrix.features.astype(np.float32),
        np.zeros(
            (matrix.features.shape[0], feature_count - 1),
            dtype=np.float64,
        ),
        np.full(
            matrix.features.shape,
            np.inf,
            dtype=np.float64,
        ),
    ]

    for features in invalid_features:
        invalid_matrix = replace(
            matrix,
            features=features,
        )

        with pytest.raises((TypeError, ValueError)):
            train_weight_forecast_baselines(replace(split, train=invalid_matrix))


def test_training_rejects_invalid_target_arrays() -> None:
    split = make_preprocessed_split()
    matrix = split.train

    invalid_targets = [
        matrix.targets.tolist(),
        matrix.targets.reshape(-1, 1),
        matrix.targets.astype(np.float32),
        matrix.targets[:-1],
        np.full(
            matrix.targets.shape,
            np.nan,
            dtype=np.float64,
        ),
        np.full(
            matrix.targets.shape,
            np.inf,
            dtype=np.float64,
        ),
    ]

    for targets in invalid_targets:
        invalid_matrix = replace(
            matrix,
            targets=targets,
        )

        with pytest.raises((TypeError, ValueError)):
            train_weight_forecast_baselines(replace(split, train=invalid_matrix))


def test_training_rejects_sample_count_mismatch() -> None:
    split = make_preprocessed_split()
    invalid_matrix = replace(
        split.train,
        samples=split.train.samples[:-1],
    )

    with pytest.raises(
        ValueError,
        match="features and samples",
    ):
        train_weight_forecast_baselines(replace(split, train=invalid_matrix))


def test_training_rejects_empty_partition() -> None:
    split = make_preprocessed_split()
    empty_matrix = WeightForecastModelMatrix(
        feature_names=(PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES),
        features=np.empty(
            (
                0,
                len(PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES),
            ),
            dtype=np.float64,
        ),
        targets=np.empty(0, dtype=np.float64),
        samples=(),
    )

    with pytest.raises(
        ValueError,
        match="at least one sample",
    ):
        train_weight_forecast_baselines(replace(split, test=empty_matrix))


def test_result_keeps_fitted_preprocessor_type() -> None:
    result = train_weight_forecast_baselines(make_preprocessed_split())

    assert isinstance(
        result.preprocessor,
        FittedWeightForecastPreprocessor,
    )
