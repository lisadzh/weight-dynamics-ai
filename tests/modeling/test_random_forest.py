from dataclasses import FrozenInstanceError, replace
from datetime import date, timedelta
from uuid import UUID

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor

from weight_dynamics.modeling import (
    DEFAULT_RANDOM_FOREST_CONFIGURATIONS,
    PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES,
    RANDOM_FOREST_RANDOM_STATE,
    WEIGHT_FORECAST_FEATURE_NAMES,
    ForecastMatrixSample,
    PreprocessedWeightForecastSplit,
    RandomForestCandidateEvaluation,
    RandomForestConfiguration,
    WeightForecastModelEvaluation,
    WeightForecastModelMatrix,
    WeightForecastRandomForestResult,
    WeightForecastTemporalSplit,
    preprocess_weight_forecast_split,
    train_weight_forecast_random_forest,
)

USER_ID = UUID("11111111-1111-1111-1111-111111111111")
FIRST_DAY = date(2024, 1, 1)

SMALL_CONFIGURATION = RandomForestConfiguration(
    n_estimators=8,
    max_depth=3,
    min_samples_leaf=1,
    max_features=1.0,
)
OTHER_SMALL_CONFIGURATION = RandomForestConfiguration(
    n_estimators=12,
    max_depth=None,
    min_samples_leaf=1,
    max_features=0.5,
)
SMALL_CONFIGURATIONS = (
    SMALL_CONFIGURATION,
    OTHER_SMALL_CONFIGURATION,
)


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
) -> PreprocessedWeightForecastSplit:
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


def train_small_forest(
    split: PreprocessedWeightForecastSplit | None = None,
) -> WeightForecastRandomForestResult:
    return train_weight_forecast_random_forest(
        split or make_preprocessed_split(),
        configurations=SMALL_CONFIGURATIONS,
    )


def test_default_configurations_are_stable() -> None:
    assert DEFAULT_RANDOM_FOREST_CONFIGURATIONS == (
        RandomForestConfiguration(
            n_estimators=200,
            max_depth=4,
            min_samples_leaf=2,
            max_features=0.5,
        ),
        RandomForestConfiguration(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=2,
            max_features=0.75,
        ),
        RandomForestConfiguration(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=1,
            max_features=1.0,
        ),
    )
    assert RANDOM_FOREST_RANDOM_STATE == 42


def test_training_returns_fitted_random_forest_result() -> None:
    result = train_small_forest()

    assert isinstance(
        result,
        WeightForecastRandomForestResult,
    )
    assert isinstance(result.model, RandomForestRegressor)
    assert isinstance(
        result.evaluation,
        WeightForecastModelEvaluation,
    )
    assert hasattr(result.model, "estimators_")


def test_selected_model_uses_reproducible_parameters() -> None:
    result = train_small_forest()
    configuration = result.selected_configuration

    assert result.model.n_estimators == (configuration.n_estimators)
    assert result.model.max_depth == configuration.max_depth
    assert result.model.min_samples_leaf == (configuration.min_samples_leaf)
    assert result.model.max_features == (configuration.max_features)
    assert result.model.random_state == 42
    assert result.model.n_jobs == 1
    assert result.model.bootstrap is True
    assert result.model.oob_score is False


def test_candidate_order_is_preserved() -> None:
    configurations = (
        OTHER_SMALL_CONFIGURATION,
        SMALL_CONFIGURATION,
    )

    result = train_weight_forecast_random_forest(
        make_preprocessed_split(),
        configurations=configurations,
    )

    assert tuple(candidate.configuration for candidate in result.candidates) == configurations
    assert all(
        isinstance(
            candidate,
            RandomForestCandidateEvaluation,
        )
        for candidate in result.candidates
    )


def test_selected_configuration_has_lowest_validation_mae() -> None:
    result = train_small_forest()

    expected_index = min(
        range(len(result.candidates)),
        key=lambda index: (
            result.candidates[index].validation_metrics.mean_absolute_error_kg,
            index,
        ),
    )

    assert result.selected_configuration == (result.candidates[expected_index].configuration)


def test_equal_validation_errors_select_first_candidate() -> None:
    split = make_preprocessed_split(
        train_features=[0.0, 0.0, 0.0, 0.0],
        train_targets=[2.0, 2.0, 2.0, 2.0],
        validation_features=[0.0, 0.0],
        validation_targets=[2.0, 2.0],
        test_features=[0.0, 0.0],
        test_targets=[2.0, 2.0],
    )
    configurations = (
        OTHER_SMALL_CONFIGURATION,
        SMALL_CONFIGURATION,
    )

    result = train_weight_forecast_random_forest(
        split,
        configurations=configurations,
    )

    assert result.selected_configuration == configurations[0]
    assert result.candidates[0].validation_metrics.mean_absolute_error_kg == 0.0
    assert result.candidates[1].validation_metrics.mean_absolute_error_kg == 0.0


def test_training_is_deterministic() -> None:
    split = make_preprocessed_split()

    first_result = train_small_forest(split)
    second_result = train_small_forest(split)

    assert first_result.selected_configuration == second_result.selected_configuration
    assert first_result.model.feature_importances_ == (
        pytest.approx(second_result.model.feature_importances_)
    )
    assert first_result.evaluation.train_predictions == (
        pytest.approx(second_result.evaluation.train_predictions)
    )
    assert first_result.evaluation.validation_predictions == (
        pytest.approx(second_result.evaluation.validation_predictions)
    )
    assert first_result.evaluation.test_predictions == (
        pytest.approx(second_result.evaluation.test_predictions)
    )


def test_test_targets_do_not_affect_selection_or_model() -> None:
    first_result = train_small_forest(
        make_preprocessed_split(
            test_targets=[6.0, 7.0],
        )
    )
    second_result = train_small_forest(
        make_preprocessed_split(
            test_targets=[600.0, 700.0],
        )
    )

    assert first_result.selected_configuration == second_result.selected_configuration
    assert [candidate.validation_metrics for candidate in first_result.candidates] == [
        candidate.validation_metrics for candidate in second_result.candidates
    ]
    assert first_result.model.feature_importances_ == (
        pytest.approx(second_result.model.feature_importances_)
    )
    assert first_result.evaluation.test_predictions == (
        pytest.approx(second_result.evaluation.test_predictions)
    )


def test_selected_model_is_fitted_only_on_train() -> None:
    first_result = train_weight_forecast_random_forest(
        make_preprocessed_split(
            validation_targets=[4.0, 5.0],
            test_targets=[6.0, 7.0],
        ),
        configurations=[SMALL_CONFIGURATION],
    )
    second_result = train_weight_forecast_random_forest(
        make_preprocessed_split(
            validation_targets=[400.0, 500.0],
            test_targets=[600.0, 700.0],
        ),
        configurations=[SMALL_CONFIGURATION],
    )

    assert first_result.model.feature_importances_ == (
        pytest.approx(second_result.model.feature_importances_)
    )
    assert first_result.evaluation.train_predictions == (
        pytest.approx(second_result.evaluation.train_predictions)
    )
    assert first_result.evaluation.validation_predictions == (
        pytest.approx(second_result.evaluation.validation_predictions)
    )


def test_candidates_contain_validation_metrics_only() -> None:
    result = train_small_forest()

    for candidate in result.candidates:
        assert candidate.validation_metrics.sample_count == 2
        assert candidate.validation_metrics.mean_absolute_error_kg >= 0
        assert candidate.validation_metrics.root_mean_squared_error_kg >= 0


def test_result_contains_metrics_for_all_partitions() -> None:
    result = train_small_forest()

    assert result.evaluation.train_metrics.sample_count == 4
    assert result.evaluation.validation_metrics.sample_count == 2
    assert result.evaluation.test_metrics.sample_count == 2
    assert result.evaluation.train_predictions.shape == (4,)
    assert result.evaluation.validation_predictions.shape == (2,)
    assert result.evaluation.test_predictions.shape == (2,)


def test_single_sample_partition_has_no_r2_score() -> None:
    split = make_preprocessed_split(
        validation_features=[4.0],
        validation_targets=[4.0],
        test_features=[5.0],
        test_targets=[5.0],
    )

    result = train_weight_forecast_random_forest(
        split,
        configurations=[SMALL_CONFIGURATION],
    )

    assert result.evaluation.validation_metrics.r2_score is None
    assert result.evaluation.test_metrics.r2_score is None


def test_result_preserves_split_metadata() -> None:
    split = make_preprocessed_split()

    result = train_small_forest(split)

    assert result.validation_start_date == split.validation_start_date
    assert result.test_start_date == split.test_start_date
    assert result.preprocessor is split.preprocessor


def test_prediction_arrays_are_float64_and_read_only() -> None:
    result = train_small_forest()

    prediction_arrays = (
        result.evaluation.train_predictions,
        result.evaluation.validation_predictions,
        result.evaluation.test_predictions,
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
    original_validation_targets = split.validation.targets.copy()
    original_test_features = split.test.features.copy()
    original_test_targets = split.test.targets.copy()

    train_small_forest(split)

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
        split.validation.targets,
        original_validation_targets,
    )
    assert np.array_equal(
        split.test.features,
        original_test_features,
    )
    assert np.array_equal(
        split.test.targets,
        original_test_targets,
    )


def test_feature_importances_are_finite() -> None:
    result = train_weight_forecast_random_forest(
        make_preprocessed_split(),
        configurations=[SMALL_CONFIGURATION],
    )

    assert result.model.feature_importances_.shape == (
        len(PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES),
    )
    assert np.isfinite(result.model.feature_importances_).all()
    assert result.model.feature_importances_.sum() == (pytest.approx(1.0))


def test_training_accepts_configuration_generator() -> None:
    configurations = (configuration for configuration in SMALL_CONFIGURATIONS)

    result = train_weight_forecast_random_forest(
        make_preprocessed_split(),
        configurations=configurations,
    )

    assert len(result.candidates) == 2


def test_max_features_is_normalized_to_float() -> None:
    configuration = RandomForestConfiguration(
        n_estimators=5,
        max_depth=2,
        min_samples_leaf=1,
        max_features=1,
    )

    result = train_weight_forecast_random_forest(
        make_preprocessed_split(),
        configurations=[configuration],
    )

    assert result.selected_configuration.max_features == 1.0
    assert type(result.selected_configuration.max_features) is float
    assert result.model.max_features == 1.0


def test_result_objects_are_immutable_and_use_slots() -> None:
    result = train_small_forest()

    with pytest.raises(FrozenInstanceError):
        result.selected_configuration = SMALL_CONFIGURATION

    with pytest.raises(FrozenInstanceError):
        result.candidates[0].configuration = SMALL_CONFIGURATION

    with pytest.raises(FrozenInstanceError):
        result.selected_configuration.max_depth = 10

    assert not hasattr(result, "__dict__")
    assert not hasattr(result.candidates[0], "__dict__")
    assert not hasattr(
        result.selected_configuration,
        "__dict__",
    )


@pytest.mark.parametrize(
    "configurations",
    [
        [],
        (),
    ],
)
def test_training_rejects_empty_configuration_collection(
    configurations: object,
) -> None:
    with pytest.raises(
        ValueError,
        match="at least one candidate",
    ):
        train_weight_forecast_random_forest(
            make_preprocessed_split(),
            configurations=configurations,
        )


@pytest.mark.parametrize(
    "configurations",
    [
        "configuration",
        b"configuration",
        None,
    ],
)
def test_training_rejects_invalid_configuration_iterable(
    configurations: object,
) -> None:
    with pytest.raises(
        TypeError,
        match="must be an iterable",
    ):
        train_weight_forecast_random_forest(
            make_preprocessed_split(),
            configurations=configurations,
        )


@pytest.mark.parametrize(
    "configuration",
    [
        object(),
        None,
        1,
    ],
)
def test_training_rejects_non_configuration_candidate(
    configuration: object,
) -> None:
    with pytest.raises(
        TypeError,
        match="RandomForestConfiguration",
    ):
        train_weight_forecast_random_forest(
            make_preprocessed_split(),
            configurations=[configuration],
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
def test_training_rejects_invalid_n_estimators(
    value: object,
) -> None:
    configuration = replace(
        SMALL_CONFIGURATION,
        n_estimators=value,
    )

    with pytest.raises(
        ValueError,
        match="n_estimators",
    ):
        train_weight_forecast_random_forest(
            make_preprocessed_split(),
            configurations=[configuration],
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
def test_training_rejects_invalid_max_depth(
    value: object,
) -> None:
    configuration = replace(
        SMALL_CONFIGURATION,
        max_depth=value,
    )

    with pytest.raises(
        ValueError,
        match="max_depth",
    ):
        train_weight_forecast_random_forest(
            make_preprocessed_split(),
            configurations=[configuration],
        )


def test_training_accepts_none_max_depth() -> None:
    result = train_weight_forecast_random_forest(
        make_preprocessed_split(),
        configurations=[OTHER_SMALL_CONFIGURATION],
    )

    assert result.selected_configuration.max_depth is None
    assert result.model.max_depth is None


@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        True,
        1.5,
    ],
)
def test_training_rejects_invalid_min_samples_leaf(
    value: object,
) -> None:
    configuration = replace(
        SMALL_CONFIGURATION,
        min_samples_leaf=value,
    )

    with pytest.raises(
        ValueError,
        match="min_samples_leaf",
    ):
        train_weight_forecast_random_forest(
            make_preprocessed_split(),
            configurations=[configuration],
        )


@pytest.mark.parametrize(
    "value",
    [
        True,
        "0.5",
        None,
    ],
)
def test_training_rejects_non_real_max_features(
    value: object,
) -> None:
    configuration = replace(
        SMALL_CONFIGURATION,
        max_features=value,
    )

    with pytest.raises(
        TypeError,
        match="max_features",
    ):
        train_weight_forecast_random_forest(
            make_preprocessed_split(),
            configurations=[configuration],
        )


@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        1.01,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_training_rejects_invalid_numeric_max_features(
    value: float,
) -> None:
    configuration = replace(
        SMALL_CONFIGURATION,
        max_features=value,
    )

    with pytest.raises(
        ValueError,
        match="at most one",
    ):
        train_weight_forecast_random_forest(
            make_preprocessed_split(),
            configurations=[configuration],
        )


def test_training_rejects_duplicate_configurations() -> None:
    with pytest.raises(
        ValueError,
        match="must be unique",
    ):
        train_weight_forecast_random_forest(
            make_preprocessed_split(),
            configurations=[
                SMALL_CONFIGURATION,
                SMALL_CONFIGURATION,
            ],
        )


def test_training_rejects_non_preprocessed_split() -> None:
    with pytest.raises(
        TypeError,
        match="PreprocessedWeightForecastSplit",
    ):
        train_weight_forecast_random_forest(
            object(),
            configurations=[SMALL_CONFIGURATION],
        )


def test_training_rejects_non_finite_targets() -> None:
    split = make_preprocessed_split()
    invalid_targets = split.train.targets.copy()
    invalid_targets[0] = np.nan
    invalid_train = replace(
        split.train,
        targets=invalid_targets,
    )

    with pytest.raises(
        ValueError,
        match="targets must be finite",
    ):
        train_weight_forecast_random_forest(
            replace(split, train=invalid_train),
            configurations=[SMALL_CONFIGURATION],
        )


def test_training_rejects_invalid_feature_schema() -> None:
    split = make_preprocessed_split()
    invalid_train = replace(
        split.train,
        feature_names=("invalid",),
    )

    with pytest.raises(
        ValueError,
        match="preprocessed feature schema",
    ):
        train_weight_forecast_random_forest(
            replace(split, train=invalid_train),
            configurations=[SMALL_CONFIGURATION],
        )


def test_training_rejects_empty_partition() -> None:
    split = make_preprocessed_split()
    empty_test = WeightForecastModelMatrix(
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
        train_weight_forecast_random_forest(
            replace(split, test=empty_test),
            configurations=[SMALL_CONFIGURATION],
        )
