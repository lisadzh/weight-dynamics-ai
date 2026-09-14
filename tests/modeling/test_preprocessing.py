from dataclasses import FrozenInstanceError, replace
from datetime import date, timedelta
from uuid import UUID

import numpy as np
import pytest
from sklearn.pipeline import FeatureUnion

from weight_dynamics.modeling import (
    PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES,
    WEIGHT_FORECAST_FEATURE_NAMES,
    FittedWeightForecastPreprocessor,
    ForecastMatrixSample,
    PreprocessedWeightForecastSplit,
    WeightForecastModelMatrix,
    WeightForecastTemporalSplit,
    fit_weight_forecast_preprocessor,
    preprocess_weight_forecast_split,
    transform_weight_forecast_matrix,
)

USER_ID = UUID("11111111-1111-1111-1111-111111111111")
FIRST_DAY = date(2024, 1, 1)
FEATURE_COUNT = len(WEIGHT_FORECAST_FEATURE_NAMES)
PREPROCESSED_FEATURE_COUNT = len(PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES)


def make_features(
    row_count: int,
    *,
    fill_value: float = 0.0,
) -> np.ndarray:
    return np.full(
        (
            row_count,
            FEATURE_COUNT,
        ),
        fill_value,
        dtype=np.float64,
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


def make_matrix(
    features: np.ndarray,
    *,
    start_offset: int = 0,
    targets: np.ndarray | None = None,
) -> WeightForecastModelMatrix:
    row_count = features.shape[0]

    if targets is None:
        targets = np.asarray(
            [70.0 + index for index in range(row_count)],
            dtype=np.float64,
        )

    return WeightForecastModelMatrix(
        feature_names=WEIGHT_FORECAST_FEATURE_NAMES,
        features=features,
        targets=targets,
        samples=tuple(
            make_sample(
                start_offset + index,
            )
            for index in range(row_count)
        ),
    )


def make_train_matrix() -> WeightForecastModelMatrix:
    features = make_features(3)
    weight_index = WEIGHT_FORECAST_FEATURE_NAMES.index("weight_current_kg")
    features[:, weight_index] = [
        1.0,
        np.nan,
        3.0,
    ]

    return make_matrix(features)


def make_split(
    *,
    train: WeightForecastModelMatrix | None = None,
    validation: WeightForecastModelMatrix | None = None,
    test: WeightForecastModelMatrix | None = None,
) -> WeightForecastTemporalSplit:
    if train is None:
        train = make_train_matrix()

    if validation is None:
        validation = make_matrix(
            make_features(2),
            start_offset=10,
        )

    if test is None:
        test = make_matrix(
            make_features(2),
            start_offset=20,
        )

    return WeightForecastTemporalSplit(
        validation_start_date=(FIRST_DAY + timedelta(days=10)),
        test_start_date=(FIRST_DAY + timedelta(days=20)),
        train=train,
        validation=validation,
        test=test,
        purged_samples=(make_sample(9),),
    )


def test_preprocessed_schema_is_stable_and_unique() -> None:
    assert FEATURE_COUNT == 92
    assert PREPROCESSED_FEATURE_COUNT == 184
    assert len(set(PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES)) == 184

    assert (
        PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES[:FEATURE_COUNT] == WEIGHT_FORECAST_FEATURE_NAMES
    )
    assert (
        PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES[FEATURE_COUNT] == "forecast_horizon_days_missing"
    )
    assert (
        PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES[-1]
        == "health_window_28d_stress_level_observed_days_missing"
    )


def test_fit_returns_fitted_artifact_with_schemas() -> None:
    preprocessor = fit_weight_forecast_preprocessor(make_train_matrix())

    assert isinstance(
        preprocessor,
        FittedWeightForecastPreprocessor,
    )
    assert isinstance(
        preprocessor.transformer,
        FeatureUnion,
    )
    assert preprocessor.input_feature_names == WEIGHT_FORECAST_FEATURE_NAMES
    assert preprocessor.output_feature_names == PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES


def test_median_imputation_scaling_and_indicator() -> None:
    train = make_train_matrix()
    preprocessor = fit_weight_forecast_preprocessor(train)
    transformed = transform_weight_forecast_matrix(
        train,
        preprocessor=preprocessor,
    )
    feature_index = WEIGHT_FORECAST_FEATURE_NAMES.index("weight_current_kg")
    indicator_index = FEATURE_COUNT + feature_index

    np.testing.assert_allclose(
        transformed.features[
            :,
            feature_index,
        ],
        np.asarray(
            [
                -1.224744871391589,
                0.0,
                1.224744871391589,
            ]
        ),
    )
    np.testing.assert_array_equal(
        transformed.features[
            :,
            indicator_index,
        ],
        np.asarray(
            [
                0.0,
                1.0,
                0.0,
            ]
        ),
    )
    assert np.isfinite(transformed.features).all()


def test_fully_missing_training_column_is_preserved() -> None:
    features = make_features(3)
    feature_index = WEIGHT_FORECAST_FEATURE_NAMES.index("weight_lag_28d_kg")
    features[:, feature_index] = np.nan
    train = make_matrix(features)

    preprocessor = fit_weight_forecast_preprocessor(train)
    transformed_train = transform_weight_forecast_matrix(
        train,
        preprocessor=preprocessor,
    )

    validation_features = make_features(1)
    validation_features[0, feature_index] = 5.0
    transformed_validation = transform_weight_forecast_matrix(
        make_matrix(
            validation_features,
            start_offset=10,
        ),
        preprocessor=preprocessor,
    )
    indicator_index = FEATURE_COUNT + feature_index

    assert transformed_train.features.shape == (
        3,
        184,
    )
    assert transformed_train.features[
        :,
        feature_index,
    ].tolist() == [
        0.0,
        0.0,
        0.0,
    ]
    assert transformed_train.features[
        :,
        indicator_index,
    ].tolist() == [
        1.0,
        1.0,
        1.0,
    ]
    assert (
        transformed_validation.features[
            0,
            feature_index,
        ]
        == 5.0
    )
    assert (
        transformed_validation.features[
            0,
            indicator_index,
        ]
        == 0.0
    )


def test_fully_missing_training_matrix_keeps_all_features() -> None:
    train = make_matrix(
        make_features(
            2,
            fill_value=np.nan,
        )
    )

    preprocessor = fit_weight_forecast_preprocessor(train)
    transformed = transform_weight_forecast_matrix(
        train,
        preprocessor=preprocessor,
    )

    assert transformed.features.shape == (
        2,
        184,
    )
    np.testing.assert_array_equal(
        transformed.features[
            :,
            :FEATURE_COUNT,
        ],
        np.zeros(
            (
                2,
                FEATURE_COUNT,
            )
        ),
    )
    np.testing.assert_array_equal(
        transformed.features[
            :,
            FEATURE_COUNT:,
        ],
        np.ones(
            (
                2,
                FEATURE_COUNT,
            )
        ),
    )


def test_new_validation_missingness_gets_indicator() -> None:
    train = make_matrix(make_features(2))
    feature_index = WEIGHT_FORECAST_FEATURE_NAMES.index("health_current_steps")
    validation_features = make_features(1)
    validation_features[
        0,
        feature_index,
    ] = np.nan

    preprocessor = fit_weight_forecast_preprocessor(train)
    transformed = transform_weight_forecast_matrix(
        make_matrix(
            validation_features,
            start_offset=10,
        ),
        preprocessor=preprocessor,
    )

    assert (
        transformed.features[
            0,
            feature_index,
        ]
        == 0.0
    )
    assert (
        transformed.features[
            0,
            FEATURE_COUNT + feature_index,
        ]
        == 1.0
    )


def test_split_preprocessing_fits_only_on_train() -> None:
    feature_index = WEIGHT_FORECAST_FEATURE_NAMES.index("weight_current_kg")

    train_features = make_features(2)
    train_features[:, feature_index] = [
        0.0,
        2.0,
    ]

    validation_features = make_features(1)
    validation_features[
        0,
        feature_index,
    ] = np.nan

    test_features = make_features(1)
    test_features[
        0,
        feature_index,
    ] = 100.0

    split = make_split(
        train=make_matrix(
            train_features,
        ),
        validation=make_matrix(
            validation_features,
            start_offset=10,
        ),
        test=make_matrix(
            test_features,
            start_offset=20,
        ),
    )

    result = preprocess_weight_forecast_split(split)

    assert result.validation.features[
        0,
        feature_index,
    ] == pytest.approx(0.0)
    assert result.test.features[
        0,
        feature_index,
    ] == pytest.approx(99.0)


def test_preprocessed_split_preserves_metadata() -> None:
    split = make_split()

    result = preprocess_weight_forecast_split(split)

    assert isinstance(
        result,
        PreprocessedWeightForecastSplit,
    )
    assert result.validation_start_date == split.validation_start_date
    assert result.test_start_date == split.test_start_date
    assert result.purged_samples == split.purged_samples

    assert result.train.samples == split.train.samples
    assert result.validation.samples == split.validation.samples
    assert result.test.samples == split.test.samples


def test_targets_are_not_scaled_or_imputed() -> None:
    train = make_train_matrix()
    original_targets = train.targets.copy()
    preprocessor = fit_weight_forecast_preprocessor(train)

    transformed = transform_weight_forecast_matrix(
        train,
        preprocessor=preprocessor,
    )

    np.testing.assert_array_equal(
        transformed.targets,
        original_targets,
    )


def test_transform_preserves_nan_in_inference_targets() -> None:
    preprocessor = fit_weight_forecast_preprocessor(make_train_matrix())
    inference = make_matrix(
        make_features(1),
        start_offset=30,
        targets=np.asarray(
            [
                np.nan,
            ],
            dtype=np.float64,
        ),
    )

    transformed = transform_weight_forecast_matrix(
        inference,
        preprocessor=preprocessor,
    )

    assert np.isnan(transformed.targets[0])
    assert np.isfinite(transformed.features).all()


def test_empty_validation_and_test_are_supported() -> None:
    empty_features = make_features(0)
    empty_targets = np.empty(
        (0,),
        dtype=np.float64,
    )
    empty_validation = make_matrix(
        empty_features,
        start_offset=10,
        targets=empty_targets,
    )
    empty_test = make_matrix(
        empty_features.copy(),
        start_offset=20,
        targets=empty_targets.copy(),
    )

    result = preprocess_weight_forecast_split(
        make_split(
            validation=empty_validation,
            test=empty_test,
        )
    )

    assert result.validation.features.shape == (
        0,
        184,
    )
    assert result.validation.targets.shape == (0,)
    assert result.test.features.shape == (
        0,
        184,
    )
    assert result.test.targets.shape == (0,)


def test_transformed_arrays_are_read_only() -> None:
    preprocessor = fit_weight_forecast_preprocessor(make_train_matrix())
    transformed = transform_weight_forecast_matrix(
        make_train_matrix(),
        preprocessor=preprocessor,
    )

    assert transformed.features.flags.writeable is False
    assert transformed.targets.flags.writeable is False

    with pytest.raises(
        ValueError,
        match="read-only",
    ):
        transformed.features[0, 0] = 100

    with pytest.raises(
        ValueError,
        match="read-only",
    ):
        transformed.targets[0] = 100


def test_preprocessing_does_not_modify_source_arrays() -> None:
    train = make_train_matrix()
    original_features = train.features.copy()
    original_targets = train.targets.copy()

    preprocessor = fit_weight_forecast_preprocessor(train)
    transform_weight_forecast_matrix(
        train,
        preprocessor=preprocessor,
    )

    np.testing.assert_array_equal(
        train.features,
        original_features,
    )
    np.testing.assert_array_equal(
        train.targets,
        original_targets,
    )


def test_preprocessing_results_are_immutable_and_use_slots() -> None:
    preprocessor = fit_weight_forecast_preprocessor(make_train_matrix())
    result = preprocess_weight_forecast_split(make_split())

    assert not hasattr(
        preprocessor,
        "__dict__",
    )
    assert not hasattr(
        result,
        "__dict__",
    )

    with pytest.raises(FrozenInstanceError):
        preprocessor.input_feature_names = ()

    with pytest.raises(FrozenInstanceError):
        result.test_start_date = date(2025, 1, 1)


def test_fit_rejects_empty_training_matrix() -> None:
    empty_matrix = make_matrix(
        make_features(0),
        targets=np.empty(
            (0,),
            dtype=np.float64,
        ),
    )

    with pytest.raises(
        ValueError,
        match="at least one row",
    ):
        fit_weight_forecast_preprocessor(empty_matrix)


def test_fit_rejects_unlabeled_training_target() -> None:
    train = make_train_matrix()
    invalid_targets = train.targets.copy()
    invalid_targets[0] = np.nan

    with pytest.raises(
        ValueError,
        match="finite targets",
    ):
        fit_weight_forecast_preprocessor(
            replace(
                train,
                targets=invalid_targets,
            )
        )


def test_fit_rejects_non_matrix_object() -> None:
    with pytest.raises(
        TypeError,
        match="WeightForecastModelMatrix",
    ):
        fit_weight_forecast_preprocessor(object())


def test_transform_rejects_non_preprocessor_object() -> None:
    with pytest.raises(
        TypeError,
        match="FittedWeightForecastPreprocessor",
    ):
        transform_weight_forecast_matrix(
            make_train_matrix(),
            preprocessor=object(),
        )


def test_preprocess_rejects_non_temporal_split() -> None:
    with pytest.raises(
        TypeError,
        match="WeightForecastTemporalSplit",
    ):
        preprocess_weight_forecast_split(object())


def test_transform_rejects_invalid_preprocessor() -> None:
    valid = fit_weight_forecast_preprocessor(make_train_matrix())
    invalid_preprocessors = (
        (
            replace(
                valid,
                transformer=object(),
            ),
            TypeError,
            "transformer must be a FeatureUnion",
        ),
        (
            replace(
                valid,
                input_feature_names=("invalid",),
            ),
            ValueError,
            "input schema is inconsistent",
        ),
        (
            replace(
                valid,
                output_feature_names=("invalid",),
            ),
            ValueError,
            "output schema is inconsistent",
        ),
    )

    for (
        invalid_preprocessor,
        expected_error,
        message,
    ) in invalid_preprocessors:
        with pytest.raises(
            expected_error,
            match=message,
        ):
            transform_weight_forecast_matrix(
                make_train_matrix(),
                preprocessor=invalid_preprocessor,
            )


def test_preprocessing_rejects_invalid_raw_matrices() -> None:
    matrix = make_train_matrix()
    duplicate_names = (
        "duplicate",
        *matrix.feature_names[1:],
    )
    invalid_features = matrix.features.copy()
    invalid_features[0, 0] = np.inf
    invalid_targets = matrix.targets.copy()
    invalid_targets[0] = np.inf

    invalid_cases = (
        (
            replace(
                matrix,
                feature_names=duplicate_names,
            ),
            ValueError,
            "raw forecast feature schema",
        ),
        (
            replace(
                matrix,
                features=matrix.features[0],
            ),
            ValueError,
            "two-dimensional",
        ),
        (
            replace(
                matrix,
                features=matrix.features.astype(np.float32),
            ),
            TypeError,
            "Feature matrix must use float64",
        ),
        (
            replace(
                matrix,
                features=matrix.features[:, :-1],
            ),
            ValueError,
            "columns are inconsistent",
        ),
        (
            replace(
                matrix,
                targets=matrix.targets.reshape(-1, 1),
            ),
            ValueError,
            "one-dimensional",
        ),
        (
            replace(
                matrix,
                targets=matrix.targets.astype(np.float32),
            ),
            TypeError,
            "Target vector must use float64",
        ),
        (
            replace(
                matrix,
                targets=matrix.targets[:-1],
            ),
            ValueError,
            "different lengths",
        ),
        (
            replace(
                matrix,
                samples=matrix.samples[:-1],
            ),
            ValueError,
            "different lengths",
        ),
        (
            replace(
                matrix,
                features=invalid_features,
            ),
            ValueError,
            "cannot contain infinite",
        ),
        (
            replace(
                matrix,
                targets=invalid_targets,
            ),
            ValueError,
            "Target vector cannot contain infinite",
        ),
    )

    preprocessor = fit_weight_forecast_preprocessor(matrix)

    for (
        invalid_matrix,
        expected_error,
        message,
    ) in invalid_cases:
        with pytest.raises(
            expected_error,
            match=message,
        ):
            transform_weight_forecast_matrix(
                invalid_matrix,
                preprocessor=preprocessor,
            )
