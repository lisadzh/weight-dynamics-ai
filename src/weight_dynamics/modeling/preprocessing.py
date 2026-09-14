"""Fit leakage-safe preprocessing and transform forecast matrices."""

from dataclasses import dataclass
from datetime import date

import numpy as np
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from weight_dynamics.modeling.model_matrix import (
    WEIGHT_FORECAST_FEATURE_NAMES,
    ForecastMatrixSample,
    WeightForecastModelMatrix,
)
from weight_dynamics.modeling.temporal_split import (
    WeightForecastTemporalSplit,
)

PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES = (
    *WEIGHT_FORECAST_FEATURE_NAMES,
    *(f"{feature_name}_missing" for feature_name in WEIGHT_FORECAST_FEATURE_NAMES),
)


@dataclass(frozen=True, slots=True, eq=False)
class FittedWeightForecastPreprocessor:
    """Fitted transformer and its input and output schemas."""

    transformer: FeatureUnion
    input_feature_names: tuple[str, ...]
    output_feature_names: tuple[str, ...]


@dataclass(frozen=True, slots=True, eq=False)
class PreprocessedWeightForecastSplit:
    """Preprocessed matrices created from one temporal split."""

    validation_start_date: date
    test_start_date: date
    preprocessor: FittedWeightForecastPreprocessor
    train: WeightForecastModelMatrix
    validation: WeightForecastModelMatrix
    test: WeightForecastModelMatrix
    purged_samples: tuple[ForecastMatrixSample, ...]


def _validate_raw_matrix(
    matrix: WeightForecastModelMatrix,
) -> None:
    """Validate one raw model matrix before preprocessing."""

    if not isinstance(matrix, WeightForecastModelMatrix):
        raise TypeError(
            "matrix must be a WeightForecastModelMatrix.",
        )

    if matrix.feature_names != WEIGHT_FORECAST_FEATURE_NAMES:
        raise ValueError(
            "Matrix does not use the raw forecast feature schema.",
        )

    if matrix.features.ndim != 2:
        raise ValueError(
            "Feature values must form a two-dimensional matrix.",
        )

    if matrix.features.dtype != np.float64:
        raise TypeError(
            "Feature matrix must use float64.",
        )

    if matrix.features.shape[1] != len(matrix.feature_names):
        raise ValueError(
            "Feature names and matrix columns are inconsistent.",
        )

    if matrix.targets.ndim != 1:
        raise ValueError(
            "Target values must form a one-dimensional vector.",
        )

    if matrix.targets.dtype != np.float64:
        raise TypeError(
            "Target vector must use float64.",
        )

    row_count = matrix.features.shape[0]

    if matrix.targets.shape[0] != row_count or len(matrix.samples) != row_count:
        raise ValueError(
            "Features, targets, and samples have different lengths.",
        )

    if np.isinf(matrix.features).any():
        raise ValueError(
            "Feature matrix cannot contain infinite values.",
        )

    if np.isinf(matrix.targets).any():
        raise ValueError(
            "Target vector cannot contain infinite values.",
        )


def _build_transformer() -> FeatureUnion:
    """Create an unfitted transformer with a stable output width."""

    return FeatureUnion(
        transformer_list=[
            (
                "scaled_values",
                Pipeline(
                    steps=[
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="median",
                                keep_empty_features=True,
                            ),
                        ),
                        (
                            "scaler",
                            StandardScaler(),
                        ),
                    ]
                ),
            ),
            (
                "missing_indicators",
                MissingIndicator(
                    features="all",
                    sparse=False,
                ),
            ),
        ]
    )


def _validate_preprocessor(
    preprocessor: FittedWeightForecastPreprocessor,
) -> None:
    """Validate a fitted preprocessing artifact."""

    if not isinstance(
        preprocessor,
        FittedWeightForecastPreprocessor,
    ):
        raise TypeError(
            "preprocessor must be a FittedWeightForecastPreprocessor.",
        )

    if not isinstance(
        preprocessor.transformer,
        FeatureUnion,
    ):
        raise TypeError(
            "Preprocessor transformer must be a FeatureUnion.",
        )

    if preprocessor.input_feature_names != WEIGHT_FORECAST_FEATURE_NAMES:
        raise ValueError(
            "Preprocessor input schema is inconsistent.",
        )

    if preprocessor.output_feature_names != PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES:
        raise ValueError(
            "Preprocessor output schema is inconsistent.",
        )


def fit_weight_forecast_preprocessor(
    train_matrix: WeightForecastModelMatrix,
) -> FittedWeightForecastPreprocessor:
    """Fit imputation and scaling using training features only."""

    _validate_raw_matrix(
        train_matrix,
    )

    if train_matrix.features.shape[0] == 0:
        raise ValueError(
            "Training matrix must contain at least one row.",
        )

    if not np.isfinite(train_matrix.targets).all():
        raise ValueError(
            "Training matrix must contain finite targets.",
        )

    transformer = _build_transformer()
    transformer.fit(
        train_matrix.features,
    )

    return FittedWeightForecastPreprocessor(
        transformer=transformer,
        input_feature_names=WEIGHT_FORECAST_FEATURE_NAMES,
        output_feature_names=(PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES),
    )


def transform_weight_forecast_matrix(
    matrix: WeightForecastModelMatrix,
    *,
    preprocessor: FittedWeightForecastPreprocessor,
) -> WeightForecastModelMatrix:
    """Transform one matrix with an already fitted preprocessor."""

    _validate_raw_matrix(
        matrix,
    )
    _validate_preprocessor(
        preprocessor,
    )

    if matrix.feature_names != preprocessor.input_feature_names:
        raise ValueError(
            "Matrix and preprocessor schemas are inconsistent.",
        )

    if matrix.features.shape[0] == 0:
        transformed_features = np.empty(
            (
                0,
                len(preprocessor.output_feature_names),
            ),
            dtype=np.float64,
        )
    else:
        transformed_features = np.asarray(
            preprocessor.transformer.transform(
                matrix.features,
            ),
            dtype=np.float64,
        ).copy()

    if transformed_features.shape != (
        matrix.features.shape[0],
        len(preprocessor.output_feature_names),
    ):
        raise RuntimeError(
            "Preprocessor produced an unexpected matrix shape.",
        )

    if not np.isfinite(transformed_features).all():
        raise RuntimeError(
            "Preprocessor produced non-finite feature values.",
        )

    transformed_targets = matrix.targets.copy()

    transformed_features.setflags(
        write=False,
    )
    transformed_targets.setflags(
        write=False,
    )

    return WeightForecastModelMatrix(
        feature_names=preprocessor.output_feature_names,
        features=transformed_features,
        targets=transformed_targets,
        samples=matrix.samples,
    )


def preprocess_weight_forecast_split(
    split: WeightForecastTemporalSplit,
) -> PreprocessedWeightForecastSplit:
    """Fit on train and transform all temporal partitions."""

    if not isinstance(
        split,
        WeightForecastTemporalSplit,
    ):
        raise TypeError(
            "split must be a WeightForecastTemporalSplit.",
        )

    preprocessor = fit_weight_forecast_preprocessor(
        split.train,
    )

    return PreprocessedWeightForecastSplit(
        validation_start_date=split.validation_start_date,
        test_start_date=split.test_start_date,
        preprocessor=preprocessor,
        train=transform_weight_forecast_matrix(
            split.train,
            preprocessor=preprocessor,
        ),
        validation=transform_weight_forecast_matrix(
            split.validation,
            preprocessor=preprocessor,
        ),
        test=transform_weight_forecast_matrix(
            split.test,
            preprocessor=preprocessor,
        ),
        purged_samples=split.purged_samples,
    )
