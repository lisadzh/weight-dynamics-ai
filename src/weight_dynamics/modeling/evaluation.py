"""Validate and evaluate fitted weight-forecast regressors."""

from dataclasses import dataclass
from datetime import date

import numpy as np
from sklearn.base import RegressorMixin
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)

from weight_dynamics.modeling.model_matrix import (
    WeightForecastModelMatrix,
)
from weight_dynamics.modeling.preprocessing import (
    PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES,
    FittedWeightForecastPreprocessor,
    PreprocessedWeightForecastSplit,
)


@dataclass(frozen=True, slots=True)
class WeightForecastRegressionMetrics:
    """Regression metrics for one chronological dataset partition."""

    sample_count: int
    mean_absolute_error_kg: float
    root_mean_squared_error_kg: float
    r2_score: float | None


@dataclass(frozen=True, slots=True, eq=False)
class WeightForecastModelEvaluation:
    """Metrics and predictions for one fitted forecasting model."""

    train_metrics: WeightForecastRegressionMetrics
    validation_metrics: WeightForecastRegressionMetrics
    test_metrics: WeightForecastRegressionMetrics
    train_predictions: np.ndarray
    validation_predictions: np.ndarray
    test_predictions: np.ndarray


def _validate_matrix(
    matrix: WeightForecastModelMatrix,
    *,
    partition_name: str,
) -> None:
    """Validate one preprocessed chronological matrix partition."""

    if not isinstance(matrix, WeightForecastModelMatrix):
        raise TypeError(
            f"{partition_name} must be a WeightForecastModelMatrix.",
        )

    if matrix.feature_names != PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES:
        raise ValueError(
            f"{partition_name} must use the preprocessed feature schema.",
        )

    if not isinstance(matrix.features, np.ndarray):
        raise TypeError(
            f"{partition_name} features must be a NumPy array.",
        )

    if matrix.features.ndim != 2:
        raise ValueError(
            f"{partition_name} features must be two-dimensional.",
        )

    if matrix.features.dtype != np.dtype(np.float64):
        raise TypeError(
            f"{partition_name} features must use float64.",
        )

    if matrix.features.shape[1] != len(PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES):
        raise ValueError(
            f"{partition_name} has an invalid feature count.",
        )

    if not isinstance(matrix.targets, np.ndarray):
        raise TypeError(
            f"{partition_name} targets must be a NumPy array.",
        )

    if matrix.targets.ndim != 1:
        raise ValueError(
            f"{partition_name} targets must be one-dimensional.",
        )

    if matrix.targets.dtype != np.dtype(np.float64):
        raise TypeError(
            f"{partition_name} targets must use float64.",
        )

    row_count = matrix.features.shape[0]

    if row_count == 0:
        raise ValueError(
            f"{partition_name} must contain at least one sample.",
        )

    if matrix.targets.shape[0] != row_count:
        raise ValueError(
            f"{partition_name} features and targets must have equal lengths.",
        )

    if len(matrix.samples) != row_count:
        raise ValueError(
            f"{partition_name} features and samples must have equal lengths.",
        )

    if not np.isfinite(matrix.features).all():
        raise ValueError(
            f"{partition_name} features must be finite.",
        )

    if not np.isfinite(matrix.targets).all():
        raise ValueError(
            f"{partition_name} targets must be finite.",
        )


def validate_preprocessed_weight_forecast_split(
    split: PreprocessedWeightForecastSplit,
) -> None:
    """Validate a complete preprocessed chronological split."""

    if not isinstance(split, PreprocessedWeightForecastSplit):
        raise TypeError(
            "split must be a PreprocessedWeightForecastSplit.",
        )

    if type(split.validation_start_date) is not date:
        raise TypeError(
            "validation_start_date must be a date.",
        )

    if type(split.test_start_date) is not date:
        raise TypeError(
            "test_start_date must be a date.",
        )

    if split.validation_start_date >= split.test_start_date:
        raise ValueError(
            "validation_start_date must precede test_start_date.",
        )

    if not isinstance(
        split.preprocessor,
        FittedWeightForecastPreprocessor,
    ):
        raise TypeError(
            "split preprocessor must be fitted.",
        )

    if split.preprocessor.output_feature_names != PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES:
        raise ValueError(
            "split preprocessor has an invalid output schema.",
        )

    _validate_matrix(
        split.train,
        partition_name="train",
    )
    _validate_matrix(
        split.validation,
        partition_name="validation",
    )
    _validate_matrix(
        split.test,
        partition_name="test",
    )


def build_weight_forecast_predictions(
    model: RegressorMixin,
    matrix: WeightForecastModelMatrix,
) -> np.ndarray:
    """Create a finite immutable prediction vector."""

    predictions = np.asarray(
        model.predict(matrix.features),
        dtype=np.float64,
    )

    if predictions.ndim != 1:
        raise ValueError(
            "Model predictions must be one-dimensional.",
        )

    if predictions.shape[0] != matrix.targets.shape[0]:
        raise ValueError(
            "Prediction and target counts must match.",
        )

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Model predictions must be finite.",
        )

    immutable_predictions = predictions.copy()
    immutable_predictions.setflags(write=False)

    return immutable_predictions


def calculate_weight_forecast_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
) -> WeightForecastRegressionMetrics:
    """Calculate interpretable weight-regression metrics."""

    sample_count = targets.shape[0]

    coefficient_of_determination = (
        float(r2_score(targets, predictions)) if sample_count >= 2 else None
    )

    return WeightForecastRegressionMetrics(
        sample_count=sample_count,
        mean_absolute_error_kg=float(
            mean_absolute_error(
                targets,
                predictions,
            )
        ),
        root_mean_squared_error_kg=float(
            root_mean_squared_error(
                targets,
                predictions,
            )
        ),
        r2_score=coefficient_of_determination,
    )


def evaluate_weight_forecast_regressor(
    model: RegressorMixin,
    split: PreprocessedWeightForecastSplit,
) -> WeightForecastModelEvaluation:
    """Evaluate one fitted regressor without changing the split."""

    train_predictions = build_weight_forecast_predictions(
        model,
        split.train,
    )
    validation_predictions = build_weight_forecast_predictions(
        model,
        split.validation,
    )
    test_predictions = build_weight_forecast_predictions(
        model,
        split.test,
    )

    return WeightForecastModelEvaluation(
        train_metrics=calculate_weight_forecast_metrics(
            split.train.targets,
            train_predictions,
        ),
        validation_metrics=calculate_weight_forecast_metrics(
            split.validation.targets,
            validation_predictions,
        ),
        test_metrics=calculate_weight_forecast_metrics(
            split.test.targets,
            test_predictions,
        ),
        train_predictions=train_predictions,
        validation_predictions=validation_predictions,
        test_predictions=test_predictions,
    )
