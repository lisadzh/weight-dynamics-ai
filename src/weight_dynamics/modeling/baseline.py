"""Train and evaluate deterministic baseline weight-forecast models."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from math import isfinite
from numbers import Real

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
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

DEFAULT_RIDGE_ALPHAS = (
    0.01,
    0.1,
    1.0,
    10.0,
    100.0,
)


@dataclass(frozen=True, slots=True)
class WeightForecastRegressionMetrics:
    """Regression metrics for one chronological dataset partition."""

    sample_count: int
    mean_absolute_error_kg: float
    root_mean_squared_error_kg: float
    r2_score: float | None


@dataclass(frozen=True, slots=True)
class RidgeAlphaEvaluation:
    """Validation result for one Ridge regularization value."""

    alpha: float
    validation_metrics: WeightForecastRegressionMetrics


@dataclass(frozen=True, slots=True, eq=False)
class WeightForecastModelEvaluation:
    """Metrics and predictions for one fitted baseline model."""

    train_metrics: WeightForecastRegressionMetrics
    validation_metrics: WeightForecastRegressionMetrics
    test_metrics: WeightForecastRegressionMetrics
    train_predictions: np.ndarray
    validation_predictions: np.ndarray
    test_predictions: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class WeightForecastBaselineResult:
    """Fitted baselines and their chronological evaluation results."""

    validation_start_date: date
    test_start_date: date
    preprocessor: FittedWeightForecastPreprocessor
    selected_ridge_alpha: float
    ridge_candidates: tuple[RidgeAlphaEvaluation, ...]
    dummy_model: DummyRegressor
    ridge_model: Ridge
    dummy_evaluation: WeightForecastModelEvaluation
    ridge_evaluation: WeightForecastModelEvaluation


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


def _validate_split(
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


def _normalize_ridge_alphas(
    ridge_alphas: Iterable[float],
) -> tuple[float, ...]:
    """Validate Ridge candidates while preserving their input order."""

    if isinstance(ridge_alphas, (str, bytes)):
        raise TypeError(
            "ridge_alphas must be an iterable of real numbers.",
        )

    try:
        candidate_values = tuple(ridge_alphas)
    except TypeError as error:
        raise TypeError(
            "ridge_alphas must be an iterable of real numbers.",
        ) from error

    if not candidate_values:
        raise ValueError(
            "ridge_alphas must contain at least one value.",
        )

    normalized_values: list[float] = []

    for value in candidate_values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(
                "Each Ridge alpha must be a real number.",
            )

        normalized_value = float(value)

        if not isfinite(normalized_value) or normalized_value <= 0:
            raise ValueError(
                "Each Ridge alpha must be finite and greater than zero.",
            )

        normalized_values.append(normalized_value)

    if len(set(normalized_values)) != len(normalized_values):
        raise ValueError(
            "Ridge alpha values must be unique.",
        )

    return tuple(normalized_values)


def _build_predictions(
    model: DummyRegressor | Ridge,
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


def _calculate_metrics(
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


def _evaluate_model(
    model: DummyRegressor | Ridge,
    split: PreprocessedWeightForecastSplit,
) -> WeightForecastModelEvaluation:
    """Evaluate one fitted model without changing the split."""

    train_predictions = _build_predictions(
        model,
        split.train,
    )
    validation_predictions = _build_predictions(
        model,
        split.validation,
    )
    test_predictions = _build_predictions(
        model,
        split.test,
    )

    return WeightForecastModelEvaluation(
        train_metrics=_calculate_metrics(
            split.train.targets,
            train_predictions,
        ),
        validation_metrics=_calculate_metrics(
            split.validation.targets,
            validation_predictions,
        ),
        test_metrics=_calculate_metrics(
            split.test.targets,
            test_predictions,
        ),
        train_predictions=train_predictions,
        validation_predictions=validation_predictions,
        test_predictions=test_predictions,
    )


def train_weight_forecast_baselines(
    split: PreprocessedWeightForecastSplit,
    *,
    ridge_alphas: Iterable[float] = DEFAULT_RIDGE_ALPHAS,
) -> WeightForecastBaselineResult:
    """Train a median baseline and select Ridge by validation MAE."""

    _validate_split(split)
    normalized_alphas = _normalize_ridge_alphas(
        ridge_alphas,
    )

    ridge_candidates: list[RidgeAlphaEvaluation] = []

    for alpha in normalized_alphas:
        candidate_model = Ridge(alpha=alpha)
        candidate_model.fit(
            split.train.features,
            split.train.targets,
        )
        validation_predictions = _build_predictions(
            candidate_model,
            split.validation,
        )
        validation_metrics = _calculate_metrics(
            split.validation.targets,
            validation_predictions,
        )

        ridge_candidates.append(
            RidgeAlphaEvaluation(
                alpha=alpha,
                validation_metrics=validation_metrics,
            )
        )

    selected_candidate = min(
        ridge_candidates,
        key=lambda candidate: (
            candidate.validation_metrics.mean_absolute_error_kg,
            candidate.alpha,
        ),
    )

    dummy_model = DummyRegressor(
        strategy="median",
    )
    dummy_model.fit(
        split.train.features,
        split.train.targets,
    )

    ridge_model = Ridge(
        alpha=selected_candidate.alpha,
    )
    ridge_model.fit(
        split.train.features,
        split.train.targets,
    )

    return WeightForecastBaselineResult(
        validation_start_date=split.validation_start_date,
        test_start_date=split.test_start_date,
        preprocessor=split.preprocessor,
        selected_ridge_alpha=selected_candidate.alpha,
        ridge_candidates=tuple(ridge_candidates),
        dummy_model=dummy_model,
        ridge_model=ridge_model,
        dummy_evaluation=_evaluate_model(
            dummy_model,
            split,
        ),
        ridge_evaluation=_evaluate_model(
            ridge_model,
            split,
        ),
    )
