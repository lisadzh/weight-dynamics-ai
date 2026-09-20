"""Train and evaluate deterministic baseline weight-forecast models."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from math import isfinite
from numbers import Real

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

from weight_dynamics.modeling.evaluation import (
    WeightForecastModelEvaluation,
    WeightForecastRegressionMetrics,
    build_weight_forecast_predictions,
    calculate_weight_forecast_metrics,
    evaluate_weight_forecast_regressor,
    validate_preprocessed_weight_forecast_split,
)
from weight_dynamics.modeling.preprocessing import (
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
class RidgeAlphaEvaluation:
    """Validation result for one Ridge regularization value."""

    alpha: float
    validation_metrics: WeightForecastRegressionMetrics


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


def train_weight_forecast_baselines(
    split: PreprocessedWeightForecastSplit,
    *,
    ridge_alphas: Iterable[float] = DEFAULT_RIDGE_ALPHAS,
) -> WeightForecastBaselineResult:
    """Train a median baseline and select Ridge by validation MAE."""

    validate_preprocessed_weight_forecast_split(split)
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
        validation_predictions = build_weight_forecast_predictions(
            candidate_model,
            split.validation,
        )
        validation_metrics = calculate_weight_forecast_metrics(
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
        dummy_evaluation=evaluate_weight_forecast_regressor(
            dummy_model,
            split,
        ),
        ridge_evaluation=evaluate_weight_forecast_regressor(
            ridge_model,
            split,
        ),
    )
