"""Select the final weight-forecast model by validation quality."""

from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from math import isfinite

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from weight_dynamics.modeling.baseline import (
    WeightForecastBaselineResult,
)
from weight_dynamics.modeling.evaluation import (
    WeightForecastModelEvaluation,
    WeightForecastRegressionMetrics,
)
from weight_dynamics.modeling.preprocessing import (
    FittedWeightForecastPreprocessor,
)
from weight_dynamics.modeling.random_forest import (
    WeightForecastRandomForestResult,
)


class WeightForecastModelKind(StrEnum):
    """Supported final forecasting model kinds."""

    DUMMY = "dummy"
    RIDGE = "ridge"
    RANDOM_FOREST = "random_forest"


@dataclass(frozen=True, slots=True)
class WeightForecastCandidateComparison:
    """Validation-only comparison entry for one model kind."""

    model_kind: WeightForecastModelKind
    validation_metrics: WeightForecastRegressionMetrics


@dataclass(frozen=True, slots=True, eq=False)
class WeightForecastModelSelectionResult:
    """Final model selected without using test quality."""

    validation_start_date: date
    test_start_date: date
    preprocessor: FittedWeightForecastPreprocessor
    selected_model_kind: WeightForecastModelKind
    candidates: tuple[WeightForecastCandidateComparison, ...]
    selected_model: DummyRegressor | Ridge | RandomForestRegressor
    selected_evaluation: WeightForecastModelEvaluation
    validation_mae_improvement_over_dummy_kg: float
    baseline_result: WeightForecastBaselineResult
    random_forest_result: WeightForecastRandomForestResult


def _validate_metrics(
    metrics: WeightForecastRegressionMetrics,
    *,
    metric_name: str,
) -> None:
    """Validate one immutable metric collection."""

    if not isinstance(
        metrics,
        WeightForecastRegressionMetrics,
    ):
        raise TypeError(
            f"{metric_name} must be WeightForecastRegressionMetrics.",
        )

    if type(metrics.sample_count) is not int or metrics.sample_count < 1:
        raise ValueError(
            f"{metric_name} sample_count must be a positive integer.",
        )

    for field_name, value in (
        (
            "mean_absolute_error_kg",
            metrics.mean_absolute_error_kg,
        ),
        (
            "root_mean_squared_error_kg",
            metrics.root_mean_squared_error_kg,
        ),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"{metric_name} {field_name} must be numeric.",
            )

        if not isfinite(float(value)) or value < 0:
            raise ValueError(
                f"{metric_name} {field_name} must be finite and non-negative.",
            )

    if metrics.r2_score is not None:
        if isinstance(metrics.r2_score, bool) or not isinstance(
            metrics.r2_score,
            (int, float),
        ):
            raise TypeError(
                f"{metric_name} r2_score must be numeric or None.",
            )

        if not isfinite(float(metrics.r2_score)):
            raise ValueError(
                f"{metric_name} r2_score must be finite.",
            )


def _validate_evaluation(
    evaluation: WeightForecastModelEvaluation,
    *,
    evaluation_name: str,
) -> None:
    """Validate metrics and predictions for one model."""

    if not isinstance(
        evaluation,
        WeightForecastModelEvaluation,
    ):
        raise TypeError(
            f"{evaluation_name} must be a WeightForecastModelEvaluation.",
        )

    partitions = (
        (
            "train",
            evaluation.train_metrics,
            evaluation.train_predictions,
        ),
        (
            "validation",
            evaluation.validation_metrics,
            evaluation.validation_predictions,
        ),
        (
            "test",
            evaluation.test_metrics,
            evaluation.test_predictions,
        ),
    )

    for partition_name, metrics, predictions in partitions:
        full_name = f"{evaluation_name} {partition_name}"
        _validate_metrics(
            metrics,
            metric_name=full_name,
        )

        if not isinstance(predictions, np.ndarray):
            raise TypeError(
                f"{full_name} predictions must be a NumPy array.",
            )

        if predictions.ndim != 1:
            raise ValueError(
                f"{full_name} predictions must be one-dimensional.",
            )

        if predictions.dtype != np.dtype(np.float64):
            raise TypeError(
                f"{full_name} predictions must use float64.",
            )

        if predictions.shape[0] != metrics.sample_count:
            raise ValueError(
                f"{full_name} prediction and metric counts must match.",
            )

        if not np.isfinite(predictions).all():
            raise ValueError(
                f"{full_name} predictions must be finite.",
            )


def _validate_results(
    baseline_result: WeightForecastBaselineResult,
    random_forest_result: WeightForecastRandomForestResult,
) -> None:
    """Validate that both results describe the same split."""

    if not isinstance(
        baseline_result,
        WeightForecastBaselineResult,
    ):
        raise TypeError(
            "baseline_result must be a WeightForecastBaselineResult.",
        )

    if not isinstance(
        random_forest_result,
        WeightForecastRandomForestResult,
    ):
        raise TypeError(
            "random_forest_result must be a WeightForecastRandomForestResult.",
        )

    if type(baseline_result.validation_start_date) is not date:
        raise TypeError(
            "validation_start_date must be a date.",
        )

    if type(baseline_result.test_start_date) is not date:
        raise TypeError(
            "test_start_date must be a date.",
        )

    if baseline_result.validation_start_date >= baseline_result.test_start_date:
        raise ValueError(
            "validation_start_date must precede test_start_date.",
        )

    if (
        baseline_result.validation_start_date != random_forest_result.validation_start_date
        or baseline_result.test_start_date != random_forest_result.test_start_date
    ):
        raise ValueError(
            "Model results must use identical temporal boundaries.",
        )

    if baseline_result.preprocessor is not random_forest_result.preprocessor:
        raise ValueError(
            "Model results must use the same fitted preprocessor.",
        )

    _validate_evaluation(
        baseline_result.dummy_evaluation,
        evaluation_name="dummy evaluation",
    )
    _validate_evaluation(
        baseline_result.ridge_evaluation,
        evaluation_name="ridge evaluation",
    )
    _validate_evaluation(
        random_forest_result.evaluation,
        evaluation_name="random forest evaluation",
    )

    expected_counts = (
        (baseline_result.dummy_evaluation.train_metrics.sample_count),
        (baseline_result.dummy_evaluation.validation_metrics.sample_count),
        (baseline_result.dummy_evaluation.test_metrics.sample_count),
    )

    for evaluation in (
        baseline_result.ridge_evaluation,
        random_forest_result.evaluation,
    ):
        actual_counts = (
            evaluation.train_metrics.sample_count,
            evaluation.validation_metrics.sample_count,
            evaluation.test_metrics.sample_count,
        )

        if actual_counts != expected_counts:
            raise ValueError(
                "Model evaluations must use identical sample counts.",
            )


def select_weight_forecast_model(
    baseline_result: WeightForecastBaselineResult,
    random_forest_result: WeightForecastRandomForestResult,
) -> WeightForecastModelSelectionResult:
    """Select the safest model using validation MAE only."""

    _validate_results(
        baseline_result,
        random_forest_result,
    )

    candidates = (
        WeightForecastCandidateComparison(
            model_kind=WeightForecastModelKind.DUMMY,
            validation_metrics=(baseline_result.dummy_evaluation.validation_metrics),
        ),
        WeightForecastCandidateComparison(
            model_kind=WeightForecastModelKind.RIDGE,
            validation_metrics=(baseline_result.ridge_evaluation.validation_metrics),
        ),
        WeightForecastCandidateComparison(
            model_kind=(WeightForecastModelKind.RANDOM_FOREST),
            validation_metrics=(random_forest_result.evaluation.validation_metrics),
        ),
    )

    selected_index = min(
        range(len(candidates)),
        key=lambda index: (
            candidates[index].validation_metrics.mean_absolute_error_kg,
            index,
        ),
    )
    selected_candidate = candidates[selected_index]

    if selected_candidate.model_kind is WeightForecastModelKind.DUMMY:
        selected_model = baseline_result.dummy_model
        selected_evaluation = baseline_result.dummy_evaluation
    elif selected_candidate.model_kind is WeightForecastModelKind.RIDGE:
        selected_model = baseline_result.ridge_model
        selected_evaluation = baseline_result.ridge_evaluation
    else:
        selected_model = random_forest_result.model
        selected_evaluation = random_forest_result.evaluation

    dummy_validation_mae = (
        baseline_result.dummy_evaluation.validation_metrics.mean_absolute_error_kg
    )
    selected_validation_mae = selected_candidate.validation_metrics.mean_absolute_error_kg

    return WeightForecastModelSelectionResult(
        validation_start_date=(baseline_result.validation_start_date),
        test_start_date=baseline_result.test_start_date,
        preprocessor=baseline_result.preprocessor,
        selected_model_kind=(selected_candidate.model_kind),
        candidates=candidates,
        selected_model=selected_model,
        selected_evaluation=selected_evaluation,
        validation_mae_improvement_over_dummy_kg=(dummy_validation_mae - selected_validation_mae),
        baseline_result=baseline_result,
        random_forest_result=random_forest_result,
    )
