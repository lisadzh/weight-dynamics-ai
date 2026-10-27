"""Local feature-ablation explanations for weight forecasts."""

from dataclasses import dataclass
from datetime import date, datetime
from math import fsum, isclose, isfinite
from numbers import Real
from uuid import UUID

import numpy as np

from weight_dynamics.modeling.artifact import (
    WEIGHT_FORECAST_ARTIFACT_FORMAT_VERSION,
    WeightForecastModelArtifact,
    validate_weight_forecast_model_artifact,
)
from weight_dynamics.modeling.model_matrix import WeightForecastModelMatrix
from weight_dynamics.modeling.model_selection import WeightForecastModelKind
from weight_dynamics.modeling.preprocessing import (
    PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES,
    transform_weight_forecast_matrix,
)
from weight_dynamics.modeling.training_contract import validate_weight_forecast_horizon

DEFAULT_WEIGHT_FORECAST_EXPLANATION_TOP_N = 10


@dataclass(frozen=True, slots=True)
class WeightForecastFeatureImpact:
    """A local prediction change caused by one preprocessed feature."""

    feature_name: str
    feature_value: float
    impact_kg: float
    absolute_impact_kg: float


@dataclass(frozen=True, slots=True)
class WeightForecastPredictionExplanation:
    """Local explanation for one predicted target weight."""

    user_id: UUID
    feature_date: date
    target_date: date
    horizon_days: int
    predicted_weight_kg: float
    reference_weight_kg: float
    prediction_change_from_reference_kg: float
    total_feature_impact_kg: float
    interaction_residual_kg: float
    feature_impacts: tuple[WeightForecastFeatureImpact, ...]


@dataclass(frozen=True, slots=True)
class WeightForecastExplanationResult:
    """Ordered local explanations produced by one fitted artifact."""

    artifact_format_version: int
    model_kind: WeightForecastModelKind
    top_n: int
    explanations: tuple[WeightForecastPredictionExplanation, ...]


def explain_weight_forecast(
    matrix: WeightForecastModelMatrix,
    *,
    artifact: WeightForecastModelArtifact,
    top_n: int = DEFAULT_WEIGHT_FORECAST_EXPLANATION_TOP_N,
) -> WeightForecastExplanationResult:
    """Explain predictions by replacing each preprocessed feature with zero."""

    if not isinstance(matrix, WeightForecastModelMatrix):
        raise TypeError("matrix must be a WeightForecastModelMatrix")

    validate_weight_forecast_model_artifact(artifact)
    contract = getattr(artifact, "training_contract", None)
    if contract is not None:
        for sample in matrix.samples:
            validate_weight_forecast_horizon(contract, sample.horizon_days)
    _validate_top_n(top_n)

    if matrix.feature_names != artifact.input_feature_names:
        raise ValueError("matrix feature_names must match the artifact input feature schema")

    transformed_matrix = transform_weight_forecast_matrix(
        matrix,
        preprocessor=artifact.preprocessor,
    )

    if transformed_matrix.feature_names != artifact.output_feature_names:
        raise ValueError("transformed feature_names must match the artifact output feature schema")

    row_count, feature_count = transformed_matrix.features.shape

    if feature_count != len(artifact.output_feature_names):
        raise ValueError("transformed feature count must match the artifact output feature schema")

    if len(transformed_matrix.samples) != row_count:
        raise ValueError("transformed sample count must match the feature row count")

    if not np.all(np.isfinite(transformed_matrix.features)):
        raise ValueError("transformed features must contain only finite values")

    if row_count == 0:
        result = WeightForecastExplanationResult(
            artifact_format_version=artifact.format_version,
            model_kind=artifact.model_kind,
            top_n=top_n,
            explanations=(),
        )
        validate_weight_forecast_explanation_result(result)

        return result

    prediction_values = _predict_values(
        artifact.model,
        transformed_matrix.features,
        expected_count=row_count,
        context="model predictions",
    )
    reference_values = _predict_values(
        artifact.model,
        np.zeros(
            shape=(1, feature_count),
            dtype=np.float64,
        ),
        expected_count=1,
        context="reference prediction",
    )
    reference_weight_kg = float(reference_values[0])

    explanations = tuple(
        _explain_row(
            feature_values=transformed_matrix.features[row_index],
            feature_names=artifact.output_feature_names,
            sample=transformed_matrix.samples[row_index],
            predicted_weight_kg=float(prediction_values[row_index]),
            reference_weight_kg=reference_weight_kg,
            artifact=artifact,
            top_n=top_n,
        )
        for row_index in range(row_count)
    )

    result = WeightForecastExplanationResult(
        artifact_format_version=artifact.format_version,
        model_kind=artifact.model_kind,
        top_n=top_n,
        explanations=explanations,
    )
    validate_weight_forecast_explanation_result(result)

    return result


def validate_weight_forecast_explanation_result(
    result: WeightForecastExplanationResult,
) -> None:
    """Validate explanation metadata, equations, ordering, and feature impacts."""

    if not isinstance(result, WeightForecastExplanationResult):
        raise TypeError("result must be a WeightForecastExplanationResult")

    if isinstance(result.artifact_format_version, bool) or not isinstance(
        result.artifact_format_version, int
    ):
        raise TypeError("artifact_format_version must be an integer")

    if result.artifact_format_version != WEIGHT_FORECAST_ARTIFACT_FORMAT_VERSION:
        raise ValueError(
            f"unsupported weight-forecast artifact format version: {result.artifact_format_version}"
        )

    if not isinstance(result.model_kind, WeightForecastModelKind):
        raise TypeError("model_kind must be a WeightForecastModelKind")

    _validate_top_n(result.top_n)

    if not isinstance(result.explanations, tuple):
        raise TypeError("explanations must be a tuple")

    explanation_keys = set()

    for explanation in result.explanations:
        _validate_explanation(
            explanation,
            top_n=result.top_n,
        )

        explanation_key = (
            explanation.user_id,
            explanation.feature_date,
            explanation.target_date,
            explanation.horizon_days,
        )
        if explanation_key in explanation_keys:
            raise ValueError("explanations must not contain duplicate forecast keys")

        explanation_keys.add(explanation_key)


def _explain_row(
    *,
    feature_values: np.ndarray,
    feature_names: tuple[str, ...],
    sample,
    predicted_weight_kg: float,
    reference_weight_kg: float,
    artifact: WeightForecastModelArtifact,
    top_n: int,
) -> WeightForecastPredictionExplanation:
    feature_count = len(feature_names)
    ablated_features = np.repeat(
        feature_values[np.newaxis, :],
        repeats=feature_count,
        axis=0,
    )
    feature_indexes = np.arange(feature_count)
    ablated_features[
        feature_indexes,
        feature_indexes,
    ] = 0.0

    ablated_predictions = _predict_values(
        artifact.model,
        ablated_features,
        expected_count=feature_count,
        context="ablated predictions",
    )
    impact_values = predicted_weight_kg - ablated_predictions

    if not np.all(np.isfinite(impact_values)):
        raise ValueError("feature impacts must contain only finite values")

    sorted_indexes = sorted(
        range(feature_count),
        key=lambda index: (
            -abs(float(impact_values[index])),
            index,
        ),
    )
    selected_indexes = sorted_indexes[:top_n]

    feature_impacts = tuple(
        WeightForecastFeatureImpact(
            feature_name=feature_names[index],
            feature_value=float(feature_values[index]),
            impact_kg=float(impact_values[index]),
            absolute_impact_kg=abs(float(impact_values[index])),
        )
        for index in selected_indexes
    )

    total_feature_impact_kg = float(fsum(float(impact_value) for impact_value in impact_values))
    prediction_change_from_reference_kg = float(predicted_weight_kg - reference_weight_kg)
    interaction_residual_kg = float(prediction_change_from_reference_kg - total_feature_impact_kg)

    return WeightForecastPredictionExplanation(
        user_id=sample.user_id,
        feature_date=sample.feature_date,
        target_date=sample.target_date,
        horizon_days=sample.horizon_days,
        predicted_weight_kg=predicted_weight_kg,
        reference_weight_kg=reference_weight_kg,
        prediction_change_from_reference_kg=(prediction_change_from_reference_kg),
        total_feature_impact_kg=total_feature_impact_kg,
        interaction_residual_kg=interaction_residual_kg,
        feature_impacts=feature_impacts,
    )


def _predict_values(
    model,
    features: np.ndarray,
    *,
    expected_count: int,
    context: str,
) -> np.ndarray:
    values = np.asarray(
        model.predict(features),
        dtype=np.float64,
    )

    if values.ndim != 1:
        raise ValueError(f"{context} must be one-dimensional")

    if values.shape[0] != expected_count:
        raise ValueError(f"{context} count must match the expected row count")

    if not np.all(np.isfinite(values)):
        raise ValueError(f"{context} must contain only finite values")

    if np.any(values <= 0.0):
        raise ValueError(f"{context} must contain only values greater than zero")

    return values


def _validate_top_n(top_n: int) -> None:
    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise TypeError("top_n must be an integer")

    if top_n <= 0:
        raise ValueError("top_n must be positive")

    if top_n > len(PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES):
        raise ValueError("top_n must not exceed the preprocessed feature count")


def _validate_explanation(
    explanation: WeightForecastPredictionExplanation,
    *,
    top_n: int,
) -> None:
    if not isinstance(
        explanation,
        WeightForecastPredictionExplanation,
    ):
        raise TypeError("explanations must contain WeightForecastPredictionExplanation objects")

    if not isinstance(explanation.user_id, UUID):
        raise TypeError("explanation user_id must be a UUID")

    _validate_date(
        "explanation feature_date",
        explanation.feature_date,
    )
    _validate_date(
        "explanation target_date",
        explanation.target_date,
    )

    if isinstance(explanation.horizon_days, bool) or not isinstance(explanation.horizon_days, int):
        raise TypeError("explanation horizon_days must be an integer")

    if explanation.horizon_days <= 0:
        raise ValueError("explanation horizon_days must be positive")

    if explanation.target_date <= explanation.feature_date:
        raise ValueError("explanation target_date must be after feature_date")

    actual_horizon_days = (explanation.target_date - explanation.feature_date).days
    if actual_horizon_days != explanation.horizon_days:
        raise ValueError("explanation dates must match horizon_days")

    _validate_positive_real(
        "predicted_weight_kg",
        explanation.predicted_weight_kg,
    )
    _validate_positive_real(
        "reference_weight_kg",
        explanation.reference_weight_kg,
    )
    _validate_finite_real(
        "prediction_change_from_reference_kg",
        explanation.prediction_change_from_reference_kg,
    )
    _validate_finite_real(
        "total_feature_impact_kg",
        explanation.total_feature_impact_kg,
    )
    _validate_finite_real(
        "interaction_residual_kg",
        explanation.interaction_residual_kg,
    )

    expected_change = float(explanation.predicted_weight_kg) - float(
        explanation.reference_weight_kg
    )
    if not isclose(
        float(explanation.prediction_change_from_reference_kg),
        expected_change,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise ValueError(
            "prediction_change_from_reference_kg must match predicted minus reference weight"
        )

    reconstructed_change = float(explanation.total_feature_impact_kg) + float(
        explanation.interaction_residual_kg
    )
    if not isclose(
        reconstructed_change,
        expected_change,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise ValueError(
            "feature impacts and interaction residual must reconstruct the prediction change"
        )

    if not isinstance(explanation.feature_impacts, tuple):
        raise TypeError("feature_impacts must be a tuple")

    if len(explanation.feature_impacts) != top_n:
        raise ValueError("feature_impacts count must match top_n")

    seen_feature_names = set()
    previous_absolute_impact = float("inf")

    for impact in explanation.feature_impacts:
        _validate_feature_impact(impact)

        if impact.feature_name in seen_feature_names:
            raise ValueError("feature_impacts must not contain duplicate feature names")

        if float(impact.absolute_impact_kg) > previous_absolute_impact + 1e-12:
            raise ValueError("feature_impacts must be sorted by absolute impact")

        seen_feature_names.add(impact.feature_name)
        previous_absolute_impact = float(impact.absolute_impact_kg)


def _validate_feature_impact(
    impact: WeightForecastFeatureImpact,
) -> None:
    if not isinstance(
        impact,
        WeightForecastFeatureImpact,
    ):
        raise TypeError("feature_impacts must contain WeightForecastFeatureImpact objects")

    if not isinstance(impact.feature_name, str) or not impact.feature_name:
        raise ValueError("feature impact name must be a non-empty string")

    if impact.feature_name not in PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES:
        raise ValueError("feature impact name must belong to the preprocessed feature schema")

    _validate_finite_real(
        "feature_value",
        impact.feature_value,
    )
    _validate_finite_real(
        "impact_kg",
        impact.impact_kg,
    )
    _validate_finite_real(
        "absolute_impact_kg",
        impact.absolute_impact_kg,
    )

    if float(impact.absolute_impact_kg) < 0.0:
        raise ValueError("absolute_impact_kg must not be negative")

    if not isclose(
        float(impact.absolute_impact_kg),
        abs(float(impact.impact_kg)),
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise ValueError("absolute_impact_kg must equal abs(impact_kg)")


def _validate_positive_real(
    name: str,
    value: float,
) -> None:
    _validate_finite_real(name, value)

    if float(value) <= 0.0:
        raise ValueError(f"{name} must be greater than zero")


def _validate_finite_real(
    name: str,
    value: float,
) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(float(value)):
        raise TypeError(f"{name} must be a finite real number")


def _validate_date(
    name: str,
    value: date,
) -> None:
    if not isinstance(value, date) or isinstance(value, datetime):
        raise TypeError(f"{name} must be a date")
