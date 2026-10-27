"""Inference with a validated fitted weight-forecast artifact."""

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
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
from weight_dynamics.modeling.preprocessing import transform_weight_forecast_matrix
from weight_dynamics.modeling.training_contract import validate_weight_forecast_horizon


@dataclass(frozen=True, slots=True)
class WeightForecastPrediction:
    """One predicted target weight with its forecast metadata."""

    user_id: UUID
    feature_date: date
    target_date: date
    horizon_days: int
    predicted_weight_kg: float


@dataclass(frozen=True, slots=True)
class WeightForecastInferenceResult:
    """Validated ordered predictions produced by one fitted artifact."""

    artifact_format_version: int
    model_kind: WeightForecastModelKind
    predictions: tuple[WeightForecastPrediction, ...]


def predict_weight_forecast(
    matrix: WeightForecastModelMatrix,
    *,
    artifact: WeightForecastModelArtifact,
) -> WeightForecastInferenceResult:
    """Transform a raw model matrix and predict weights in its sample order."""

    if not isinstance(matrix, WeightForecastModelMatrix):
        raise TypeError("matrix must be a WeightForecastModelMatrix")

    validate_weight_forecast_model_artifact(artifact)
    contract = getattr(artifact, "training_contract", None)
    if contract is not None:
        for sample in matrix.samples:
            validate_weight_forecast_horizon(contract, sample.horizon_days)

    if matrix.feature_names != artifact.input_feature_names:
        raise ValueError("matrix feature_names must match the artifact input feature schema")

    transformed_matrix = transform_weight_forecast_matrix(
        matrix,
        preprocessor=artifact.preprocessor,
    )

    if transformed_matrix.feature_names != artifact.output_feature_names:
        raise ValueError("transformed feature_names must match the artifact output feature schema")

    row_count = transformed_matrix.features.shape[0]

    if len(transformed_matrix.samples) != row_count:
        raise ValueError("transformed sample count must match the feature row count")

    if row_count == 0:
        prediction_values = np.empty(
            shape=(0,),
            dtype=np.float64,
        )
    else:
        prediction_values = np.asarray(
            artifact.model.predict(transformed_matrix.features),
            dtype=np.float64,
        )

    _validate_prediction_values(
        prediction_values,
        expected_count=row_count,
    )

    predictions = tuple(
        WeightForecastPrediction(
            user_id=sample.user_id,
            feature_date=sample.feature_date,
            target_date=sample.target_date,
            horizon_days=sample.horizon_days,
            predicted_weight_kg=float(predicted_weight_kg),
        )
        for sample, predicted_weight_kg in zip(
            transformed_matrix.samples,
            prediction_values,
            strict=True,
        )
    )

    result = WeightForecastInferenceResult(
        artifact_format_version=artifact.format_version,
        model_kind=artifact.model_kind,
        predictions=predictions,
    )
    validate_weight_forecast_inference_result(result)

    return result


def validate_weight_forecast_inference_result(
    result: WeightForecastInferenceResult,
) -> None:
    """Validate inference metadata and every predicted weight."""

    if not isinstance(result, WeightForecastInferenceResult):
        raise TypeError("result must be a WeightForecastInferenceResult")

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

    if not isinstance(result.predictions, tuple):
        raise TypeError("predictions must be a tuple")

    prediction_keys = set()

    for prediction in result.predictions:
        _validate_prediction(prediction)

        prediction_key = (
            prediction.user_id,
            prediction.feature_date,
            prediction.target_date,
            prediction.horizon_days,
        )
        if prediction_key in prediction_keys:
            raise ValueError("predictions must not contain duplicate forecast keys")

        prediction_keys.add(prediction_key)


def _validate_prediction_values(
    values: np.ndarray,
    *,
    expected_count: int,
) -> None:
    if not isinstance(values, np.ndarray):
        raise TypeError("model predictions must be a NumPy array")

    if values.dtype != np.dtype(np.float64):
        raise TypeError("model predictions must have float64 dtype")

    if values.ndim != 1:
        raise ValueError("model predictions must be one-dimensional")

    if values.shape[0] != expected_count:
        raise ValueError("model prediction count must match the feature row count")

    if not np.all(np.isfinite(values)):
        raise ValueError("model predictions must contain only finite values")

    if np.any(values <= 0.0):
        raise ValueError("predicted weights must be greater than zero")


def _validate_prediction(
    prediction: WeightForecastPrediction,
) -> None:
    if not isinstance(prediction, WeightForecastPrediction):
        raise TypeError("predictions must contain WeightForecastPrediction objects")

    if not isinstance(prediction.user_id, UUID):
        raise TypeError("prediction user_id must be a UUID")

    _validate_date(
        "prediction feature_date",
        prediction.feature_date,
    )
    _validate_date(
        "prediction target_date",
        prediction.target_date,
    )

    if isinstance(prediction.horizon_days, bool) or not isinstance(prediction.horizon_days, int):
        raise TypeError("prediction horizon_days must be an integer")

    if prediction.horizon_days <= 0:
        raise ValueError("prediction horizon_days must be positive")

    if prediction.target_date <= prediction.feature_date:
        raise ValueError("prediction target_date must be after feature_date")

    actual_horizon_days = (prediction.target_date - prediction.feature_date).days

    if actual_horizon_days != prediction.horizon_days:
        raise ValueError("prediction dates must match horizon_days")

    predicted_weight_kg = prediction.predicted_weight_kg
    if (
        isinstance(predicted_weight_kg, bool)
        or not isinstance(predicted_weight_kg, Real)
        or not isfinite(float(predicted_weight_kg))
    ):
        raise TypeError("predicted_weight_kg must be a finite real number")

    if float(predicted_weight_kg) <= 0.0:
        raise ValueError("predicted_weight_kg must be greater than zero")


def _validate_date(
    name: str,
    value: date,
) -> None:
    if not isinstance(value, date) or isinstance(value, datetime):
        raise TypeError(f"{name} must be a date")
