"""Persistence for fitted weight-forecast model artifacts."""

from dataclasses import dataclass
from datetime import UTC, date, datetime
from math import isfinite
from numbers import Real
from os import PathLike, close, replace
from pathlib import Path
from tempfile import mkstemp

import joblib
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from sklearn.utils.validation import check_is_fitted

from weight_dynamics.modeling.evaluation import WeightForecastRegressionMetrics
from weight_dynamics.modeling.model_matrix import WEIGHT_FORECAST_FEATURE_NAMES
from weight_dynamics.modeling.model_selection import (
    WeightForecastModelKind,
    WeightForecastModelSelectionResult,
)
from weight_dynamics.modeling.preprocessing import (
    PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES,
    FittedWeightForecastPreprocessor,
)
from weight_dynamics.modeling.training_contract import (
    WeightForecastTrainingContract,
    validate_weight_forecast_training_contract,
)

WEIGHT_FORECAST_ARTIFACT_FORMAT_VERSION = 1

_EXPECTED_MODEL_TYPES = {
    WeightForecastModelKind.DUMMY: DummyRegressor,
    WeightForecastModelKind.RIDGE: Ridge,
    WeightForecastModelKind.RANDOM_FOREST: RandomForestRegressor,
}


@dataclass(frozen=True, slots=True)
class WeightForecastModelArtifact:
    """Serializable fitted model, preprocessing state, and training metadata."""

    format_version: int
    created_at: datetime
    model_kind: WeightForecastModelKind
    model: DummyRegressor | Ridge | RandomForestRegressor
    preprocessor: FittedWeightForecastPreprocessor
    input_feature_names: tuple[str, ...]
    output_feature_names: tuple[str, ...]
    validation_start_date: date
    test_start_date: date
    train_metrics: WeightForecastRegressionMetrics
    validation_metrics: WeightForecastRegressionMetrics
    test_metrics: WeightForecastRegressionMetrics
    validation_mae_improvement_over_dummy_kg: float
    training_contract: WeightForecastTrainingContract | None = None


def build_weight_forecast_model_artifact(
    selection_result: WeightForecastModelSelectionResult,
    *,
    created_at: datetime | None = None,
    training_contract: WeightForecastTrainingContract | None = None,
) -> WeightForecastModelArtifact:
    """Build a validated artifact from a completed model-selection result."""

    if not isinstance(selection_result, WeightForecastModelSelectionResult):
        raise TypeError("selection_result must be a WeightForecastModelSelectionResult")

    artifact_created_at = datetime.now(UTC) if created_at is None else created_at
    _validate_created_at(artifact_created_at)

    evaluation = selection_result.selected_evaluation
    preprocessor = selection_result.preprocessor

    artifact = WeightForecastModelArtifact(
        format_version=WEIGHT_FORECAST_ARTIFACT_FORMAT_VERSION,
        created_at=artifact_created_at.astimezone(UTC),
        training_contract=training_contract,
        model_kind=selection_result.selected_model_kind,
        model=selection_result.selected_model,
        preprocessor=preprocessor,
        input_feature_names=tuple(preprocessor.input_feature_names),
        output_feature_names=tuple(preprocessor.output_feature_names),
        validation_start_date=selection_result.validation_start_date,
        test_start_date=selection_result.test_start_date,
        train_metrics=evaluation.train_metrics,
        validation_metrics=evaluation.validation_metrics,
        test_metrics=evaluation.test_metrics,
        validation_mae_improvement_over_dummy_kg=float(
            selection_result.validation_mae_improvement_over_dummy_kg
        ),
    )
    validate_weight_forecast_model_artifact(artifact)

    return artifact


def validate_weight_forecast_model_artifact(
    artifact: WeightForecastModelArtifact,
) -> None:
    """Validate artifact structure, schema, fitted state, and metadata."""

    if not isinstance(artifact, WeightForecastModelArtifact):
        raise TypeError("artifact must be a WeightForecastModelArtifact")

    if isinstance(artifact.format_version, bool) or not isinstance(artifact.format_version, int):
        raise TypeError("artifact format_version must be an integer")

    if artifact.format_version != WEIGHT_FORECAST_ARTIFACT_FORMAT_VERSION:
        raise ValueError(
            f"unsupported weight-forecast artifact format version: {artifact.format_version}"
        )

    _validate_created_at(artifact.created_at)
    _validate_date("validation_start_date", artifact.validation_start_date)
    _validate_date("test_start_date", artifact.test_start_date)

    if artifact.validation_start_date >= artifact.test_start_date:
        raise ValueError("validation_start_date must be before test_start_date")

    if not isinstance(artifact.model_kind, WeightForecastModelKind):
        raise TypeError("artifact model_kind must be a WeightForecastModelKind")

    expected_model_type = _EXPECTED_MODEL_TYPES[artifact.model_kind]
    if not isinstance(artifact.model, expected_model_type):
        raise TypeError(
            f"{artifact.model_kind.value} artifact model must be a {expected_model_type.__name__}"
        )

    try:
        check_is_fitted(artifact.model)
    except NotFittedError as error:
        raise ValueError("artifact model must be fitted") from error

    if not isinstance(
        artifact.preprocessor,
        FittedWeightForecastPreprocessor,
    ):
        raise TypeError("artifact preprocessor must be a FittedWeightForecastPreprocessor")

    _validate_feature_names(
        "input_feature_names",
        artifact.input_feature_names,
        WEIGHT_FORECAST_FEATURE_NAMES,
    )
    _validate_feature_names(
        "output_feature_names",
        artifact.output_feature_names,
        PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES,
    )

    if artifact.input_feature_names != artifact.preprocessor.input_feature_names:
        raise ValueError("artifact input_feature_names must match the preprocessor schema")

    if artifact.output_feature_names != artifact.preprocessor.output_feature_names:
        raise ValueError("artifact output_feature_names must match the preprocessor schema")

    model_feature_count = getattr(artifact.model, "n_features_in_", None)
    if model_feature_count != len(artifact.output_feature_names):
        raise ValueError("artifact model feature count must match output_feature_names")

    contract = getattr(artifact, "training_contract", None)
    if contract is not None:
        validate_weight_forecast_training_contract(contract)

    _validate_metrics("train_metrics", artifact.train_metrics)
    _validate_metrics("validation_metrics", artifact.validation_metrics)
    _validate_metrics("test_metrics", artifact.test_metrics)

    improvement = artifact.validation_mae_improvement_over_dummy_kg
    if (
        isinstance(improvement, bool)
        or not isinstance(improvement, Real)
        or not isfinite(float(improvement))
    ):
        raise TypeError("validation_mae_improvement_over_dummy_kg must be a finite real number")

    if float(improvement) < 0.0:
        raise ValueError("validation_mae_improvement_over_dummy_kg must not be negative")


def save_weight_forecast_model_artifact(
    artifact: WeightForecastModelArtifact,
    path: str | PathLike[str],
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically save a validated artifact to a trusted local path."""

    validate_weight_forecast_model_artifact(artifact)

    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a boolean")

    artifact_path = _coerce_artifact_path(path)

    if artifact_path.exists():
        if artifact_path.is_dir():
            raise IsADirectoryError(f"artifact path is a directory: {artifact_path}")
        if not overwrite:
            raise FileExistsError(f"artifact already exists: {artifact_path}")

    artifact_path.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temporary_name = mkstemp(
        prefix=f".{artifact_path.name}.",
        suffix=".tmp",
        dir=artifact_path.parent,
    )
    close(descriptor)
    temporary_path = Path(temporary_name)

    try:
        joblib.dump(
            artifact,
            temporary_path,
            compress=3,
        )

        if artifact_path.exists() and not overwrite:
            raise FileExistsError(f"artifact already exists: {artifact_path}")

        replace(temporary_path, artifact_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    return artifact_path


def load_weight_forecast_model_artifact(
    path: str | PathLike[str],
) -> WeightForecastModelArtifact:
    """Load and validate an artifact from a trusted local path."""

    artifact_path = _coerce_artifact_path(path)

    if not artifact_path.exists():
        raise FileNotFoundError(f"artifact does not exist: {artifact_path}")

    if not artifact_path.is_file():
        raise IsADirectoryError(f"artifact path is not a file: {artifact_path}")

    artifact = joblib.load(artifact_path)

    if not isinstance(artifact, WeightForecastModelArtifact):
        raise TypeError("loaded object must be a WeightForecastModelArtifact")

    # Frozen slotted dataclasses saved before this optional field have a shorter
    # pickle state. Normalize only absence; do not invent provenance or horizons.
    if not hasattr(artifact, "training_contract"):
        object.__setattr__(artifact, "training_contract", None)
    validate_weight_forecast_model_artifact(artifact)

    return artifact


def _coerce_artifact_path(
    path: str | PathLike[str],
) -> Path:
    if not isinstance(path, (str, PathLike)):
        raise TypeError("artifact path must be a string or path-like object")

    artifact_path = Path(path)

    if not artifact_path.name:
        raise ValueError("artifact path must include a file name")

    return artifact_path


def _validate_created_at(value: datetime) -> None:
    if not isinstance(value, datetime):
        raise TypeError("created_at must be a datetime")

    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("created_at must be timezone-aware")


def _validate_date(name: str, value: date) -> None:
    if not isinstance(value, date) or isinstance(value, datetime):
        raise TypeError(f"{name} must be a date")


def _validate_feature_names(
    name: str,
    feature_names: tuple[str, ...],
    expected_feature_names: tuple[str, ...],
) -> None:
    if not isinstance(feature_names, tuple):
        raise TypeError(f"{name} must be a tuple")

    if not feature_names:
        raise ValueError(f"{name} must not be empty")

    if any(not isinstance(feature_name, str) or not feature_name for feature_name in feature_names):
        raise ValueError(f"{name} must contain non-empty strings")

    if len(set(feature_names)) != len(feature_names):
        raise ValueError(f"{name} must not contain duplicates")

    if feature_names != expected_feature_names:
        raise ValueError(f"{name} does not match the supported feature schema")


def _validate_metrics(
    name: str,
    metrics: WeightForecastRegressionMetrics,
) -> None:
    if not isinstance(metrics, WeightForecastRegressionMetrics):
        raise TypeError(f"{name} must be a WeightForecastRegressionMetrics")

    if isinstance(metrics.sample_count, bool) or not isinstance(metrics.sample_count, int):
        raise TypeError(f"{name}.sample_count must be an integer")

    if metrics.sample_count <= 0:
        raise ValueError(f"{name}.sample_count must be positive")

    _validate_non_negative_metric(
        f"{name}.mean_absolute_error_kg",
        metrics.mean_absolute_error_kg,
    )
    _validate_non_negative_metric(
        f"{name}.root_mean_squared_error_kg",
        metrics.root_mean_squared_error_kg,
    )

    if metrics.r2_score is not None:
        if (
            isinstance(metrics.r2_score, bool)
            or not isinstance(metrics.r2_score, Real)
            or not isfinite(float(metrics.r2_score))
        ):
            raise TypeError(f"{name}.r2_score must be a finite real number or None")


def _validate_non_negative_metric(
    name: str,
    value: float,
) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(float(value)):
        raise TypeError(f"{name} must be a finite real number")

    if float(value) < 0.0:
        raise ValueError(f"{name} must not be negative")
