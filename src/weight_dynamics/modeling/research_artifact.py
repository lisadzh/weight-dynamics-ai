"""Separate research pipeline persistence and absolute/delta prediction.

Only load trusted locally produced joblib files. Runtime checks occur after
deserialization and cannot make pickle/joblib safe for untrusted input.
"""

import platform
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from math import isfinite
from numbers import Real
from os import close, link
from pathlib import Path
from tempfile import mkstemp

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from weight_dynamics.modeling.research_schema import (
    ResearchForecastContract,
    research_feature_names,
    validate_research_contract,
)


def research_runtime_versions() -> tuple[tuple[str, str], ...]:
    return (
        ("python_major_minor", ".".join(platform.python_version_tuple()[:2])),
        ("numpy", version("numpy")),
        ("scikit-learn", version("scikit-learn")),
        ("joblib", version("joblib")),
        ("scipy", version("scipy")),
    )


def make_research_pipeline(
    contract: ResearchForecastContract, model: Ridge | RandomForestRegressor
):
    """Construct the explicit v08-style numeric branches, without fitting."""
    names = research_feature_names(contract)
    if type(model) not in (Ridge, RandomForestRegressor):
        raise TypeError("Supported research estimators are Ridge and RandomForestRegressor.")
    original = Pipeline(
        [
            (
                "impute",
                SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            ),
            ("scale", StandardScaler()),
        ]
    )
    branches = [("original", original, list(range(6)))]
    if len(names) > 6:
        activity = Pipeline(
            [
                (
                    "impute",
                    SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True),
                ),
                ("scale", StandardScaler()),
            ]
        )
        branches.append(("activity", activity, list(range(6, len(names)))))
    return Pipeline([("prepare", ColumnTransformer(branches)), ("model", clone(model))])


@dataclass(frozen=True, slots=True)
class ResearchForecastArtifact:
    format_version: int
    contract: ResearchForecastContract
    pipeline: Pipeline
    input_feature_names: tuple[str, ...]
    output_feature_names: tuple[str, ...]
    training_rows: int
    created_at: datetime
    runtime_versions: tuple[tuple[str, str], ...]


def validate_research_artifact(artifact: ResearchForecastArtifact) -> None:
    if not isinstance(artifact, ResearchForecastArtifact):
        raise TypeError("Expected a separate ResearchForecastArtifact.")
    if type(artifact.format_version) is not int or artifact.format_version != 1:
        raise ValueError("Unsupported research artifact format version.")
    validate_research_contract(artifact.contract)
    if artifact.runtime_versions != research_runtime_versions():
        raise ValueError("Research artifact runtime differs; rebuild in the serving environment.")
    if type(artifact.training_rows) is not int or artifact.training_rows < 1:
        raise ValueError("training_rows must be a positive integer.")
    if not isinstance(artifact.created_at, datetime) or artifact.created_at.utcoffset() is None:
        raise ValueError("Artifact creation timestamp must be timezone-aware.")
    if artifact.contract.training_labels_available_before.astimezone(
        UTC
    ) > artifact.created_at.astimezone(UTC):
        raise ValueError("Training label boundary cannot be later than artifact creation.")
    names = research_feature_names(artifact.contract)
    if artifact.input_feature_names != names or not isinstance(artifact.input_feature_names, tuple):
        raise ValueError("Research input feature order differs from the declared schema.")
    pipe = artifact.pipeline
    if not isinstance(pipe, Pipeline) or [name for name, _ in pipe.steps] != ["prepare", "model"]:
        raise ValueError("Research pipeline must contain prepare and model steps.")
    model = pipe.named_steps["model"]
    if type(model) not in (Ridge, RandomForestRegressor):
        raise TypeError("Unsupported research model type.")
    check_is_fitted(model)
    prepare = pipe.named_steps["prepare"]
    if (
        not isinstance(prepare, ColumnTransformer)
        or prepare.remainder != "drop"
        or prepare.transformer_weights is not None
    ):
        raise ValueError("Unsupported research preprocessing structure.")
    check_is_fitted(prepare)
    expected_branches = [("original", list(range(6)))]
    if len(names) > 6:
        expected_branches.append(("activity", list(range(6, len(names)))))
    if [(name, cols) for name, _, cols in prepare.transformers] != expected_branches:
        raise ValueError("Preprocessing branch order/column indices differ.")
    for name, _ in expected_branches:
        branch = prepare.named_transformers_[name]
        if not isinstance(branch, Pipeline) or [n for n, _ in branch.steps] != ["impute", "scale"]:
            raise ValueError("Unsupported numeric preprocessing branch.")
        imputer, scaler = branch.named_steps["impute"], branch.named_steps["scale"]
        if (
            type(imputer) is not SimpleImputer
            or imputer.strategy != "median"
            or imputer.add_indicator != (name == "original")
            or not imputer.keep_empty_features
        ):
            raise ValueError("Imputation recipe differs from the declared research recipe.")
        if type(scaler) is not StandardScaler or not scaler.with_mean or not scaler.with_std:
            raise ValueError("Scaling recipe differs from the declared research recipe.")
        check_is_fitted(imputer)
        check_is_fitted(scaler)
        if int(scaler.n_samples_seen_) != artifact.training_rows:
            raise ValueError("Preprocessing fitted row count differs from declared training_rows.")
    output_names = tuple(prepare.get_feature_names_out(list(names)))
    if artifact.output_feature_names != output_names or not isinstance(
        artifact.output_feature_names, tuple
    ):
        raise ValueError("Research transformed feature order differs.")
    if int(prepare.n_features_in_) != len(names) or int(model.n_features_in_) != len(output_names):
        raise ValueError("Fitted feature dimensions differ from research schema.")


def build_research_artifact(
    contract: ResearchForecastContract,
    pipeline: Pipeline,
    *,
    training_rows: int,
    created_at: datetime | None = None,
) -> ResearchForecastArtifact:
    """Package an already fitted pipeline; no training or selection takes place."""
    names = research_feature_names(contract)
    artifact = ResearchForecastArtifact(
        1,
        contract,
        pipeline,
        names,
        tuple(pipeline.named_steps["prepare"].get_feature_names_out(list(names))),
        training_rows,
        datetime.now(UTC) if created_at is None else created_at,
        research_runtime_versions(),
    )
    validate_research_artifact(artifact)
    return artifact


def research_input_vector(
    contract: ResearchForecastContract,
    values: Mapping[str, Real | None],
) -> np.ndarray:
    """Select by exact names, preserving explicit missing activity means only."""
    names = research_feature_names(contract)
    if set(values) != set(names):
        raise ValueError("Input keys must exactly match research feature names; no dropped fields.")
    vector = []
    for name in names:
        value = values[name]
        if value is None:
            if not name.startswith("activity_") or not name.endswith("_mean_7"):
                raise ValueError("Only activity means can be missing in the research input.")
            vector.append(np.nan)
            continue
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(float(value)):
            raise ValueError("Nonmissing research inputs must be finite numeric values.")
        number = float(value)
        if name in ("latest_weight_kg", "weight_mean_14") and number <= 0:
            raise ValueError("Research weight inputs must be positive.")
        if name == "weight_sd_14" and number < 0:
            raise ValueError("Weight standard deviation cannot be negative.")
        if name == "latest_weight_age_days" and (not number.is_integer() or not 0 <= number <= 7):
            raise ValueError("Research history is stale or has an invalid age.")
        if name == "observed_weight_days_14" and (not number.is_integer() or not 5 <= number <= 14):
            raise ValueError("Research history needs five observed dates in fourteen days.")
        if name.startswith("activity_"):
            if name.endswith("observed_days_7"):
                if not number.is_integer() or not 0 <= number <= 7:
                    raise ValueError("Activity observed-day counts must be integers in 0..7.")
            elif not 0 <= number <= 1440:
                raise ValueError("Activity means must be between zero and 1440 minutes.")
        vector.append(number)
    if contract.feature_group == "WA":
        for name in names[6:10]:
            count_name = name.replace("_mean_7", "_observed_days_7")
            if (values[name] is None) != (float(values[count_name]) < 5):
                raise ValueError("Activity mean missingness disagrees with its five-day threshold.")
    return np.asarray([vector], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class ResearchForecastPrediction:
    predicted_weight_kg: float
    persistence_weight_kg: float
    predicted_change_from_latest_kg: float
    model_output: float


def predict_research_weight(
    artifact: ResearchForecastArtifact,
    values: Mapping[str, Real | None],
    *,
    horizon_days: int,
    activity_lag_days: int,
) -> ResearchForecastPrediction:
    validate_research_artifact(artifact)
    contract = artifact.contract
    if type(horizon_days) is not int or horizon_days != contract.horizon_days:
        raise ValueError("Requested horizon differs from the trained research horizon.")
    if type(activity_lag_days) is not int or activity_lag_days != contract.activity_lag_days:
        raise ValueError("Requested activity lag differs from the trained research lag.")
    vector = research_input_vector(contract, values)
    output = np.asarray(artifact.pipeline.predict(vector), dtype=np.float64)
    if output.shape != (1,) or not np.isfinite(output).all():
        raise ValueError("Research model must return one finite prediction.")
    latest, raw = float(values["latest_weight_kg"]), float(output[0])
    weight = latest + raw if contract.target_definition == "weight_change_from_latest_kg" else raw
    if not isfinite(weight) or weight <= 0:
        raise ValueError("Research model produced an invalid absolute weight; no clipping applied.")
    return ResearchForecastPrediction(weight, latest, weight - latest, raw)


def save_research_artifact(artifact: ResearchForecastArtifact, path: str | Path) -> None:
    """Publish a complete file atomically without overwriting an existing artifact."""
    validate_research_artifact(artifact)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = mkstemp(
        prefix=".research-", suffix=".joblib", dir=destination.parent
    )
    close(descriptor)
    temporary = Path(temporary_name)
    try:
        joblib.dump(artifact, temporary)
        # An atomic hard link fails if destination already exists, on Windows/NTFS too.
        link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_research_artifact(path: str | Path) -> ResearchForecastArtifact:
    artifact = joblib.load(path)
    validate_research_artifact(artifact)
    return artifact
