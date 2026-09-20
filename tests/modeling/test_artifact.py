from dataclasses import FrozenInstanceError, replace
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID

import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

import weight_dynamics.modeling.artifact as artifact_module
from weight_dynamics.modeling import (
    PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES,
    WEIGHT_FORECAST_ARTIFACT_FORMAT_VERSION,
    WEIGHT_FORECAST_FEATURE_NAMES,
    FittedWeightForecastPreprocessor,
    ForecastMatrixSample,
    RandomForestConfiguration,
    WeightForecastModelArtifact,
    WeightForecastModelKind,
    WeightForecastModelMatrix,
    WeightForecastModelSelectionResult,
    WeightForecastTemporalSplit,
    build_weight_forecast_model_artifact,
    load_weight_forecast_model_artifact,
    preprocess_weight_forecast_split,
    save_weight_forecast_model_artifact,
    select_weight_forecast_model,
    train_weight_forecast_baselines,
    train_weight_forecast_random_forest,
    validate_weight_forecast_model_artifact,
)

USER_ID = UUID("11111111-1111-1111-1111-111111111111")
FIRST_DAY = date(2024, 1, 1)
CREATED_AT = datetime(2024, 6, 1, 12, 30, tzinfo=UTC)


def make_matrix(
    *,
    start_offset: int,
    row_count: int,
) -> WeightForecastModelMatrix:
    feature_rows = []
    target_values = []
    samples = []

    for row_index in range(row_count):
        offset = start_offset + row_index
        feature_date = FIRST_DAY + timedelta(days=offset)

        feature_rows.append(
            [
                (((offset + 1) * (feature_index + 3)) % 29) / 10.0 + feature_index / 100.0
                for feature_index in range(len(WEIGHT_FORECAST_FEATURE_NAMES))
            ]
        )
        target_values.append(72.0 + offset * 0.08 + (offset % 3) * 0.03)
        samples.append(
            ForecastMatrixSample(
                user_id=USER_ID,
                feature_date=feature_date,
                target_date=feature_date + timedelta(days=1),
                horizon_days=1,
                target_measurement_count=1,
                has_target_measurement=True,
            )
        )

    return WeightForecastModelMatrix(
        feature_names=WEIGHT_FORECAST_FEATURE_NAMES,
        features=np.asarray(feature_rows, dtype=np.float64),
        targets=np.asarray(target_values, dtype=np.float64),
        samples=tuple(samples),
    )


@pytest.fixture(scope="module")
def selection_result() -> WeightForecastModelSelectionResult:
    validation_start_date = FIRST_DAY + timedelta(days=20)
    test_start_date = FIRST_DAY + timedelta(days=40)

    temporal_split = WeightForecastTemporalSplit(
        validation_start_date=validation_start_date,
        test_start_date=test_start_date,
        train=make_matrix(
            start_offset=0,
            row_count=12,
        ),
        validation=make_matrix(
            start_offset=20,
            row_count=6,
        ),
        test=make_matrix(
            start_offset=40,
            row_count=6,
        ),
        purged_samples=(),
    )
    preprocessed_split = preprocess_weight_forecast_split(temporal_split)
    baseline_result = train_weight_forecast_baselines(
        preprocessed_split,
        ridge_alphas=(0.1, 1.0),
    )
    random_forest_result = train_weight_forecast_random_forest(
        preprocessed_split,
        configurations=(
            RandomForestConfiguration(
                n_estimators=8,
                max_depth=3,
                min_samples_leaf=1,
                max_features=0.75,
            ),
        ),
    )

    return select_weight_forecast_model(
        baseline_result,
        random_forest_result,
    )


@pytest.fixture
def artifact(
    selection_result: WeightForecastModelSelectionResult,
) -> WeightForecastModelArtifact:
    return build_weight_forecast_model_artifact(
        selection_result,
        created_at=CREATED_AT,
    )


def fit_model_for_kind(
    model_kind: WeightForecastModelKind,
    *,
    feature_count: int,
):
    features = np.arange(
        8 * feature_count,
        dtype=np.float64,
    ).reshape(8, feature_count)
    targets = np.linspace(
        70.0,
        71.0,
        num=8,
        dtype=np.float64,
    )

    if model_kind is WeightForecastModelKind.DUMMY:
        model = DummyRegressor(strategy="median")
    elif model_kind is WeightForecastModelKind.RIDGE:
        model = Ridge(alpha=1.0)
    else:
        model = RandomForestRegressor(
            n_estimators=4,
            max_depth=2,
            random_state=42,
            n_jobs=1,
        )

    model.fit(features, targets)

    return model


def replace_metric(
    artifact: WeightForecastModelArtifact,
    metric_field: str,
    **changes,
) -> WeightForecastModelArtifact:
    metrics = replace(
        getattr(artifact, metric_field),
        **changes,
    )

    return replace(
        artifact,
        **{metric_field: metrics},
    )


def test_artifact_format_version_is_stable() -> None:
    assert WEIGHT_FORECAST_ARTIFACT_FORMAT_VERSION == 1


def test_build_returns_complete_artifact(
    artifact: WeightForecastModelArtifact,
    selection_result: WeightForecastModelSelectionResult,
) -> None:
    assert artifact.format_version == 1
    assert artifact.created_at == CREATED_AT
    assert artifact.model_kind is selection_result.selected_model_kind
    assert artifact.model is selection_result.selected_model
    assert artifact.preprocessor is selection_result.preprocessor
    assert artifact.input_feature_names == WEIGHT_FORECAST_FEATURE_NAMES
    assert artifact.output_feature_names == PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES
    assert artifact.validation_start_date == selection_result.validation_start_date
    assert artifact.test_start_date == selection_result.test_start_date
    assert artifact.train_metrics == selection_result.selected_evaluation.train_metrics
    assert artifact.validation_metrics == selection_result.selected_evaluation.validation_metrics
    assert artifact.test_metrics == selection_result.selected_evaluation.test_metrics
    assert (
        artifact.validation_mae_improvement_over_dummy_kg
        == selection_result.validation_mae_improvement_over_dummy_kg
    )


def test_build_normalizes_created_at_to_utc(
    selection_result: WeightForecastModelSelectionResult,
) -> None:
    local_time = datetime(
        2024,
        6,
        1,
        14,
        30,
        tzinfo=timezone(timedelta(hours=2)),
    )

    artifact = build_weight_forecast_model_artifact(
        selection_result,
        created_at=local_time,
    )

    assert artifact.created_at == CREATED_AT
    assert artifact.created_at.tzinfo is UTC


def test_build_uses_current_aware_time_by_default(
    selection_result: WeightForecastModelSelectionResult,
) -> None:
    before = datetime.now(UTC)

    artifact = build_weight_forecast_model_artifact(selection_result)

    after = datetime.now(UTC)

    assert before <= artifact.created_at <= after
    assert artifact.created_at.tzinfo is UTC


def test_artifact_is_immutable_and_uses_slots(
    artifact: WeightForecastModelArtifact,
) -> None:
    with pytest.raises(FrozenInstanceError):
        artifact.format_version = 2

    assert not hasattr(artifact, "__dict__")


def test_build_rejects_invalid_selection_result() -> None:
    with pytest.raises(
        TypeError,
        match="selection_result must be",
    ):
        build_weight_forecast_model_artifact(object())


@pytest.mark.parametrize(
    "created_at",
    [
        date(2024, 6, 1),
        "2024-06-01",
        1,
    ],
)
def test_build_rejects_invalid_created_at(
    selection_result: WeightForecastModelSelectionResult,
    created_at,
) -> None:
    with pytest.raises(
        TypeError,
        match="created_at must be a datetime",
    ):
        build_weight_forecast_model_artifact(
            selection_result,
            created_at=created_at,
        )


def test_build_rejects_naive_created_at(
    selection_result: WeightForecastModelSelectionResult,
) -> None:
    with pytest.raises(
        ValueError,
        match="timezone-aware",
    ):
        build_weight_forecast_model_artifact(
            selection_result,
            created_at=datetime(2024, 6, 1, 12, 30),
        )


def test_validate_accepts_complete_artifact(
    artifact: WeightForecastModelArtifact,
) -> None:
    assert validate_weight_forecast_model_artifact(artifact) is None


def test_validate_rejects_invalid_artifact_type() -> None:
    with pytest.raises(
        TypeError,
        match="artifact must be",
    ):
        validate_weight_forecast_model_artifact(object())


@pytest.mark.parametrize(
    "format_version",
    [
        True,
        1.0,
        "1",
        None,
    ],
)
def test_validate_rejects_invalid_format_version_type(
    artifact: WeightForecastModelArtifact,
    format_version,
) -> None:
    invalid_artifact = replace(
        artifact,
        format_version=format_version,
    )

    with pytest.raises(
        TypeError,
        match="format_version must be an integer",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


def test_validate_rejects_unsupported_format_version(
    artifact: WeightForecastModelArtifact,
) -> None:
    invalid_artifact = replace(
        artifact,
        format_version=2,
    )

    with pytest.raises(
        ValueError,
        match="unsupported",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


def test_validate_rejects_invalid_created_at(
    artifact: WeightForecastModelArtifact,
) -> None:
    invalid_artifact = replace(
        artifact,
        created_at="2024-06-01",
    )

    with pytest.raises(
        TypeError,
        match="created_at must be a datetime",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


def test_validate_rejects_naive_created_at(
    artifact: WeightForecastModelArtifact,
) -> None:
    invalid_artifact = replace(
        artifact,
        created_at=datetime(2024, 6, 1, 12, 30),
    )

    with pytest.raises(
        ValueError,
        match="timezone-aware",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


@pytest.mark.parametrize(
    ("field_name", "field_value"),
    [
        ("validation_start_date", datetime(2024, 2, 1)),
        ("test_start_date", "2024-03-01"),
    ],
)
def test_validate_rejects_invalid_date_types(
    artifact: WeightForecastModelArtifact,
    field_name: str,
    field_value,
) -> None:
    invalid_artifact = replace(
        artifact,
        **{field_name: field_value},
    )

    with pytest.raises(
        TypeError,
        match=f"{field_name} must be a date",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


def test_validate_rejects_reversed_boundaries(
    artifact: WeightForecastModelArtifact,
) -> None:
    invalid_artifact = replace(
        artifact,
        validation_start_date=artifact.test_start_date,
    )

    with pytest.raises(
        ValueError,
        match="must be before",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


def test_validate_rejects_invalid_model_kind(
    artifact: WeightForecastModelArtifact,
) -> None:
    invalid_artifact = replace(
        artifact,
        model_kind="ridge",
    )

    with pytest.raises(
        TypeError,
        match="model_kind must be",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


def test_validate_rejects_model_type_mismatch(
    artifact: WeightForecastModelArtifact,
) -> None:
    alternative_kinds = [
        kind for kind in WeightForecastModelKind if kind is not artifact.model_kind
    ]
    invalid_artifact = replace(
        artifact,
        model_kind=alternative_kinds[0],
    )

    with pytest.raises(
        TypeError,
        match="artifact model must be",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


def test_validate_rejects_unfitted_model(
    artifact: WeightForecastModelArtifact,
) -> None:
    if artifact.model_kind is WeightForecastModelKind.DUMMY:
        model = DummyRegressor(strategy="median")
    elif artifact.model_kind is WeightForecastModelKind.RIDGE:
        model = Ridge(alpha=1.0)
    else:
        model = RandomForestRegressor(
            n_estimators=4,
            random_state=42,
            n_jobs=1,
        )

    invalid_artifact = replace(
        artifact,
        model=model,
    )

    with pytest.raises(
        ValueError,
        match="model must be fitted",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


def test_validate_rejects_invalid_preprocessor_type(
    artifact: WeightForecastModelArtifact,
) -> None:
    invalid_artifact = replace(
        artifact,
        preprocessor=object(),
    )

    with pytest.raises(
        TypeError,
        match="preprocessor must be",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


@pytest.mark.parametrize(
    "field_name",
    [
        "input_feature_names",
        "output_feature_names",
    ],
)
def test_validate_rejects_non_tuple_feature_names(
    artifact: WeightForecastModelArtifact,
    field_name: str,
) -> None:
    invalid_artifact = replace(
        artifact,
        **{field_name: list(getattr(artifact, field_name))},
    )

    with pytest.raises(
        TypeError,
        match=f"{field_name} must be a tuple",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


@pytest.mark.parametrize(
    "field_name",
    [
        "input_feature_names",
        "output_feature_names",
    ],
)
def test_validate_rejects_empty_feature_names(
    artifact: WeightForecastModelArtifact,
    field_name: str,
) -> None:
    invalid_artifact = replace(
        artifact,
        **{field_name: ()},
    )

    with pytest.raises(
        ValueError,
        match=f"{field_name} must not be empty",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


def test_validate_rejects_invalid_feature_name_value(
    artifact: WeightForecastModelArtifact,
) -> None:
    invalid_names = artifact.input_feature_names[:-1] + ("",)
    invalid_artifact = replace(
        artifact,
        input_feature_names=invalid_names,
    )

    with pytest.raises(
        ValueError,
        match="non-empty strings",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


def test_validate_rejects_duplicate_feature_names(
    artifact: WeightForecastModelArtifact,
) -> None:
    invalid_names = (
        artifact.input_feature_names[1],
        *artifact.input_feature_names[1:],
    )
    invalid_artifact = replace(
        artifact,
        input_feature_names=invalid_names,
    )

    with pytest.raises(
        ValueError,
        match="must not contain duplicates",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


@pytest.mark.parametrize(
    "field_name",
    [
        "input_feature_names",
        "output_feature_names",
    ],
)
def test_validate_rejects_unsupported_feature_schema(
    artifact: WeightForecastModelArtifact,
    field_name: str,
) -> None:
    feature_names = getattr(artifact, field_name)
    invalid_names = (
        f"changed_{feature_names[0]}",
        *feature_names[1:],
    )
    invalid_artifact = replace(
        artifact,
        **{field_name: invalid_names},
    )

    with pytest.raises(
        ValueError,
        match="supported feature schema",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


def test_validate_rejects_preprocessor_input_schema_mismatch(
    artifact: WeightForecastModelArtifact,
) -> None:
    invalid_preprocessor = replace(
        artifact.preprocessor,
        input_feature_names=(artifact.preprocessor.input_feature_names[:-1]),
    )
    invalid_artifact = replace(
        artifact,
        preprocessor=invalid_preprocessor,
    )

    with pytest.raises(
        ValueError,
        match="must match the preprocessor schema",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


def test_validate_rejects_preprocessor_output_schema_mismatch(
    artifact: WeightForecastModelArtifact,
) -> None:
    invalid_preprocessor = replace(
        artifact.preprocessor,
        output_feature_names=(artifact.preprocessor.output_feature_names[:-1]),
    )
    invalid_artifact = replace(
        artifact,
        preprocessor=invalid_preprocessor,
    )

    with pytest.raises(
        ValueError,
        match="must match the preprocessor schema",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


def test_validate_rejects_model_feature_count_mismatch(
    artifact: WeightForecastModelArtifact,
) -> None:
    invalid_model = fit_model_for_kind(
        artifact.model_kind,
        feature_count=3,
    )
    invalid_artifact = replace(
        artifact,
        model=invalid_model,
    )

    with pytest.raises(
        ValueError,
        match="model feature count",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


@pytest.mark.parametrize(
    "metric_field",
    [
        "train_metrics",
        "validation_metrics",
        "test_metrics",
    ],
)
def test_validate_rejects_invalid_metrics_type(
    artifact: WeightForecastModelArtifact,
    metric_field: str,
) -> None:
    invalid_artifact = replace(
        artifact,
        **{metric_field: object()},
    )

    with pytest.raises(
        TypeError,
        match=f"{metric_field} must be",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


@pytest.mark.parametrize(
    "sample_count",
    [
        True,
        1.5,
        "1",
        None,
    ],
)
def test_validate_rejects_invalid_sample_count_type(
    artifact: WeightForecastModelArtifact,
    sample_count,
) -> None:
    invalid_artifact = replace_metric(
        artifact,
        "validation_metrics",
        sample_count=sample_count,
    )

    with pytest.raises(
        TypeError,
        match="sample_count must be an integer",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


@pytest.mark.parametrize(
    "sample_count",
    [
        0,
        -1,
    ],
)
def test_validate_rejects_non_positive_sample_count(
    artifact: WeightForecastModelArtifact,
    sample_count: int,
) -> None:
    invalid_artifact = replace_metric(
        artifact,
        "validation_metrics",
        sample_count=sample_count,
    )

    with pytest.raises(
        ValueError,
        match="sample_count must be positive",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


@pytest.mark.parametrize(
    "value",
    [
        True,
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_validate_rejects_invalid_mae(
    artifact: WeightForecastModelArtifact,
    value,
) -> None:
    invalid_artifact = replace_metric(
        artifact,
        "validation_metrics",
        mean_absolute_error_kg=value,
    )

    with pytest.raises(
        TypeError,
        match="mean_absolute_error_kg must be",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


def test_validate_rejects_negative_mae(
    artifact: WeightForecastModelArtifact,
) -> None:
    invalid_artifact = replace_metric(
        artifact,
        "validation_metrics",
        mean_absolute_error_kg=-0.1,
    )

    with pytest.raises(
        ValueError,
        match="mean_absolute_error_kg must not be negative",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


def test_validate_rejects_negative_rmse(
    artifact: WeightForecastModelArtifact,
) -> None:
    invalid_artifact = replace_metric(
        artifact,
        "test_metrics",
        root_mean_squared_error_kg=-0.1,
    )

    with pytest.raises(
        ValueError,
        match="root_mean_squared_error_kg must not be negative",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


@pytest.mark.parametrize(
    "value",
    [
        True,
        "0.5",
        float("nan"),
        float("inf"),
    ],
)
def test_validate_rejects_invalid_r2_score(
    artifact: WeightForecastModelArtifact,
    value,
) -> None:
    invalid_artifact = replace_metric(
        artifact,
        "test_metrics",
        r2_score=value,
    )

    with pytest.raises(
        TypeError,
        match="r2_score must be",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


@pytest.mark.parametrize(
    "value",
    [
        True,
        None,
        float("nan"),
        float("inf"),
        "0.1",
    ],
)
def test_validate_rejects_invalid_improvement(
    artifact: WeightForecastModelArtifact,
    value,
) -> None:
    invalid_artifact = replace(
        artifact,
        validation_mae_improvement_over_dummy_kg=value,
    )

    with pytest.raises(
        TypeError,
        match="improvement_over_dummy_kg must be",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


def test_validate_rejects_negative_improvement(
    artifact: WeightForecastModelArtifact,
) -> None:
    invalid_artifact = replace(
        artifact,
        validation_mae_improvement_over_dummy_kg=-0.1,
    )

    with pytest.raises(
        ValueError,
        match="improvement_over_dummy_kg must not be negative",
    ):
        validate_weight_forecast_model_artifact(invalid_artifact)


def test_save_creates_parent_directories_and_returns_path(
    artifact: WeightForecastModelArtifact,
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "nested" / "models" / "weight-forecast.joblib"

    saved_path = save_weight_forecast_model_artifact(
        artifact,
        artifact_path,
    )

    assert saved_path == artifact_path
    assert artifact_path.is_file()


def test_save_accepts_string_path(
    artifact: WeightForecastModelArtifact,
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "weight-forecast.joblib"

    saved_path = save_weight_forecast_model_artifact(
        artifact,
        str(artifact_path),
    )

    assert saved_path == artifact_path
    assert artifact_path.is_file()


def test_save_and_load_preserve_artifact_and_predictions(
    artifact: WeightForecastModelArtifact,
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "weight-forecast.joblib"
    features = np.linspace(
        -1.0,
        1.0,
        num=2 * len(artifact.output_feature_names),
        dtype=np.float64,
    ).reshape(
        2,
        len(artifact.output_feature_names),
    )
    expected_predictions = artifact.model.predict(features)

    save_weight_forecast_model_artifact(
        artifact,
        artifact_path,
    )
    loaded_artifact = load_weight_forecast_model_artifact(artifact_path)
    actual_predictions = loaded_artifact.model.predict(features)

    assert loaded_artifact.format_version == artifact.format_version
    assert loaded_artifact.created_at == artifact.created_at
    assert loaded_artifact.model_kind is artifact.model_kind
    assert loaded_artifact.input_feature_names == artifact.input_feature_names
    assert loaded_artifact.output_feature_names == artifact.output_feature_names
    assert loaded_artifact.validation_start_date == artifact.validation_start_date
    assert loaded_artifact.test_start_date == artifact.test_start_date
    assert loaded_artifact.train_metrics == artifact.train_metrics
    assert loaded_artifact.validation_metrics == artifact.validation_metrics
    assert loaded_artifact.test_metrics == artifact.test_metrics
    np.testing.assert_allclose(
        actual_predictions,
        expected_predictions,
        rtol=0.0,
        atol=0.0,
    )


def test_save_rejects_existing_file_without_overwrite(
    artifact: WeightForecastModelArtifact,
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "weight-forecast.joblib"
    save_weight_forecast_model_artifact(
        artifact,
        artifact_path,
    )

    with pytest.raises(
        FileExistsError,
        match="already exists",
    ):
        save_weight_forecast_model_artifact(
            artifact,
            artifact_path,
        )


def test_save_overwrites_existing_file_when_requested(
    artifact: WeightForecastModelArtifact,
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "weight-forecast.joblib"
    updated_artifact = replace(
        artifact,
        created_at=CREATED_AT + timedelta(days=1),
    )

    save_weight_forecast_model_artifact(
        artifact,
        artifact_path,
    )
    save_weight_forecast_model_artifact(
        updated_artifact,
        artifact_path,
        overwrite=True,
    )
    loaded_artifact = load_weight_forecast_model_artifact(artifact_path)

    assert loaded_artifact.created_at == updated_artifact.created_at


@pytest.mark.parametrize(
    "overwrite",
    [
        0,
        1,
        None,
        "true",
    ],
)
def test_save_rejects_invalid_overwrite(
    artifact: WeightForecastModelArtifact,
    tmp_path: Path,
    overwrite,
) -> None:
    with pytest.raises(
        TypeError,
        match="overwrite must be a boolean",
    ):
        save_weight_forecast_model_artifact(
            artifact,
            tmp_path / "weight-forecast.joblib",
            overwrite=overwrite,
        )


@pytest.mark.parametrize(
    "path",
    [
        None,
        1,
        True,
        object(),
    ],
)
def test_paths_reject_invalid_types(
    artifact: WeightForecastModelArtifact,
    path,
) -> None:
    with pytest.raises(
        TypeError,
        match="string or path-like",
    ):
        save_weight_forecast_model_artifact(
            artifact,
            path,
        )

    with pytest.raises(
        TypeError,
        match="string or path-like",
    ):
        load_weight_forecast_model_artifact(path)


def test_save_rejects_path_without_file_name(
    artifact: WeightForecastModelArtifact,
) -> None:
    with pytest.raises(
        ValueError,
        match="must include a file name",
    ):
        save_weight_forecast_model_artifact(
            artifact,
            "",
        )


def test_save_rejects_directory_path(
    artifact: WeightForecastModelArtifact,
    tmp_path: Path,
) -> None:
    with pytest.raises(
        IsADirectoryError,
        match="is a directory",
    ):
        save_weight_forecast_model_artifact(
            artifact,
            tmp_path,
        )


def test_load_rejects_missing_file(
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "missing.joblib"

    with pytest.raises(
        FileNotFoundError,
        match="does not exist",
    ):
        load_weight_forecast_model_artifact(artifact_path)


def test_load_rejects_directory_path(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        IsADirectoryError,
        match="is not a file",
    ):
        load_weight_forecast_model_artifact(tmp_path)


def test_load_rejects_unexpected_object(
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "unexpected.joblib"
    joblib.dump(
        {"unexpected": True},
        artifact_path,
    )

    with pytest.raises(
        TypeError,
        match="loaded object must be",
    ):
        load_weight_forecast_model_artifact(artifact_path)


def test_load_rejects_unsupported_version(
    artifact: WeightForecastModelArtifact,
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "future.joblib"
    joblib.dump(
        replace(
            artifact,
            format_version=2,
        ),
        artifact_path,
    )

    with pytest.raises(
        ValueError,
        match="unsupported",
    ):
        load_weight_forecast_model_artifact(artifact_path)


def test_load_rejects_empty_corrupted_file(
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "corrupted.joblib"
    artifact_path.write_bytes(b"")

    with pytest.raises(EOFError):
        load_weight_forecast_model_artifact(artifact_path)


def test_save_removes_temporary_file_after_failure(
    artifact: WeightForecastModelArtifact,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact_path = tmp_path / "models" / "weight-forecast.joblib"

    def fail_dump(*args, **kwargs):
        raise RuntimeError("simulated serialization failure")

    monkeypatch.setattr(
        artifact_module.joblib,
        "dump",
        fail_dump,
    )

    with pytest.raises(
        RuntimeError,
        match="simulated serialization failure",
    ):
        save_weight_forecast_model_artifact(
            artifact,
            artifact_path,
        )

    assert not artifact_path.exists()
    assert list(artifact_path.parent.glob(f".{artifact_path.name}.*.tmp")) == []


def test_loaded_preprocessor_keeps_expected_type(
    artifact: WeightForecastModelArtifact,
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "weight-forecast.joblib"

    save_weight_forecast_model_artifact(
        artifact,
        artifact_path,
    )
    loaded_artifact = load_weight_forecast_model_artifact(artifact_path)

    assert isinstance(
        loaded_artifact.preprocessor,
        FittedWeightForecastPreprocessor,
    )
