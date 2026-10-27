"""Research format tests use tiny synthetic fitted models, never PMData scores."""

from dataclasses import replace
from datetime import UTC, datetime

import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge

from weight_dynamics.data_preparation.research_activity_features import (
    RESEARCH_ACTIVITY_FEATURE_NAMES,
)
from weight_dynamics.modeling.research_artifact import (
    build_research_artifact,
    load_research_artifact,
    make_research_pipeline,
    predict_research_weight,
    research_input_vector,
    save_research_artifact,
    validate_research_artifact,
)
from weight_dynamics.modeling.research_schema import (
    ResearchForecastContract,
    research_feature_names,
    validate_research_contract,
)


def contract(group="W", target="weight_change_from_latest_kg", **changes):
    return replace(
        ResearchForecastContract(
            "synthetic",
            "artifact_unit_test",
            "a" * 64,
            "b" * 64,
            7,
            group,
            0 if group == "W" else 1,
            target,
            datetime(2020, 1, 1, tzinfo=UTC),
        ),
        **changes,
    )


def values(c):
    row = dict(zip(research_feature_names(c)[:6], (70, 0, 5, 71, 1, -2), strict=True))
    activity = dict(
        zip(RESEARCH_ACTIVITY_FEATURE_NAMES, (10, 7, 20, 7, None, 0, 600, 7), strict=True)
    )
    row.update({name: activity[name] for name in research_feature_names(c)[6:]})
    return row


def fitted(c, family="ridge", output=1.5):
    rows = [values(c) for _ in range(8)]
    for i, row in enumerate(rows):
        row["latest_weight_kg"] += i
    x = np.concatenate([research_input_vector(c, row) for row in rows])
    model = Ridge() if family == "ridge" else RandomForestRegressor(n_estimators=5, random_state=42)
    pipe = make_research_pipeline(c, model).fit(x, np.full(8, output))
    return build_research_artifact(c, pipe, training_rows=8)


@pytest.mark.parametrize("group", ["W", "WV", "WC", "WA"])
@pytest.mark.parametrize("family", ["ridge", "forest"])
def test_round_trip_keeps_predictions_and_preprocessing(tmp_path, group, family):
    c = contract(group)
    artifact = fitted(c, family)
    row = values(c)
    before = predict_research_weight(
        artifact, row, horizon_days=7, activity_lag_days=c.activity_lag_days
    )
    path = tmp_path / "research.joblib"
    save_research_artifact(artifact, path)
    restored = load_research_artifact(path)
    assert before == predict_research_weight(
        restored, row, horizon_days=7, activity_lag_days=c.activity_lag_days
    )
    assert before.model_output == pytest.approx(1.5)
    assert before.predicted_weight_kg == pytest.approx(71.5)
    assert before.persistence_weight_kg == 70
    assert restored.input_feature_names == research_feature_names(c)
    for name in artifact.pipeline.named_steps["prepare"].named_transformers_:
        original = artifact.pipeline.named_steps["prepare"].named_transformers_[name]
        saved = restored.pipeline.named_steps["prepare"].named_transformers_[name]
        assert np.array_equal(original.named_steps["scale"].mean_, saved.named_steps["scale"].mean_)


def test_absolute_output_not_added_to_latest_weight():
    c = contract(target="absolute_weight_kg")
    result = predict_research_weight(
        fitted(c, output=75), values(c), horizon_days=7, activity_lag_days=0
    )
    assert result.predicted_weight_kg == 75
    assert result.predicted_change_from_latest_kg == 5


def test_negative_delta_preserved_without_clipping():
    c = contract()
    result = predict_research_weight(
        fitted(c, output=-1.5), values(c), horizon_days=7, activity_lag_days=0
    )
    assert result.predicted_weight_kg == 68.5


def test_invalid_absolute_prediction_rejected():
    c = contract()
    with pytest.raises(ValueError, match="invalid absolute"):
        predict_research_weight(
            fitted(c, output=-100), values(c), horizon_days=7, activity_lag_days=0
        )


def test_activity_order_is_all_means_then_counts_and_mapping_order_irrelevant():
    c = contract("WA")
    names = research_feature_names(c)
    assert names[6:10] == RESEARCH_ACTIVITY_FEATURE_NAMES[::2]
    assert names[10:] == RESEARCH_ACTIVITY_FEATURE_NAMES[1::2]
    row = values(c)
    assert np.array_equal(
        research_input_vector(c, row),
        research_input_vector(c, dict(reversed(list(row.items())))),
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"schema": "application_daily_v1"},
        {"preprocessing_recipe": "guess"},
        {"training_daily_weight_policy": "unknown"},
        {"source_kind": "unknown"},
        {"source_name": " "},
        {"source_sha256": "bad"},
        {"protocol_sha256": "bad"},
        {"horizon_days": 365},
        {"horizon_days": True},
        {"feature_group": "WPL"},
        {"activity_lag_days": 1},
        {"target_definition": "delta_unknown"},
        {"training_labels_available_before": datetime(2020, 1, 1)},
        {"minimum_weight_days": 1},
        {"weight_window_days": 28},
        {"maximum_weight_age_days": 8},
        {"activity_window_days": 14},
        {"minimum_activity_days": True},
    ],
)
def test_invalid_contract_rejected(changes):
    with pytest.raises(ValueError):
        validate_research_contract(contract(**changes))


@pytest.mark.parametrize("lag", [0, 3, True])
def test_activity_group_requires_supported_lag(lag):
    with pytest.raises(ValueError):
        validate_research_contract(contract("WA", activity_lag_days=lag))


def test_lag_two_and_fourteen_day_contract_supported():
    c = contract("WA", activity_lag_days=2, horizon_days=14)
    assert (
        predict_research_weight(
            fitted(c), values(c), horizon_days=14, activity_lag_days=2
        ).predicted_weight_kg
        > 0
    )


@pytest.mark.parametrize("horizon,lag", [(14, 0), (True, 0), (7, 1), (7, False)])
def test_wrong_request_scope_rejected(horizon, lag):
    c = contract()
    with pytest.raises(ValueError):
        predict_research_weight(fitted(c), values(c), horizon_days=horizon, activity_lag_days=lag)


@pytest.mark.parametrize(
    "field,value",
    [
        ("latest_weight_kg", None),
        ("weight_mean_14", 0),
        ("weight_sd_14", -1),
        ("latest_weight_age_days", 8),
        ("latest_weight_age_days", 0.5),
        ("observed_weight_days_14", 4),
        ("observed_weight_days_14", 15),
        ("weight_change_first_to_last_14", float("inf")),
        ("latest_weight_kg", True),
    ],
)
def test_invalid_weight_input_rejected(field, value):
    c = contract()
    row = values(c)
    row[field] = value
    with pytest.raises(ValueError):
        research_input_vector(c, row)


def test_extra_or_missing_keys_not_silently_dropped():
    c = contract()
    for row in (
        {**values(c), "age": 30},
        {k: v for k, v in values(c).items() if k != "weight_sd_14"},
    ):
        with pytest.raises(ValueError, match="exactly match"):
            research_input_vector(c, row)


@pytest.mark.parametrize(
    "field,value",
    [
        ("activity_lightly_active_minutes_observed_days_7", None),
        ("activity_lightly_active_minutes_observed_days_7", 8),
        ("activity_lightly_active_minutes_mean_7", 1441),
        ("activity_lightly_active_minutes_mean_7", float("nan")),
        ("activity_lightly_active_minutes_mean_7", None),
        ("activity_very_active_minutes_mean_7", 0),
    ],
)
def test_invalid_or_inconsistent_activity_input_rejected(field, value):
    c = contract("WA")
    row = values(c)
    row[field] = value
    with pytest.raises(ValueError):
        research_input_vector(c, row)


def test_unfitted_pipeline_rejected():
    c = contract()
    with pytest.raises((NotFittedError, AttributeError)):
        build_research_artifact(c, make_research_pipeline(c, Ridge()), training_rows=8)


def test_dummy_is_not_silently_treated_as_persistence():
    with pytest.raises(TypeError):
        make_research_pipeline(contract(), DummyRegressor())


def test_existing_file_not_overwritten(tmp_path):
    path = tmp_path / "existing.joblib"
    path.write_bytes(b"keep this file")
    with pytest.raises(FileExistsError):
        save_research_artifact(fitted(contract()), path)
    assert path.read_bytes() == b"keep this file"
    assert not list(tmp_path.glob(".research-*"))


@pytest.mark.parametrize(
    "change",
    [
        {"format_version": 2},
        {"input_feature_names": ()},
        {"output_feature_names": ()},
        {"training_rows": 9},
        {"training_rows": True},
        {"runtime_versions": ()},
        {"created_at": datetime(2020, 1, 1)},
        {"created_at": datetime(2019, 1, 1, tzinfo=UTC)},
    ],
)
def test_invalid_artifact_rejected(change):
    with pytest.raises(ValueError):
        validate_research_artifact(replace(fitted(contract()), **change))


def test_activity_missing_indicator_recipe_cannot_change():
    artifact = fitted(contract("WA"))
    artifact.pipeline.named_steps["prepare"].named_transformers_["activity"].named_steps[
        "impute"
    ].add_indicator = True
    with pytest.raises(ValueError, match="Imputation recipe"):
        validate_research_artifact(artifact)


def test_legacy_or_arbitrary_joblib_not_accepted_as_research_artifact(tmp_path):
    path = tmp_path / "other.joblib"
    joblib.dump({"format_version": 1}, path)
    with pytest.raises(TypeError, match="separate ResearchForecastArtifact"):
        load_research_artifact(path)
