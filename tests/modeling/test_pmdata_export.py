"""Frozen replay/export checks on small synthetic reference bundles."""

import importlib.util
from datetime import UTC, date, datetime, time, timedelta
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor

from weight_dynamics.modeling.pmdata_export import (
    FOLD,
    GROUPS,
    contract_for,
    digest,
    export_pmdata_artifacts,
    feature_values,
    partition,
    prepare_sources,
    read_csv,
    read_json,
    write_csv,
    write_json,
)
from weight_dynamics.modeling.research_artifact import make_research_pipeline, research_input_vector
from weight_dynamics.modeling.research_schema import research_feature_names


def candidate(day="2020-01-11", **changes):
    origin = date.fromisoformat(day)
    row = {
        "participant": "fixture_person",
        "origin_date": day,
        "horizon_days": "7",
        "target_date": str(origin + timedelta(days=7)),
        "target_first_available_assumed": f"{origin + timedelta(days=7)}T08:00:00+00:00",
        "forecast_cutoff_assumed": datetime.combine(origin, time.max, UTC).isoformat(),
        "latest_weight_information_time": f"{day}T08:00:00+00:00",
        "latest_observation_date": day,
        "target_weight_kg": "70.5",
        "latest_weight_kg": "70.0",
        "latest_weight_age_days": "0",
        "observed_weight_days_14": "5",
        "weight_mean_14": "71",
        "weight_sd_14": "1",
        "weight_change_first_to_last_14": "-2",
    }
    row.update(changes)
    return row


@pytest.mark.parametrize(
    "day,available,expected",
    [
        ("2019-12-01", "2019-12-10", "train"),
        ("2019-12-14", "2019-12-21", None),
        ("2019-12-21", "2019-12-28", "validation"),
        ("2020-01-04", "2020-01-11", None),
        ("2020-01-11", "2020-01-18", "evaluation"),
        ("2020-01-17", "2020-01-24", "evaluation"),
        ("2020-01-18", "2020-01-25", None),
        ("2020-01-11", "2020-02-01", None),
    ],
)
def test_temporal_boundaries(day, available, expected):
    assert (
        partition(candidate(day, target_first_available_assumed=f"{available}T08:00:00+00:00"))
        == expected
    )


def test_other_horizon_excluded():
    assert partition(candidate(horizon_days="14")) is None


@pytest.mark.parametrize(
    "changes",
    [
        {"target_date": "2020-01-19"},
        {"target_first_available_assumed": "2020-01-18T08:00:00"},
        {"latest_weight_information_time": "2020-01-12T08:00:00+00:00"},
        {"forecast_cutoff_assumed": "2020-01-12T08:00:00+00:00"},
        {"latest_observation_date": "2020-01-12"},
    ],
)
def test_invalid_target_or_future_information_rejected(changes):
    with pytest.raises(ValueError):
        partition(candidate(**changes))


@pytest.fixture
def bundle(tmp_path):
    original, activity, reference = [
        tmp_path / name for name in ("original", "activity", "reference")
    ]
    for path in (original, activity, reference):
        path.mkdir()
    originals = [
        candidate(day)
        for day in (
            "2019-12-01",
            "2019-12-02",
            "2019-12-03",
            "2019-12-23",
            "2019-12-24",
            "2020-01-11",
            "2020-01-12",
        )
    ]
    c = contract_for("WA", "a" * 64, "b" * 64)
    names = research_feature_names(c)
    rows = [
        {
            **row,
            **{
                name: str(value)
                for name, value in zip(names[6:], (10, 20, 30, 600, 7, 7, 7, 7), strict=True)
            },
        }
        for row in originals
    ]
    write_csv(original / "forecast_candidates.csv", originals)
    write_csv(activity / "forecast_candidates_activity_lag1.csv", rows)
    write_json(
        activity / "metadata.json",
        {
            "candidates_sha256": digest(original / "forecast_candidates.csv"),
            "output_sha256": {
                "forecast_candidates_activity_lag1.csv": digest(
                    activity / "forecast_candidates_activity_lag1.csv"
                )
            },
        },
    )
    parameters = {"n_estimators": 3, "max_depth": 2, "min_samples_leaf": 1, "max_features": 1.0}
    write_json(
        reference / "protocol.json",
        {
            "horizon_days": 7,
            "lag_days": 1,
            "family": "RandomForest",
            "target": "delta",
            "seed": 42,
            "folds": [FOLD],
            "grid": [parameters],
            "original_features": {"W": list(names[:6])},
            "activity_means": list(names[6:10]),
            "activity_counts": list(names[10:]),
        },
    )
    selections, predictions = [], []
    for group in GROUPS:
        contract = contract_for(group, "a" * 64, "b" * 64)
        train = [row for row in rows if partition(row) == "train"]
        x = np.concatenate(
            [research_input_vector(contract, feature_values(row, contract)) for row in train]
        )
        model = make_research_pipeline(
            contract, RandomForestRegressor(**parameters, random_state=42, n_jobs=1)
        )
        model.fit(x, np.full(len(train), 0.5))
        selections.append(
            {"fold": 3, "group": group, "parameters": parameters, "validation_mae_kg": 0.0}
        )
        for row in rows:
            part = partition(row)
            if part not in ("validation", "evaluation"):
                continue
            value = (
                float(
                    model.predict(research_input_vector(contract, feature_values(row, contract)))[0]
                )
                + 70
            )
            predictions.append(
                {
                    "fold": "3",
                    "group": group,
                    "family": "RandomForest",
                    "partition": part,
                    **{
                        k: row[k]
                        for k in (
                            "participant",
                            "origin_date",
                            "target_date",
                            "target_first_available_assumed",
                            "latest_weight_kg",
                        )
                    },
                    "actual_weight_kg": row["target_weight_kg"],
                    "predicted_weight_kg": value,
                }
            )
    write_json(reference / "selection_before_evaluation.json", selections)
    write_csv(reference / "predictions.csv", predictions)
    write_json(reference / "independent_verification.json", {"status": "PASS"})
    write_json(
        reference / "run_metadata.json",
        {
            "versions": {
                name: version(name) for name in ("numpy", "scikit-learn", "scipy", "joblib")
            },
            "input_sha256": {
                str(path): digest(path)
                for path in (
                    original / "forecast_candidates.csv",
                    activity / "forecast_candidates_activity_lag1.csv",
                    activity / "metadata.json",
                )
            },
            "protocol_sha256": digest(reference / "protocol.json"),
            "selection_sha256": digest(reference / "selection_before_evaluation.json"),
        },
    )
    return original, activity, reference, tmp_path / "export"


def verifier():
    path = Path(__file__).resolve().parents[2] / "scripts" / "verify_pmdata_research_export.py"
    spec = importlib.util.spec_from_file_location("export_verifier_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.verify


def test_export_round_trip_and_separate_verification(bundle, monkeypatch):
    calls = []
    original_fit = RandomForestRegressor.fit

    def fit(self, x, y, *args, **kwargs):
        calls.append((len(x), self.n_estimators))
        return original_fit(self, x, y, *args, **kwargs)

    monkeypatch.setattr(RandomForestRegressor, "fit", fit)
    result = export_pmdata_artifacts(*bundle)
    assert calls == [(3, 3), (3, 3)]  # No grid search and no train+validation refit.
    assert result["partition_counts"] == {"train": 3, "validation": 2, "evaluation": 2}
    assert result["predictions_checked"] == 8
    assert result["maximum_reference_difference_kg"] == 0
    checked = verifier()(*bundle)
    assert checked["status"] == "PASS"
    assert checked["models_loaded"] == 2
    assert calls == [(3, 3), (3, 3)]  # Verification never trains.


def test_export_preserves_existing_output(bundle):
    output = bundle[-1]
    output.mkdir()
    (output / "keep.txt").write_text("keep")
    with pytest.raises(ValueError, match="not empty"):
        export_pmdata_artifacts(*bundle)
    assert (output / "keep.txt").read_text() == "keep"


def test_reference_runtime_mismatch_stops_before_output(bundle):
    path = bundle[2] / "run_metadata.json"
    metadata = read_json(path)
    metadata["versions"]["scikit-learn"] = "not_this_version"
    write_json(path, metadata)
    with pytest.raises(ValueError, match="runtime mismatch"):
        export_pmdata_artifacts(*bundle)
    assert not bundle[-1].exists()


def test_modified_selection_fails_hash_check(bundle):
    path = bundle[2] / "selection_before_evaluation.json"
    selected = read_json(path)
    selected[0]["parameters"]["n_estimators"] = 99
    write_json(path, selected)
    with pytest.raises(ValueError, match="selected parameters changed"):
        prepare_sources(*bundle[:3])


def test_reference_prediction_mismatch_does_not_publish_models(bundle):
    path = bundle[2] / "predictions.csv"
    rows = read_csv(path)
    rows[0]["predicted_weight_kg"] = "999"
    write_csv(path, rows)
    with pytest.raises(ValueError, match="Replay differs"):
        export_pmdata_artifacts(*bundle)
    assert not (bundle[-1] / "manifest.json").exists()
    assert not list(bundle[-1].glob("*.joblib"))


def test_verifier_rejects_changed_saved_prediction(bundle):
    export_pmdata_artifacts(*bundle)
    path = bundle[-1] / "predictions.csv"
    rows = read_csv(path)
    rows[0]["predicted_weight_kg"] = "999"
    write_csv(path, rows)
    # Update the file hash so arithmetic checks, not just fingerprints, must catch it.
    manifest_path = bundle[-1] / "manifest.json"
    manifest = read_json(manifest_path)
    manifest["files_sha256"][path.name] = digest(path)
    write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="prediction, reference"):
        verifier()(*bundle)
