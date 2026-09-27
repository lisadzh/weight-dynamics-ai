from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from fastapi import HTTPException

import weight_dynamics.api.dependencies as dependencies
from weight_dynamics.modeling import WeightForecastModelArtifact


@pytest.fixture(autouse=True)
def clear_artifact_cache():
    """Keep the process-level model cache isolated between tests."""

    dependencies._load_configured_weight_forecast_artifact.cache_clear()

    yield

    dependencies._load_configured_weight_forecast_artifact.cache_clear()


def test_artifact_dependency_reports_missing_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        dependencies,
        "settings",
        SimpleNamespace(model_artifact_path=None),
    )

    with pytest.raises(HTTPException) as error:
        dependencies.get_weight_forecast_artifact()

    assert error.value.status_code == 503
    assert error.value.detail == ("Weight forecast model is not configured.")


def test_artifact_dependency_loads_and_caches_configured_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "weight_forecast.joblib"
    expected_artifact = cast(
        WeightForecastModelArtifact,
        object(),
    )
    loaded_paths: list[Path] = []

    monkeypatch.setattr(
        dependencies,
        "settings",
        SimpleNamespace(
            model_artifact_path=artifact_path,
        ),
    )

    def fake_load(
        path: Path,
    ) -> WeightForecastModelArtifact:
        loaded_paths.append(path)

        return expected_artifact

    monkeypatch.setattr(
        dependencies,
        "load_weight_forecast_model_artifact",
        fake_load,
    )

    first_result = dependencies.get_weight_forecast_artifact()
    second_result = dependencies.get_weight_forecast_artifact()

    assert first_result is expected_artifact
    assert second_result is expected_artifact
    assert loaded_paths == [artifact_path]


def test_artifact_dependency_hides_loading_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "private-model-path.joblib"

    monkeypatch.setattr(
        dependencies,
        "settings",
        SimpleNamespace(
            model_artifact_path=artifact_path,
        ),
    )

    def fail_to_load(
        path: Path,
    ) -> WeightForecastModelArtifact:
        raise ValueError(
            f"Sensitive loader details for {path}",
        )

    monkeypatch.setattr(
        dependencies,
        "load_weight_forecast_model_artifact",
        fail_to_load,
    )

    with pytest.raises(HTTPException) as error:
        dependencies.get_weight_forecast_artifact()

    assert error.value.status_code == 503
    assert error.value.detail == ("Weight forecast model is unavailable.")
    assert str(artifact_path) not in str(error.value.detail)
