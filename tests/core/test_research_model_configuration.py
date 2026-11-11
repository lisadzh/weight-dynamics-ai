import importlib.util
from pathlib import Path

import pytest
from dotenv import dotenv_values

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "configure_research_models.py"
spec = importlib.util.spec_from_file_location("research_model_configuration", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def paths(tmp_path):
    return {
        module.MODEL_KEYS[0]: (tmp_path / "моделі #1" / "W.joblib").resolve(),
        module.MODEL_KEYS[1]: (tmp_path / "моделі #1" / "WA.joblib").resolve(),
    }


def test_unrelated_secrets_comments_and_unicode_are_unchanged(paths):
    original = (
        "# локальні налаштування\r\n"
        "WEIGHT_AI_JWT_SECRET_KEY='private-canary-value' # keep\r\n"
        "WEIGHT_AI_DATABASE_URL='postgresql://private-example'\r\n"
        "\r\nOTHER='line one\nWEIGHT_AI_RESEARCH_MODEL_ARTIFACT_PATH=inside-value\nline three'\r\n"
    )
    updated = module.render_model_settings(original, paths)
    assert updated.startswith(original)
    assert updated.count("private-canary-value") == 1
    assert "'line one\nWEIGHT_AI_RESEARCH_MODEL_ARTIFACT_PATH=inside-value\nline three'" in updated
    values = dotenv_values(stream=__import__("io").StringIO(updated), interpolate=False)
    for key, path in paths.items():
        assert values[key] == path.as_posix()
    assert module.render_model_settings(updated, paths) == updated


def test_existing_target_values_are_replaced_without_touching_other_bindings(paths):
    key = module.MODEL_KEYS[0]
    content = f"# keep\n\n  export {key.lower()} = 'old-path' # old model\nKEEP=unchanged"
    updated = module.render_model_settings(content, paths)
    assert updated.startswith("# keep\n\n  " + key + "=")
    assert "KEEP=unchanged\n" in updated
    assert "old-path" not in updated
    assert module.render_model_settings(updated, paths) == updated


@pytest.mark.parametrize("original", ("", "KEEP=value", "KEEP=value\n", "KEEP=value\r\n"))
def test_append_has_valid_line_boundaries_and_is_idempotent(paths, original):
    updated = module.render_model_settings(original, paths)
    assert updated.startswith(original)
    assert module.render_model_settings(updated, paths) == updated
    values = dotenv_values(stream=__import__("io").StringIO(updated), interpolate=False)
    assert values[module.MODEL_KEYS[0]] == paths[module.MODEL_KEYS[0]].as_posix()


def test_duplicate_keys_are_rejected_including_case_variants(paths):
    key = module.MODEL_KEYS[0]
    with pytest.raises(ValueError, match="Duplicate"):
        module.render_model_settings(f"{key}=one\n{key.lower()}=two\n", paths)


def test_bad_dotenv_and_interpolated_path_are_rejected(paths):
    with pytest.raises(ValueError, match="Cannot parse"):
        module.render_model_settings('KEEP="unfinished', paths)
    bad = dict(paths)
    bad[module.MODEL_KEYS[0]] = Path("/a/${somewhere}/W.joblib")
    with pytest.raises(ValueError, match="unsupported dotenv"):
        module.render_model_settings("", bad)


def test_candidate_validation_failure_leaves_original_and_removes_temporary(tmp_path):
    env = tmp_path / ".env"
    original = b"SECRET=private-canary\n"
    env.write_bytes(original)

    def reject(_path):
        raise ValueError("Rejected test candidate.")

    with pytest.raises(ValueError):
        module.publish_settings(env, original, original + b"NEW=value\n", reject)
    assert env.read_bytes() == original
    assert not list(tmp_path.glob(".env.models.*"))


def test_concurrent_file_edit_is_preserved(tmp_path):
    env = tmp_path / ".env"
    original = b"KEEP=first\n"
    env.write_bytes(original)

    def edit_original(_candidate):
        env.write_bytes(b"KEEP=changed-by-editor\n")

    with pytest.raises(ValueError, match="changed during"):
        module.publish_settings(env, original, b"KEEP=candidate\n", edit_original)
    assert env.read_bytes() == b"KEEP=changed-by-editor\n"


def test_publish_validates_the_new_settings_without_shell_model_overrides(
    tmp_path, paths, monkeypatch
):
    env = tmp_path / ".env"
    original = b"WEIGHT_AI_JWT_SECRET_KEY=private-canary\n"
    env.write_bytes(original)
    monkeypatch.setenv(module.MODEL_KEYS[0], "wrong-shell-path")
    monkeypatch.setenv(module.MODEL_KEYS[1], "another-wrong-shell-path")
    updated = module.render_model_settings(original.decode(), paths).encode()

    def validate(candidate):
        module.check_candidate(candidate, paths)

    assert module.publish_settings(env, original, updated, validate)
    assert env.read_bytes() == updated
    assert not module.publish_settings(env, updated, updated, validate)
    assert __import__("os").environ[module.MODEL_KEYS[0]] == "wrong-shell-path"
    assert not list(tmp_path.glob(".env.models.*"))


def test_cli_failure_does_not_print_exception_values(monkeypatch, capsys):
    def fail(_root):
        raise ValueError("secret-must-not-be-printed")

    monkeypatch.setattr(module, "configure", fail)
    assert module.main() == 1
    output = capsys.readouterr()
    assert "secret-must-not-be-printed" not in output.out + output.err
    assert "FAILED" in output.out


def test_complete_configuration_validates_real_toy_artifacts_and_git_ignore(tmp_path):
    """Exercise configuration with synthetic artifacts in an isolated temporary Git repo."""
    import subprocess
    from datetime import UTC, datetime

    import numpy as np
    from sklearn.linear_model import Ridge

    from weight_dynamics.modeling.research_artifact import (
        build_research_artifact,
        make_research_pipeline,
        save_research_artifact,
    )
    from weight_dynamics.modeling.research_schema import ResearchForecastContract

    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True, capture_output=True)
    (tmp_path / ".gitignore").write_text(".env\n.env.*\n", encoding="utf-8")
    env = tmp_path / ".env"
    original = b"WEIGHT_AI_JWT_SECRET_KEY=private-canary-value\n"
    env.write_bytes(original)
    folder = tmp_path / "reports" / "generated" / "pmdata" / "artifact_export_v13"
    for group in ("W", "WA"):
        contract = ResearchForecastContract(
            "pmdata",
            f"synthetic_configuration_test_{group}",
            "a" * 64,
            "b" * 64,
            7,
            group,
            0 if group == "W" else 1,
            "weight_change_from_latest_kg",
            datetime(2019, 12, 21, tzinfo=UTC),
        )
        x = np.asarray(
            [
                [70 + i, 0, 5, 71 + i, 1, -0.2]
                + ([20 + i, 15 + i, 0, 600 - i, 7, 7, 7, 7] if group == "WA" else [])
                for i in range(8)
            ],
            dtype=float,
        )
        pipe = make_research_pipeline(contract, Ridge()).fit(x, np.arange(8) / 100)
        artifact = build_research_artifact(contract, pipe, training_rows=8)
        save_research_artifact(artifact, folder / f"{group}.joblib")

    assert module.configure(tmp_path) is True
    configured = env.read_bytes()
    assert configured.startswith(original)
    assert module.configure(tmp_path) is False
    assert env.read_bytes() == configured
    assert not list(tmp_path.glob(".env.models.*"))
    # If the file ceases to be ignored, the operation must stop before rewriting it.
    (tmp_path / ".gitignore").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="ignored"):
        module.configure(tmp_path)
    assert env.read_bytes() == configured
