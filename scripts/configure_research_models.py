"""Persist validated W/WA paths in an existing ignored .env; never print its contents."""

import io
import json
import os
import re
import stat
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from tempfile import mkstemp

from dotenv.parser import parse_stream

MODEL_KEYS = (
    "WEIGHT_AI_RESEARCH_MODEL_ARTIFACT_PATH",
    "WEIGHT_AI_RESEARCH_ACTIVITY_MODEL_ARTIFACT_PATH",
)


def render_model_settings(content: str, paths: Mapping[str, Path]) -> str:
    """Replace only the two logical model assignments; preserve unrelated bindings."""
    if set(paths) != set(MODEL_KEYS):
        raise ValueError("Exactly the two research model settings are required.")
    newline = "\r\n" if "\r\n" in content else "\n"
    seen = set()
    rendered = []
    for binding in parse_stream(io.StringIO(content)):
        if binding.error:
            raise ValueError(f"Cannot parse .env near line {binding.original.line}.")
        key = binding.key.upper() if binding.key else None
        original = binding.original.string
        if key not in paths:
            rendered.append(original)
            continue
        if key in seen:
            raise ValueError(f"Duplicate research model setting: {key}.")
        seen.add(key)
        leading = re.match(r"\s*", original).group()
        ending = "\r\n" if original.endswith("\r\n") else "\n" if original.endswith("\n") else ""
        value = paths[key].as_posix()
        # Dotenv interpolates dollar expressions even inside quoted values.
        if any(char in value for char in ("$", "\n", "\r", "\x00")):
            raise ValueError("A model path contains unsupported dotenv characters.")
        rendered.append(f"{leading}{key}={json.dumps(value, ensure_ascii=False)}{ending}")
    result = "".join(rendered)
    for key in MODEL_KEYS:
        if key not in seen:
            if result and not result.endswith(("\n", "\r")):
                result += newline
            value = paths[key].as_posix()
            if any(char in value for char in ("$", "\n", "\r", "\x00")):
                raise ValueError("A model path contains unsupported dotenv characters.")
            result += f"{key}={json.dumps(value, ensure_ascii=False)}{newline}"
    return result


def publish_settings(
    env_path: Path,
    original: bytes,
    updated: bytes,
    validate_candidate: Callable[[Path], None],
) -> bool:
    """Validate a temporary candidate, then atomically publish if the source is unchanged."""
    if env_path.is_symlink() or not env_path.is_file():
        raise ValueError("An existing regular .env file is required.")
    descriptor, name = mkstemp(prefix=".env.models.", dir=env_path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(updated)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, stat.S_IMODE(env_path.stat().st_mode))
        validate_candidate(temporary)
        if env_path.read_bytes() != original:
            raise ValueError(".env changed during configuration; retry without editing it.")
        if updated == original:
            return False
        os.replace(temporary, env_path)
        return True
    finally:
        temporary.unlink(missing_ok=True)


def validate_artifacts(paths: Mapping[str, Path]) -> None:
    from weight_dynamics.modeling.research_artifact import load_research_artifact
    from weight_dynamics.services.research_activity_forecast import validate_serving_activity_model
    from weight_dynamics.services.research_weight_forecast import validate_serving_research_model

    weight = load_research_artifact(paths[MODEL_KEYS[0]])
    activity = load_research_artifact(paths[MODEL_KEYS[1]])
    validate_serving_research_model(weight)
    validate_serving_activity_model(activity)
    if (
        weight.contract.horizon_days != 7
        or activity.contract.horizon_days != 7
        or activity.contract.activity_lag_days != 1
    ):
        raise ValueError("This setup expects the seven-day v13 models and activity lag one.")


def check_candidate(candidate: Path, paths: Mapping[str, Path]) -> None:
    from weight_dynamics.core.config import Settings

    # This process is a CLI child. Shell-level overrides must not mask the .env check.
    overrides = {key: value for key, value in os.environ.items() if key.upper() in MODEL_KEYS}
    try:
        for key in overrides:
            os.environ.pop(key, None)
        settings = Settings(_env_file=candidate)
        actual = (
            settings.research_model_artifact_path,
            settings.research_activity_model_artifact_path,
        )
        if any(path is None for path in actual):
            raise ValueError("The candidate does not contain both model settings.")
        if tuple(path.resolve() for path in actual) != tuple(paths[key] for key in MODEL_KEYS):
            raise ValueError("Model settings do not resolve to the validated artifacts.")
    finally:
        os.environ.update(overrides)


def configure(project_root: Path) -> bool:
    root = project_root.resolve()
    env = root / ".env"
    if env.is_symlink() or not env.is_file():
        raise ValueError("An existing regular project .env file is required.")
    ignored = subprocess.run(
        ["git", "check-ignore", "--quiet", "--", ".env"],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if ignored.returncode != 0:
        raise ValueError(".env must be untracked and ignored by Git before configuration.")
    base = root / "reports" / "generated" / "pmdata" / "artifact_export_v13"
    paths = {
        key: (base / filename).resolve(strict=True)
        for key, filename in zip(MODEL_KEYS, ("W.joblib", "WA.joblib"), strict=True)
    }
    validate_artifacts(paths)
    original = env.read_bytes()
    has_bom = original.startswith(b"\xef\xbb\xbf")
    content = original.decode("utf-8-sig")
    text = render_model_settings(content, paths)
    updated = (b"\xef\xbb\xbf" if has_bom else b"") + text.encode("utf-8")
    return publish_settings(
        env, original, updated, lambda candidate: check_candidate(candidate, paths)
    )


def main() -> int:
    try:
        changed = configure(Path(__file__).resolve().parents[1])
    except Exception:
        # Exception text/tracebacks can contain validated settings, including secrets.
        print(
            "FAILED: .env was not updated. Check the existing .env, Git ignore and trusted v13 models."
        )
        return 1
    print(
        "Research model paths saved in .env."
        if changed
        else "Research model paths already configured."
    )
    print("Validated: W / 7 days; WA / 7 days / lag 1.")
    print("Restart the API from the project root. No model-path shell variables are required.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
