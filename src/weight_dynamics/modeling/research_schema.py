"""Explicit numeric PMData schema; incompatible with application_daily_v1."""

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from weight_dynamics.data_preparation.research_activity_features import (
    RESEARCH_ACTIVITY_FEATURE_NAMES,
)
from weight_dynamics.data_preparation.research_weight_features import RESEARCH_WEIGHT_FEATURE_NAMES


@dataclass(frozen=True, slots=True)
class ResearchForecastContract:
    """Builder declarations; these do not certify data or predictive accuracy."""

    source_kind: Literal["synthetic", "pmdata"]
    source_name: str
    source_sha256: str
    protocol_sha256: str
    horizon_days: int
    feature_group: Literal["W", "WV", "WC", "WA"]
    activity_lag_days: int
    target_definition: Literal["absolute_weight_kg", "weight_change_from_latest_kg"]
    training_labels_available_before: datetime
    schema: str = "pmdata_numeric_v1"
    preprocessing_recipe: str = "pmdata_numeric_branches_v1"
    training_daily_weight_policy: str = "pmdata_reports_v1"
    weight_window_days: int = 14
    minimum_weight_days: int = 5
    maximum_weight_age_days: int = 7
    activity_window_days: int = 7
    minimum_activity_days: int = 5


def validate_research_contract(contract: ResearchForecastContract) -> None:
    if not isinstance(contract, ResearchForecastContract):
        raise TypeError("Expected a ResearchForecastContract.")
    if contract.schema != "pmdata_numeric_v1":
        raise ValueError("Unsupported research schema.")
    if contract.preprocessing_recipe != "pmdata_numeric_branches_v1":
        raise ValueError("Unsupported research preprocessing recipe.")
    if contract.training_daily_weight_policy != "pmdata_reports_v1":
        raise ValueError("Unsupported training daily weight policy.")
    if contract.source_kind not in ("synthetic", "pmdata"):
        raise ValueError("Unsupported research source kind.")
    if (
        not isinstance(contract.source_name, str)
        or not 1 <= len(contract.source_name.strip()) <= 120
    ):
        raise ValueError("A source name of 1..120 characters is required.")
    for name in ("source_sha256", "protocol_sha256"):
        value = getattr(contract, name)
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    if type(contract.horizon_days) is not int or contract.horizon_days not in (7, 14):
        raise ValueError("One artifact supports exactly one trained horizon: 7 or 14 days.")
    if contract.feature_group not in ("W", "WV", "WC", "WA"):
        raise ValueError(
            "Unsupported numeric feature group; profile groups require another schema."
        )
    expected_lags = (0,) if contract.feature_group == "W" else (1, 2)
    if (
        type(contract.activity_lag_days) is not int
        or contract.activity_lag_days not in expected_lags
    ):
        raise ValueError("Activity lag does not match the feature group.")
    if contract.target_definition not in ("absolute_weight_kg", "weight_change_from_latest_kg"):
        raise ValueError("Unsupported target definition.")
    value = contract.training_labels_available_before
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("Training label availability boundary must be timezone-aware.")
    for name, expected in (
        ("weight_window_days", 14),
        ("minimum_weight_days", 5),
        ("maximum_weight_age_days", 7),
        ("activity_window_days", 7),
        ("minimum_activity_days", 5),
    ):
        if type(getattr(contract, name)) is not int or getattr(contract, name) != expected:
            raise ValueError(f"{name} differs from the supported research policy.")


def research_feature_names(contract: ResearchForecastContract) -> tuple[str, ...]:
    """Ablation order is W + all means + all counts, not interleaved A order."""
    validate_research_contract(contract)
    means = RESEARCH_ACTIVITY_FEATURE_NAMES[::2]
    counts = RESEARCH_ACTIVITY_FEATURE_NAMES[1::2]
    extra = {"W": (), "WV": means, "WC": counts, "WA": means + counts}[contract.feature_group]
    return RESEARCH_WEIGHT_FEATURE_NAMES + extra
