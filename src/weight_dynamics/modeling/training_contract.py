"""Declared training scope for the current application feature schema.

This metadata records a builder's declaration; it does not certify the dataset
or establish accuracy. Legacy artifacts have no contract and cannot serve API
forecasts until rebuilt from their training source with an explicit contract.
"""

import re
from dataclasses import dataclass
from typing import Literal


class WeightForecastContractRequiredError(ValueError):
    """The configured artifact has no declared training contract."""


class UnsupportedWeightForecastHorizonError(ValueError):
    """The requested horizon is outside the artifact's declared training scope."""

    def __init__(self, requested: int, supported: tuple[int, ...]) -> None:
        self.requested_horizon_days = requested
        self.supported_horizon_days = supported
        super().__init__(f"Forecast horizon {requested} is not supported by this artifact.")


@dataclass(frozen=True, slots=True)
class WeightForecastTrainingContract:
    """Provenance and scope of one fitted absolute-weight application model."""

    source_kind: Literal["synthetic", "research"]
    source_name: str
    source_sha256: str
    supported_horizon_days: tuple[int, ...]
    minimum_weight_days: int = 1
    contract_version: int = 1
    feature_schema: Literal["application_daily_v1"] = "application_daily_v1"
    target_definition: Literal["absolute_weight_kg"] = "absolute_weight_kg"


def validate_weight_forecast_training_contract(contract: WeightForecastTrainingContract) -> None:
    """Reject unsupported semantics instead of silently treating delta as kg."""

    if not isinstance(contract, WeightForecastTrainingContract):
        raise TypeError("training_contract must be a WeightForecastTrainingContract")
    if type(contract.contract_version) is not int or contract.contract_version != 1:
        raise ValueError("unsupported training contract version")
    if contract.source_kind not in ("synthetic", "research"):
        raise ValueError("source_kind must be synthetic or research")
    if (
        not isinstance(contract.source_name, str)
        or not contract.source_name.strip()
        or len(contract.source_name) > 120
    ):
        raise ValueError("source_name must contain 1..120 characters")
    if (
        not isinstance(contract.source_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", contract.source_sha256) is None
    ):
        raise ValueError("source_sha256 must be a lowercase SHA-256 fingerprint")
    horizons = contract.supported_horizon_days
    if not isinstance(horizons, tuple) or not horizons:
        raise ValueError("supported_horizon_days must be a nonempty tuple")
    if any(type(value) is not int or not 1 <= value <= 365 for value in horizons):
        raise ValueError("supported horizons must be integers in 1..365")
    if horizons != tuple(sorted(set(horizons))):
        raise ValueError("supported horizons must be unique and sorted")
    if type(contract.minimum_weight_days) is not int or contract.minimum_weight_days < 1:
        raise ValueError("minimum_weight_days must be a positive integer")
    if contract.feature_schema != "application_daily_v1":
        raise ValueError("unsupported application feature schema")
    if contract.target_definition != "absolute_weight_kg":
        raise ValueError("current application models must predict absolute_weight_kg")


def require_weight_forecast_training_contract(artifact) -> WeightForecastTrainingContract:
    """Require explicit metadata for serving; never infer it from a legacy file."""

    contract = getattr(artifact, "training_contract", None)
    if contract is None:
        raise WeightForecastContractRequiredError("Rebuild the model with a training contract.")
    validate_weight_forecast_training_contract(contract)
    return contract


def validate_weight_forecast_horizon(
    contract: WeightForecastTrainingContract, horizon_days: int
) -> None:
    validate_weight_forecast_training_contract(contract)
    if type(horizon_days) is not int or horizon_days not in contract.supported_horizon_days:
        raise UnsupportedWeightForecastHorizonError(horizon_days, contract.supported_horizon_days)
