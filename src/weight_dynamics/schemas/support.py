from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictBool, model_validator

TipID = Literal[
    "start_history", "refresh_history", "build_history", "activity_gaps", "read_forecast"
]


class SupportPreferencesResponse(BaseModel):
    enabled: bool
    hidden_tip_ids: list[str]
    revision: int
    last_shown_at: AwareDatetime | None


class SupportPreferencesUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: int = Field(strict=True, ge=0, le=2147483647)
    enabled: StrictBool | None = None
    reset_hidden: StrictBool = False

    @model_validator(mode="after")
    def require_change(self):
        if self.enabled is None and not self.reset_hidden:
            raise ValueError("Select a preference change.")
        return self


class SupportHideRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tip_id: TipID
    revision: int = Field(strict=True, ge=0, le=2147483647)


class SupportViewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    offer_token: str = Field(min_length=1, max_length=4096)


class SupportEvidenceResponse(BaseModel):
    id: str
    title: str
    year: int
    url: str
    evidence_role: Literal["design_rationale", "efficacy_limitation"]


class SupportTipResponse(BaseModel):
    id: TipID
    title: str
    body: str
    action_label: str
    action_section: Literal["weight", "forecast"]
    why: str
    evidence_role: Literal["design_rationale_only"] = "design_rationale_only"
    evidence: list[SupportEvidenceResponse]


class SupportCardResponse(BaseModel):
    policy_version: Literal["support_rules_v1"] = "support_rules_v1"
    generated_at: AwareDatetime
    preferences: SupportPreferencesResponse
    status: Literal["available", "disabled", "cooldown", "hidden"]
    tip: SupportTipResponse | None = None
    offer_token: str | None = None
    expires_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def consistent_offer(self):
        complete = (
            self.tip is not None and self.offer_token is not None and self.expires_at is not None
        )
        if self.status == "available":
            if not complete or not self.preferences.enabled:
                raise ValueError(
                    "Available support needs an enabled preference and complete offer."
                )
        elif any(value is not None for value in (self.tip, self.offer_token, self.expires_at)):
            raise ValueError("Suppressed support cannot contain a card.")
        return self


class SupportViewResponse(BaseModel):
    recorded: bool
    already_recorded: bool
    shown_at: AwareDatetime
