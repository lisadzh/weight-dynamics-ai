"""Short-lived signed view offers, domain-separated from access-token signing."""

import hashlib
import hmac
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import jwt
from jwt.exceptions import InvalidTokenError

from weight_dynamics.core.config import get_settings
from weight_dynamics.services.support_policy import POLICY_VERSION, TIPS, require_aware

OFFER_TTL = timedelta(minutes=5)
AUDIENCE = "weight-ai-support-view"
ISSUER = "weight-ai-support"
TIP_IDS = frozenset(tip.id for tip in TIPS)


class InvalidSupportOfferError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class SupportOfferClaims:
    offer_id: UUID
    tip_id: str
    context_hash: str
    revision: int
    source_name: str | None
    source_kind: str | None


def _key() -> bytes:
    secret = get_settings().jwt_secret_key.get_secret_value().encode()
    return hmac.new(secret, b"weight-ai-support-offer-v1", hashlib.sha256).digest()


def create_support_offer(
    user_id: UUID,
    tip_id: str,
    context_hash: str,
    revision: int,
    *,
    now: datetime,
    source_name: str | None = None,
    source_kind: str | None = None,
) -> tuple[str, datetime]:
    require_aware(now)
    issued = int(now.astimezone(UTC).timestamp())
    expires = issued + int(OFFER_TTL.total_seconds())
    payload = {
        "sub": str(user_id),
        "type": "support_view_offer",
        "jti": str(uuid4()),
        "tip": tip_id,
        "ctx": context_hash,
        "rev": revision,
        "policy": POLICY_VERSION,
        "iat": issued,
        "exp": expires,
        "aud": AUDIENCE,
        "iss": ISSUER,
        "source": source_name,
        "kind": source_kind,
    }
    return jwt.encode(payload, _key(), algorithm="HS256"), datetime.fromtimestamp(expires, UTC)


def decode_support_offer(token: str, user_id: UUID, *, now: datetime) -> SupportOfferClaims:
    require_aware(now)
    if not isinstance(token, str) or not 1 <= len(token) <= 4096:
        raise InvalidSupportOfferError
    try:
        payload = jwt.decode(
            token,
            _key(),
            algorithms=["HS256"],
            audience=AUDIENCE,
            issuer=ISSUER,
            options={
                "require": [
                    "sub",
                    "type",
                    "jti",
                    "tip",
                    "ctx",
                    "rev",
                    "policy",
                    "iat",
                    "exp",
                    "aud",
                    "iss",
                ],
                # Signature/audience/issuer remain verified. Use the service's one
                # supplied clock for strict time checks below, also in frozen tests.
                "verify_exp": False,
                "verify_iat": False,
                "verify_nbf": True,
            },
        )
        issued, expires, revision = payload["iat"], payload["exp"], payload["rev"]
        if (
            payload["sub"] != str(user_id)
            or payload["type"] != "support_view_offer"
            or payload["policy"] != POLICY_VERSION
            or payload["tip"] not in TIP_IDS
            or any(type(value) is not int for value in (issued, expires, revision))
            or revision < 0
            or expires - issued != int(OFFER_TTL.total_seconds())
            or not issued <= now.astimezone(UTC).timestamp() < expires
            or not isinstance(payload["ctx"], str)
            or re.fullmatch(r"[a-f0-9]{64}", payload["ctx"]) is None
        ):
            raise InvalidSupportOfferError
        source, kind = payload.get("source"), payload.get("kind")
        if source is None:
            if kind is not None:
                raise InvalidSupportOfferError
        elif (
            not isinstance(source, str)
            or not 1 <= len(source) <= 120
            or not source.strip()
            or kind not in ("wearable_export", "synthetic_demo")
        ):
            raise InvalidSupportOfferError
        return SupportOfferClaims(
            UUID(payload["jti"]), payload["tip"], payload["ctx"], revision, source, kind
        )
    except (InvalidTokenError, KeyError, TypeError, ValueError) as exc:
        raise InvalidSupportOfferError from exc
