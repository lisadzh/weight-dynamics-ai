from datetime import UTC, datetime, timedelta
from uuid import uuid4

import jwt
import pytest

from weight_dynamics.core.security import (
    TokenValidationError,
    create_access_token,
    decode_access_token,
)
from weight_dynamics.services import support_tokens as module

NOW = datetime(2026, 11, 11, 12, tzinfo=UTC)


def offer(user, **kwargs):
    return module.create_support_offer(user, "start_history", "a" * 64, 1, now=NOW, **kwargs)[0]


def test_roundtrip_is_owner_bound_and_domain_separated_from_authentication():
    owner = uuid4()
    token = offer(owner, source_name="watch", source_kind="wearable_export")
    decoded = module.decode_support_offer(token, owner, now=NOW)
    assert decoded.tip_id == "start_history" and decoded.source_name == "watch"
    with pytest.raises(module.InvalidSupportOfferError):
        module.decode_support_offer(token, uuid4(), now=NOW)
    with pytest.raises(TokenValidationError):
        decode_access_token(token)
    with pytest.raises(module.InvalidSupportOfferError):
        module.decode_support_offer(create_access_token(owner), owner, now=NOW)


@pytest.mark.parametrize("offset", [-1, 300, 301])
def test_strict_time_bounds(offset):
    user = uuid4()
    with pytest.raises(module.InvalidSupportOfferError):
        module.decode_support_offer(offer(user), user, now=NOW + timedelta(seconds=offset))


def test_offer_is_accepted_immediately_before_expiry_and_signature_tampering_fails():
    user = uuid4()
    token = offer(user)
    assert module.decode_support_offer(token, user, now=NOW + timedelta(seconds=299.999))
    parts = token.split(".")
    parts[1] = ("a" if parts[1][0] != "a" else "b") + parts[1][1:]
    with pytest.raises(module.InvalidSupportOfferError):
        module.decode_support_offer(".".join(parts), user, now=NOW)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("rev", True),
        ("rev", -1),
        ("iat", "123"),
        ("exp", int(NOW.timestamp()) + 301),
        ("policy", "other"),
        ("ctx", "invalid"),
        ("tip", "other"),
        ("jti", "invalid"),
        ("type", "access"),
        ("aud", "other"),
        ("source", "watch"),
        ("kind", "manual"),
    ],
)
def test_malformed_even_correctly_signed_claims_are_rejected(key, value):
    user = uuid4()
    payload = jwt.decode(offer(user), options={"verify_signature": False})
    payload[key] = value
    token = jwt.encode(payload, module._key(), algorithm="HS256")
    with pytest.raises(module.InvalidSupportOfferError):
        module.decode_support_offer(token, user, now=NOW)
