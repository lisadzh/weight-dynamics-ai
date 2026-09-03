from typing import Literal

from pydantic import BaseModel, Field, PositiveInt


class TokenResponse(BaseModel):
    """JWT access token returned after successful login."""

    access_token: str = Field(min_length=1)
    token_type: Literal["bearer"] = "bearer"
    expires_in: PositiveInt
