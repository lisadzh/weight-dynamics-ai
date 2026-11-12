from collections.abc import Iterator
from contextlib import contextmanager
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from weight_dynamics.db.models import User
from weight_dynamics.db.models.support_settings import SupportSettings


class SupportAccountUnavailableError(ValueError):
    pass


class SupportSettingsRepository:
    def __init__(self, session: Session):
        self.session = session

    def get(self, user_id: UUID) -> SupportSettings | None:
        return self.session.scalar(
            select(SupportSettings)
            .where(SupportSettings.user_id == user_id)
            .execution_options(populate_existing=True)
        )

    @contextmanager
    def transaction(self, user_id: UUID) -> Iterator[SupportSettings]:
        """Serialize state mutations, including first creation, on the existing user row."""
        try:
            owner = self.session.scalar(select(User.id).where(User.id == user_id).with_for_update())
            if owner is None:
                raise SupportAccountUnavailableError
            row = self.get(user_id)
            if row is None:
                row = SupportSettings(
                    user_id=user_id,
                    enabled=False,
                    hidden_tip_ids=[],
                    revision=0,
                    last_shown_at=None,
                    last_tip_id=None,
                    last_offer_id=None,
                )
                self.session.add(row)
                self.session.flush()
            yield row
            self.session.commit()
        except Exception:
            self.session.rollback()
            raise
