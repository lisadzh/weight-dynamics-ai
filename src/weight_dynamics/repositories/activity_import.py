from datetime import datetime
from uuid import UUID

from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from weight_dynamics.data_preparation.application_research_activity import (
    ActivitySourceKind,
    ApplicationActivitySnapshot,
    activity_window,
)
from weight_dynamics.data_preparation.research_activity_features import RESEARCH_ACTIVITY_METRICS
from weight_dynamics.db.models.activity_import import ActivityImport, ActivityImportDay


class ActivityImportRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def feature_snapshots(
        self,
        user_id: UUID,
        *,
        cutoff: datetime,
        timezone_name: str,
        source_kind: ActivitySourceKind,
        source_name: str,
        lag_days: int,
    ) -> tuple[ApplicationActivitySnapshot, ...]:
        first, last = activity_window(cutoff=cutoff, timezone_name=timezone_name, lag_days=lag_days)
        rows = self._session.execute(
            select(ActivityImport, ActivityImportDay)
            .join(
                ActivityImportDay,
                and_(
                    ActivityImportDay.import_id == ActivityImport.id,
                    ActivityImportDay.user_id == ActivityImport.user_id,
                ),
            )
            .where(
                ActivityImport.user_id == user_id,
                ActivityImportDay.user_id == user_id,
                ActivityImport.source_kind == source_kind,
                ActivityImport.source_name == source_name,
                ActivityImport.timezone_name == timezone_name,
                ActivityImport.received_at <= cutoff,
                ActivityImportDay.declared_available_at <= cutoff,
                ActivityImportDay.observation_date.between(first, last),
            )
            .order_by(ActivityImportDay.observation_date)
        ).all()
        return tuple(
            ApplicationActivitySnapshot(
                batch.id,
                batch.user_id,
                day.observation_date,
                day.declared_available_at,
                batch.received_at,
                batch.timezone_name,
                batch.source_kind,
                batch.source_name,
                batch.availability_basis,
                tuple(getattr(day, metric) for metric in RESEARCH_ACTIVITY_METRICS),
            )
            for batch, day in rows
        )
