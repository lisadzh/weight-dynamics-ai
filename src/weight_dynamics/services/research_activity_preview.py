from datetime import datetime
from uuid import UUID

from sqlalchemy.orm import Session

from weight_dynamics.data_preparation.application_research_activity import (
    ActivitySourceKind,
    ApplicationResearchActivityResult,
    build_application_research_activity_features,
)
from weight_dynamics.repositories.activity_import import ActivityImportRepository


class ResearchActivityPreviewService:
    def __init__(self, session: Session) -> None:
        self._activity = ActivityImportRepository(session)

    def preview(
        self,
        user_id: UUID,
        *,
        cutoff: datetime,
        timezone_name: str,
        source_kind: ActivitySourceKind,
        source_name: str,
        lag_days: int,
    ) -> ApplicationResearchActivityResult:
        snapshots = self._activity.feature_snapshots(
            user_id,
            cutoff=cutoff,
            timezone_name=timezone_name,
            source_kind=source_kind,
            source_name=source_name,
            lag_days=lag_days,
        )
        return build_application_research_activity_features(
            snapshots,
            user_id=user_id,
            cutoff=cutoff,
            timezone_name=timezone_name,
            source_kind=source_kind,
            source_name=source_name,
            lag_days=lag_days,
        )
