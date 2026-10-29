"""Read a canonical single-source daily-activity CSV and preview research features."""

import csv
import hashlib
import io
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

from weight_dynamics.data_preparation.research_activity_features import (
    RESEARCH_ACTIVITY_FEATURE_NAMES,
    RESEARCH_ACTIVITY_METRICS,
    ResearchActivityDay,
    build_research_activity_features,
)

ACTIVITY_CSV_FIELDS = (
    "date",
    *RESEARCH_ACTIVITY_METRICS,
    "available_at",
    "source_kind",
    "source_name",
    "availability_basis",
)


@dataclass(frozen=True, slots=True)
class ActivityCSV:
    subject_id: str
    timezone_name: str
    source_kind: str
    source_name: str
    availability_basis: str
    source_sha256: str
    source_rows: int
    days: tuple[ResearchActivityDay, ...]


def read_activity_csv(path: Path, *, subject_id: str, timezone_name: str) -> ActivityCSV:
    """Validate an explicitly labelled file; no DB writes or zero filling.

    Source/availability labels are declarations, not proof of a real device.
    The future authenticated import must set owner and receipt time itself.
    """
    if not isinstance(subject_id, str) or not subject_id.strip():
        raise ValueError("A nonempty subject ID is required.")
    zone = ZoneInfo(timezone_name)
    with Path(path).open("rb") as stream:
        content = stream.read(2 * 1024 * 1024 + 1)
    if len(content) > 2 * 1024 * 1024:
        raise ValueError("Activity CSV exceeds the 2 MiB preview limit.")
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    fields = reader.fieldnames or []
    if len(fields) != len(set(fields)) or set(fields) != set(ACTIVITY_CSV_FIELDS):
        raise ValueError("CSV must contain exactly the documented daily-activity columns.")
    days, seen, identity = [], set(), None
    count = 0
    for line, row in enumerate(reader, 2):
        count += 1
        if count > 4000:
            raise ValueError("Activity CSV exceeds the 4000-row preview limit.")
        try:
            if None in row or any(v is None for v in row.values()):
                raise ValueError("Malformed CSV row.")
            day = date.fromisoformat(row["date"])
            if day in seen:
                raise ValueError("Duplicate daily date, even if values agree.")
            seen.add(day)
            available = datetime.fromisoformat(row["available_at"])
            if available.utcoffset() is None:
                raise ValueError("available_at must include a timezone offset.")
            if available.astimezone(UTC) < datetime.combine(day, time.max, zone).astimezone(UTC):
                raise ValueError("Full-day data cannot be declared available before that day ends.")
            source = row["source_kind"], row["source_name"], row["availability_basis"]
            if source[0] not in ("wearable_export", "synthetic_demo"):
                raise ValueError("source_kind must be wearable_export or synthetic_demo.")
            if not source[1].strip() or len(source[1]) > 120:
                raise ValueError("source_name must contain 1..120 characters.")
            allowed = (
                ("synthetic",) if source[0] == "synthetic_demo" else ("recorded", "import_receipt")
            )
            if source[2] not in allowed:
                raise ValueError("availability_basis does not match source_kind.")
            if identity is not None and source != identity:
                raise ValueError("One file must have one source and availability basis; no mixing.")
            identity = source
            values = [
                ResearchActivityDay(subject_id, metric, day, float(row[metric]), available)
                for metric in RESEARCH_ACTIVITY_METRICS
                if row[metric] != ""
            ]
            if not values:
                raise ValueError("A daily row must contain at least one observed category.")
            if sum(value.minutes for value in values) > 1440:
                raise ValueError("Known categories exceed 1440 minutes in a source day.")
            days.extend(values)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Activity CSV line {line}: {exc}") from exc
    if identity is None:
        raise ValueError("Activity CSV contains no daily rows.")
    return ActivityCSV(
        subject_id,
        timezone_name,
        *identity,
        hashlib.sha256(content).hexdigest(),
        count,
        tuple(days),
    )


def preview_activity_csv(bundle: ActivityCSV, *, cutoff: datetime) -> dict:
    if not isinstance(cutoff, datetime) or cutoff.utcoffset() is None:
        raise ValueError("Preview cutoff must be timezone-aware.")
    local_cutoff = cutoff.astimezone(ZoneInfo(bundle.timezone_name))
    lags = {}
    for lag in (1, 2):
        features = build_research_activity_features(
            bundle.days,
            subject_id=bundle.subject_id,
            origin_date=local_cutoff.date(),
            cutoff=local_cutoff,
            lag_days=lag,
        )
        lags[str(lag)] = dict(zip(RESEARCH_ACTIVITY_FEATURE_NAMES, features.values, strict=True))
    return {
        "status": "PASS",
        "mode": "preview_only",
        "feature_schema": "pmdata_activity_v1",
        "source_kind": bundle.source_kind,
        "source_name": bundle.source_name,
        "availability_basis": bundle.availability_basis,
        "source_sha256": bundle.source_sha256,
        "timezone": bundle.timezone_name,
        "cutoff": cutoff.astimezone(UTC).isoformat(),
        "origin_date": local_cutoff.date().isoformat(),
        "source_rows": bundle.source_rows,
        "observed_category_values": len(bundle.days),
        "lags": lags,
        "limitation": "Preview validates declared source data and formulas, not device provenance or model accuracy. No database write or forecast.",
    }
