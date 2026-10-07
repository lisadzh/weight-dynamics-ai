"""Prepare traceable PMData research candidates; never repair original dates.

Standard library only. CSVs are intermediate research tables, not app imports.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

VERSION = "0.1"
WELLNESS_FIELDS = (
    "fatigue",
    "mood",
    "readiness",
    "sleep_duration_h",
    "sleep_quality",
    "soreness",
    "stress",
)


def num(raw):
    """Parse a finite numeric source value; preserve missingness."""
    try:
        v = float(str(raw).strip().replace(",", "."))
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def stamp(dt):
    return dt.isoformat() if dt is not None else None


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_profiles(data):
    """Read participant profiles directly from the supplied XLSX without external libraries."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            for s in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
                strings.append("".join(t.text or "" for t in s.findall(".//m:t", ns)))
        profiles = []
        for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//m:row", ns):
            vals = {}
            for c in row.findall("m:c", ns):
                v = c.find("m:v", ns)
                raw = (
                    v.text
                    if v is not None
                    else "".join(t.text or "" for t in c.findall(".//m:t", ns))
                )
                if c.get("t") == "s":
                    raw = strings[int(raw)]
                vals["".join(x for x in c.get("r") if x.isalpha())] = raw
            pid = vals.get("A", "").strip()
            if pid.startswith("p") and pid[1:].isdigit():
                profiles.append(
                    dict(
                        participant=pid,
                        age_at_collection=num(vals.get("B")),
                        height_cm=num(vals.get("C")),
                        gender_source_raw=vals.get("D"),
                        gender_source_normalized=vals.get("D", "").strip().lower(),
                    )
                )
    return profiles


def prepare(archive, output, tz_name="UTC", max_delay=7):
    """Build traceable input histories and exact-date targets.

    Only information available by each forecast cutoff enters its input history.
    Conflicting target dates are excluded, not repaired or interpolated.
    Timezone and wellness availability are explicit assumptions, not source facts.
    Daily Fitbit activity is exported for audit and is not a model feature yet.
    """
    output.mkdir(parents=True, exist_ok=True)
    tz = UTC if tz_name == "UTC" else ZoneInfo(tz_name)
    events, wellness, labels, samples, daily_activity, decisions, manifest = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())

        def read(path):
            data = z.read(path)
            manifest.append(
                dict(path=path, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            )
            return data

        profiles = read_profiles(read("pmdata/participant-overview.xlsx"))
        for profile in profiles:
            pid = profile["participant"]
            base = f"pmdata/{pid}/"
            path = base + "googledocs/reporting.csv"
            if path in names:
                for line, r in enumerate(
                    csv.DictReader(io.StringIO(read(path).decode("utf-8-sig"))), 2
                ):
                    d = datetime.strptime(r["date"], "%d/%m/%Y").date()
                    submitted = datetime.strptime(r["timestamp"], "%d/%m/%Y %H:%M:%S").replace(
                        tzinfo=tz
                    )
                    lag = (submitted.date() - d).days
                    flags = []
                    eligible = True
                    if lag < 0:
                        flags.append("submission_before_reported_date")
                        eligible = False
                    if max_delay is not None and lag > max_delay:
                        flags.append("report_delay_above_policy")
                        eligible = False
                    w = num(r["weight"])
                    if w is None:
                        flags.append("weight_missing_or_non_numeric")
                    elif w <= 0:
                        flags.append("weight_nonpositive")
                        w = None
                    e = dict(
                        participant=pid,
                        source_file=path,
                        source_row=line,
                        reported_date=d.isoformat(),
                        submission_timestamp_raw=r["timestamp"],
                        availability_time_assumed=stamp(submitted),
                        delay_calendar_days=lag,
                        weight_raw=r["weight"],
                        weight_kg=w,
                        meals_raw=r.get("meals"),
                        glasses_of_fluid_raw=r.get("glasses_of_fluid"),
                        alcohol_consumed_raw=r.get("alcohol_consumed"),
                        report_eligible=eligible,
                        quality_flags=";".join(flags),
                    )
                    events.append(e)
                    if not eligible:
                        decisions.append(
                            dict(
                                participant=pid,
                                source_file=path,
                                source_row=line,
                                decision="report_excluded_by_policy",
                                reason=";".join(flags),
                            )
                        )
            path = base + "pmsys/wellness.csv"
            if path in names:
                for line, r in enumerate(
                    csv.DictReader(io.StringIO(read(path).decode("utf-8-sig"))), 2
                ):
                    dt = datetime.fromisoformat(r["effective_time_frame"].replace("Z", "+00:00"))
                    e = dict(
                        participant=pid,
                        source_file=path,
                        source_row=line,
                        effective_time_frame_raw=r["effective_time_frame"],
                        event_time_utc=stamp(dt.astimezone(UTC)),
                        availability_time_assumed=stamp(dt.astimezone(tz)),
                        date_in_assumed_zone=dt.astimezone(tz).date().isoformat(),
                    )
                    flags = []
                    for field in WELLNESS_FIELDS:
                        v = num(r.get(field))
                        e[field + "_raw"] = r.get(field)
                        lo, hi = (
                            (0, 10)
                            if field == "readiness"
                            else (0, 24)
                            if field == "sleep_duration_h"
                            else (1, 5)
                        )
                        if v is not None and (not lo <= v <= hi):
                            flags.append(field + "_outside_documented_range")
                            v = None
                        e[field + "_source_value"] = v
                    e["quality_flags"] = ";".join(flags)
                    wellness.append(e)
                    if flags:
                        decisions.append(
                            dict(
                                participant=pid,
                                source_file=path,
                                source_row=line,
                                decision="invalid_scale_cell_set_missing",
                                reason=";".join(flags),
                            )
                        )
            for field in (
                "lightly_active_minutes",
                "moderately_active_minutes",
                "very_active_minutes",
                "sedentary_minutes",
            ):
                path = base + "fitbit/" + field + ".json"
                if path in names:
                    for i, r in enumerate(json.loads(read(path))):
                        value = num(r["value"])
                        daily_activity.append(
                            dict(
                                participant=pid,
                                source_file=path,
                                source_index=i,
                                date_as_stored=r["dateTime"][:10],
                                metric=field,
                                value_minutes=value,
                            )
                        )
    events_by_pid = defaultdict(list)
    wellness_by_pid = defaultdict(list)
    for e in events:
        if e["report_eligible"] and e["weight_kg"] is not None:
            events_by_pid[e["participant"]].append(e)
    for e in wellness:
        wellness_by_pid[e["participant"]].append(e)
    counts = Counter()
    for profile in profiles:
        pid = profile["participant"]
        weight_events = events_by_pid[pid]
        if not weight_events:
            continue
        by_date = defaultdict(list)
        for e in weight_events:
            by_date[e["reported_date"]].append(e)
        canonical = {}
        for d, group in sorted(by_date.items()):
            values = {e["weight_kg"] for e in group}
            if len(values) != 1:
                decisions.append(
                    dict(
                        participant=pid,
                        reported_date=d,
                        decision="target_date_excluded_conflicting_weights",
                        reason="multiple_distinct_eligible_weights",
                        source_rows=";".join(str(e["source_row"]) for e in group),
                    )
                )
                counts["conflicting_target_dates"] += 1
                continue
            first = min(group, key=lambda e: (e["availability_time_assumed"], e["source_row"]))
            canonical[d] = dict(
                participant=pid,
                target_date=d,
                target_weight_kg=first["weight_kg"],
                target_first_available_assumed=first["availability_time_assumed"],
                matching_source_rows=";".join(str(e["source_row"]) for e in group),
            )
            labels.append(canonical[d])
        if not canonical:
            continue
        start = min(datetime.fromisoformat(e["reported_date"]).date() for e in weight_events)
        end = max(datetime.fromisoformat(d).date() for d in canonical)
        t = start
        while t <= end:
            cutoff = datetime.combine(t, time.max, tzinfo=tz)
            available = defaultdict(list)
            for e in weight_events:
                d = datetime.fromisoformat(e["reported_date"]).date()
                if d <= t and datetime.fromisoformat(e["availability_time_assumed"]) <= cutoff:
                    available[d].append(e)
            history = {}
            selected_times = []
            for d, group in available.items():
                values = {e["weight_kg"] for e in group}
                if len(values) == 1:
                    history[d] = next(iter(values))
                    selected_times.append(
                        min(datetime.fromisoformat(e["availability_time_assumed"]) for e in group)
                    )
            recent = sorted(d for d in history if 0 <= (t - d).days < 14)
            reasons = []
            if len(recent) < 5:
                reasons.append("fewer_than_5_observed_days_in_14_day_window")
            last = max(history) if history else None
            if last is None or (t - last).days > 7:
                reasons.append("no_weight_within_7_days")
            if reasons:
                counts["origin_dates_insufficient_history"] += 1
                t += timedelta(days=1)
                continue
            recent_w = [history[d] for d in recent]
            well_days = {}
            for e in sorted(
                wellness_by_pid[pid],
                key=lambda e: (e["availability_time_assumed"], e["source_row"]),
            ):
                dt = datetime.fromisoformat(e["availability_time_assumed"])
                d = dt.date()
                if dt <= cutoff and 0 <= (t - d).days < 7 and (d not in well_days):
                    well_days[d] = e
            features = dict(
                participant=pid,
                origin_date=str(t),
                forecast_cutoff_assumed=stamp(cutoff),
                latest_observation_date=str(last),
                latest_weight_kg=history[last],
                latest_weight_age_days=(t - last).days,
                observed_weight_days_14=len(recent),
                weight_mean_14=statistics.mean(recent_w),
                weight_sd_14=statistics.pstdev(recent_w),
                weight_change_first_to_last_14=recent_w[-1] - recent_w[0],
                age_at_collection=profile["age_at_collection"],
                height_cm=profile["height_cm"],
                gender_source_normalized=profile["gender_source_normalized"],
                latest_weight_information_time=stamp(max(selected_times)),
                wellness_days_7=len(well_days),
                latest_wellness_information_time=max(
                    (e["availability_time_assumed"] for e in well_days.values()), default=None
                ),
            )
            for f in ("sleep_duration_h", "stress"):
                vals = [
                    e[f + "_source_value"]
                    for e in well_days.values()
                    if e[f + "_source_value"] is not None
                ]
                features[f + "_source_mean_7"] = statistics.mean(vals) if vals else None
                features[f + "_observed_days_7"] = len(vals)
            for h in (7, 14):
                target = canonical.get(str(t + timedelta(days=h)))
                if target is None:
                    counts[f"origins_without_unambiguous_target_{h}d"] += 1
                    continue
                sample = dict(
                    features,
                    horizon_days=h,
                    **{k: v for k, v in target.items() if k != "participant"},
                )
                assert datetime.fromisoformat(sample["latest_weight_information_time"]) <= cutoff
                if sample["latest_wellness_information_time"]:
                    assert (
                        datetime.fromisoformat(sample["latest_wellness_information_time"]) <= cutoff
                    )
                assert datetime.fromisoformat(sample["target_date"]).date() == t + timedelta(days=h)
                assert sample["latest_observation_date"] <= sample["origin_date"]
                assert sample["target_weight_kg"] > 0
                samples.append(sample)
            t += timedelta(days=1)
    write_csv(output / "profiles.csv", profiles)
    write_csv(output / "report_events.csv", events)
    write_csv(output / "wellness_events.csv", wellness)
    write_csv(output / "activity_daily.csv", daily_activity)
    write_csv(output / "target_labels.csv", labels)
    write_csv(output / "forecast_candidates.csv", samples)
    write_csv(output / "quality_decisions.csv", decisions)
    by_pid = []
    for p in profiles:
        pid = p["participant"]
        by_pid.append(
            dict(
                participant=pid,
                eligible_weight_events=len(events_by_pid[pid]),
                target_dates=sum(x["participant"] == pid for x in labels),
                candidates_7d=sum(
                    s["participant"] == pid and s["horizon_days"] == 7 for s in samples
                ),
                candidates_14d=sum(
                    s["participant"] == pid and s["horizon_days"] == 14 for s in samples
                ),
            )
        )
    write_csv(output / "participant_summary.csv", by_pid)
    split_counts = []
    val_start, test_start = ("2020-01-01", "2020-02-01")
    for h in (7, 14):
        for part in ("train", "validation", "test", "purged"):
            n = 0
            for s in samples:
                if s["horizon_days"] != h:
                    continue
                target_available = (
                    datetime.fromisoformat(s["target_first_available_assumed"]).date().isoformat()
                )
                if s["origin_date"] < val_start:
                    group = (
                        "train"
                        if s["target_date"] < val_start and target_available < val_start
                        else "purged"
                    )
                elif s["origin_date"] < test_start:
                    group = (
                        "validation"
                        if s["target_date"] < test_start and target_available < test_start
                        else "purged"
                    )
                else:
                    group = "test"
                n += group == part
            split_counts.append(dict(horizon_days=h, partition=part, count=n))
    write_csv(output / "diagnostic_split_counts.csv", split_counts)
    summary = dict(
        version=VERSION,
        timezone_assumption=tz_name,
        report_max_delay_days=max_delay,
        available_time_warning="Reporting timestamps lack timezone, interpreted in configured zone. PMSys effective_time_frame treated as availability proxy, not known submission time. Source timestamp errors remain possible.",
        profile_warning="Age at collection retained, no birth dates generated; gender preserved as source field.",
        history_policy=dict(
            minimum_days=5,
            window_days=14,
            maximum_staleness_days=7,
            origins="calendar days at end-of-day",
        ),
        target_policy="All eligible reported weights on a target day must agree; no interpolation, no date correction.",
        input_duplicate_policy="Only events available by origin; conflicting values make that day unavailable as an input. No future conflict knowledge used.",
        wellness_policy="First event per assumed-zone day seen by origin; 1..5 fields outside range set missing, readiness 0..10 preserved, sleep 0..24 preserved. Stress raw direction retained.",
        activity_warning="Daily minutes normalized but not included in candidates yet; availability, completeness and timezone unresolved.",
        counts=dict(
            report_events=len(events),
            report_events_eligible=sum(e["report_eligible"] for e in events),
            weight_events_eligible=sum(len(v) for v in events_by_pid.values()),
            target_dates=len(labels),
            candidates_7d=sum(s["horizon_days"] == 7 for s in samples),
            candidates_14d=sum(s["horizon_days"] == 14 for s in samples),
            wellness_events=len(wellness),
            wellness_events_flagged=sum(bool(e["quality_flags"]) for e in wellness),
            activity_records=len(daily_activity),
        ),
        diagnostics=dict(counts),
        participant_summary=by_pid,
        diagnostic_split=dict(
            validation_start=val_start,
            test_start=test_start,
            counts=split_counts,
            warning="Diagnostic only. Labels must be available before the next boundary, not just measured before it. Not trained or selected by scores.",
        ),
        manifest=manifest,
    )
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("data/raw/pmdata.zip"))
    p.add_argument("--output", type=Path, default=Path("data/processed/pmdata/v01"))
    p.add_argument(
        "--timezone",
        default="UTC",
        help="Explicit assumption for naive reporting timestamps; not a confirmed source timezone.",
    )
    p.add_argument(
        "--max-report-delay-days",
        type=int,
        default=7,
        help="Diagnostic policy; use -1 for unlimited nonnegative delay.",
    )
    args = p.parse_args()
    if not args.archive.is_file():
        p.error(f"Archive not found: {args.archive}")
    if not zipfile.is_zipfile(args.archive):
        p.error("The input file is not a readable ZIP archive.")
    if args.max_report_delay_days < -1:
        p.error("Delay must be -1 (unlimited) or a nonnegative integer.")
    if args.output.exists() and any(args.output.iterdir()):
        p.error(
            "Output directory is not empty. Use a new output path to preserve the previous run."
        )
    result = prepare(
        args.archive,
        args.output,
        args.timezone,
        None if args.max_report_delay_days < 0 else args.max_report_delay_days,
    )
    print(
        json.dumps(
            dict(
                counts=result["counts"],
                diagnostics=result["diagnostics"],
                diagnostic_split=result["diagnostic_split"],
            ),
            indent=2,
            ensure_ascii=False,
        )
    )
