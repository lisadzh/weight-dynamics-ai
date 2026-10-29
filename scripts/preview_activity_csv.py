"""Preview a canonical activity CSV or create an explicitly synthetic demo bundle."""

import argparse
import csv
import json
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from weight_dynamics.data_preparation.activity_csv import (
    ACTIVITY_CSV_FIELDS,
    preview_activity_csv,
    read_activity_csv,
)


def write_demo(path: Path, *, cutoff: datetime, timezone_name: str) -> None:
    """Create eight past synthetic daily rows; never overwrite an existing file."""
    zone = ZoneInfo(timezone_name)
    origin = cutoff.astimezone(zone).date()
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=ACTIVITY_CSV_FIELDS)
        writer.writeheader()
        for offset in range(8, 0, -1):
            day = origin - timedelta(days=offset)
            writer.writerow(
                dict(
                    zip(
                        ACTIVITY_CSV_FIELDS,
                        (
                            str(day),
                            180 + offset if offset != 3 else "",
                            0 if offset == 4 else 20 + offset,
                            0,
                            600 + offset,
                            datetime.combine(day + timedelta(days=1), time.min, zone).isoformat(),
                            "synthetic_demo",
                            "activity_preview_fixture_v1",
                            "synthetic",
                        ),
                        strict=True,
                    )
                )
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--demo", action="store_true")
    parser.add_argument("--timezone", default="UTC")
    parser.add_argument(
        "--cutoff", help="Explicit ISO timestamp with offset; default is current UTC."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Output is not empty. Choose a new path to preserve existing results.")
    cutoff = datetime.fromisoformat(args.cutoff) if args.cutoff else datetime.now(UTC)
    if cutoff.utcoffset() is None:
        parser.error("Cutoff must include a timezone offset.")
    ZoneInfo(args.timezone)
    if args.demo:
        args.output.mkdir(parents=True, exist_ok=True)
        path = args.output / "synthetic_activity.csv"
        write_demo(path, cutoff=cutoff, timezone_name=args.timezone)
    else:
        path = args.input
    bundle = read_activity_csv(path, subject_id="preview", timezone_name=args.timezone)
    result = preview_activity_csv(bundle, cutoff=cutoff)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "activity_preview.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    print(f"Preview saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
