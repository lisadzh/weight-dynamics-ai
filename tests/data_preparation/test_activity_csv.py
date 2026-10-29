"""Canonical activity import preview tests; no database or real user data."""

import csv
from datetime import UTC, datetime, timedelta

import pytest

from weight_dynamics.data_preparation.activity_csv import (
    ACTIVITY_CSV_FIELDS,
    preview_activity_csv,
    read_activity_csv,
)

CUTOFF = datetime(2026, 10, 30, 12, tzinfo=UTC)


def rows():
    result = []
    for offset in range(1, 9):
        day = CUTOFF.date() - timedelta(days=offset)
        result.append(
            dict(
                zip(
                    ACTIVITY_CSV_FIELDS,
                    (
                        str(day),
                        str(10 + offset),
                        "20",
                        "0",
                        "600",
                        f"{day + timedelta(days=1)}T00:00:00+00:00",
                        "synthetic_demo",
                        "activity_csv_test",
                        "synthetic",
                    ),
                    strict=True,
                )
            )
        )
    return result


def save(tmp_path, content=None, fields=ACTIVITY_CSV_FIELDS, encoding="utf-8"):
    path = tmp_path / "activity.csv"
    with path.open("w", encoding=encoding, newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows() if content is None else content)
    return path


def read(path):
    return read_activity_csv(path, subject_id="preview", timezone_name="UTC")


def test_complete_file_reconstructs_both_windows_and_zero_is_observed(tmp_path):
    path = save(tmp_path)
    result = preview_activity_csv(read(path), cutoff=CUTOFF)
    assert result["mode"] == "preview_only"
    assert result["source_rows"] == 8
    assert result["source_kind"] == "synthetic_demo"
    assert result["lags"]["1"]["activity_lightly_active_minutes_mean_7"] == 14
    assert result["lags"]["2"]["activity_lightly_active_minutes_mean_7"] == 15
    assert result["lags"]["1"]["activity_very_active_minutes_mean_7"] == 0
    assert result["lags"]["1"]["activity_very_active_minutes_observed_days_7"] == 7
    assert path.read_bytes()  # Input is retained unchanged.


def test_missing_values_preserve_count_and_threshold(tmp_path):
    data = rows()
    for row in data[:3]:
        row["lightly_active_minutes"] = ""
    result = preview_activity_csv(read(save(tmp_path, data)), cutoff=CUTOFF)
    assert result["lags"]["1"]["activity_lightly_active_minutes_mean_7"] is None
    assert result["lags"]["1"]["activity_lightly_active_minutes_observed_days_7"] == 4
    assert result["lags"]["2"]["activity_lightly_active_minutes_observed_days_7"] == 5
    assert result["lags"]["2"]["activity_lightly_active_minutes_mean_7"] == 16


def test_future_receipt_excluded_from_current_features(tmp_path):
    data = rows()
    data[0]["available_at"] = (CUTOFF + timedelta(days=1)).isoformat()
    result = preview_activity_csv(read(save(tmp_path, data)), cutoff=CUTOFF)
    assert result["lags"]["1"]["activity_moderately_active_minutes_observed_days_7"] == 6


def test_recorded_and_receipt_availability_allowed_for_wearable(tmp_path):
    for basis in ("recorded", "import_receipt"):
        data = rows()
        for row in data:
            row["source_kind"] = "wearable_export"
            row["availability_basis"] = basis
        assert read(save(tmp_path, data)).availability_basis == basis


@pytest.mark.parametrize("value", ["-1", "1441", "nan", "inf", "True", "wrong"])
def test_invalid_minute_values_report_line(tmp_path, value):
    data = rows()
    data[0]["lightly_active_minutes"] = value
    with pytest.raises(ValueError, match="line 2"):
        read(save(tmp_path, data))


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_kind", "manual_active_minutes"),
        ("source_name", " "),
        ("source_name", "x" * 121),
        ("availability_basis", "recorded"),
        ("available_at", "2026-10-30T00:00:00"),
        ("available_at", "2026-10-29T08:00:00+00:00"),
        ("date", "not-a-date"),
    ],
)
def test_invalid_provenance_or_timestamps_rejected(tmp_path, field, value):
    data = rows()
    data[0][field] = value
    with pytest.raises(ValueError, match="line 2"):
        read(save(tmp_path, data))


def test_duplicate_dates_rejected_even_if_identical(tmp_path):
    data = rows()
    data.append(dict(data[0]))
    with pytest.raises(ValueError, match="Duplicate daily date"):
        read(save(tmp_path, data))


def test_sources_cannot_be_mixed_in_one_file(tmp_path):
    data = rows()
    data[1]["source_name"] = "another_source"
    with pytest.raises(ValueError, match="no mixing"):
        read(save(tmp_path, data))


def test_partial_category_sum_still_cannot_exceed_day_limit(tmp_path):
    data = rows()
    data[0].update(
        lightly_active_minutes="1000",
        moderately_active_minutes="1000",
        very_active_minutes="",
        sedentary_minutes="",
    )
    with pytest.raises(ValueError, match="1440"):
        read(save(tmp_path, data))


def test_all_missing_daily_row_rejected(tmp_path):
    data = rows()
    for name in ACTIVITY_CSV_FIELDS[1:5]:
        data[0][name] = ""
    with pytest.raises(ValueError, match="at least one"):
        read(save(tmp_path, data))


def test_header_only_rejected(tmp_path):
    with pytest.raises(ValueError, match="no daily rows"):
        read(save(tmp_path, []))


def test_extra_identity_column_is_not_accepted(tmp_path):
    data = [{**row, "user_id": "someone_else"} for row in rows()]
    with pytest.raises(ValueError, match="exactly"):
        read(save(tmp_path, data, fields=(*ACTIVITY_CSV_FIELDS, "user_id")))


def test_missing_source_column_rejected(tmp_path):
    fields = ACTIVITY_CSV_FIELDS[:-1]
    data = [{name: row[name] for name in fields} for row in rows()]
    with pytest.raises(ValueError, match="exactly"):
        read(save(tmp_path, data, fields=fields))


def test_utf8_bom_supported(tmp_path):
    assert read(save(tmp_path, encoding="utf-8-sig")).source_rows == 8


def test_input_column_order_is_explicitly_named_not_positional(tmp_path):
    assert read(save(tmp_path, fields=tuple(reversed(ACTIVITY_CSV_FIELDS)))).source_rows == 8


def test_preview_rejects_naive_cutoff(tmp_path):
    with pytest.raises(ValueError, match="timezone-aware"):
        preview_activity_csv(read(save(tmp_path)), cutoff=datetime(2026, 10, 30))
