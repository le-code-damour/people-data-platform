from datetime import UTC, date, datetime

from ingestion.load_usajobs import month_windows, to_raw_row


def test_month_windows_splits_on_calendar_months_with_partial_ends() -> None:
    assert list(month_windows(date(2024, 1, 15), date(2024, 3, 10))) == [
        (date(2024, 1, 15), date(2024, 1, 31)),
        (date(2024, 2, 1), date(2024, 2, 29)),
        (date(2024, 3, 1), date(2024, 3, 10)),
    ]


def test_month_windows_single_day() -> None:
    assert list(month_windows(date(2024, 12, 31), date(2024, 12, 31))) == [
        (date(2024, 12, 31), date(2024, 12, 31)),
    ]


def test_month_windows_empty_when_start_after_end() -> None:
    assert list(month_windows(date(2024, 2, 1), date(2024, 1, 31))) == []


def test_to_raw_row_keeps_record_unchanged() -> None:
    posting = {"usajobsControlNumber": 555897900, "positionOpenDate": "2025-01-01",
               "totalOpenings": "FEW"}
    extracted_at = datetime(2026, 12, 5, tzinfo=UTC)
    row = to_raw_row(posting, "NV", "load-1", extracted_at)
    assert row["control_number"] == 555897900
    assert row["position_open_date"] == "2025-01-01"
    assert row["record"] is posting
    assert row["extracted_at"] == "2026-12-05T00:00:00+00:00"
