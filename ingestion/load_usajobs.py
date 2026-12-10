"""Load USAJOBS Historic JOA postings into BigQuery, one calendar month at a time.

Incremental by default: starts from the last successful window minus a lookback
(postings change status after they open, so recent months are pulled again).
Each window is fetched in full, loaded with one load job, and recorded in
load_log; a failed window stops the run so the next run resumes there.

Usage:
    uv run python -m ingestion.load_usajobs                  # incremental
    uv run python -m ingestion.load_usajobs --start 2024-10-01 --end 2024-10-31
"""

from __future__ import annotations

import argparse
import logging
import os
import uuid
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from typing import Any

from google.cloud import bigquery

from ingestion.bigquery_raw import RawLayer, RawTables
from ingestion.usajobs_client import UsajobsClient

SOURCE_NAME = "usajobs_historicjoa"
DEFAULT_PROJECT_ID = "people-data-platform"
DEFAULT_DEPARTMENT_CODE = "NV"  # Department of the Navy
DEFAULT_BACKFILL_START = date(2017, 1, 1)  # almost no postings before 2017
DEFAULT_LOOKBACK_DAYS = 90

logger = logging.getLogger("load_usajobs")


def month_windows(start: date, end: date) -> Iterator[tuple[date, date]]:
    """Split [start, end] into calendar-month windows (first and last may be partial)."""
    window_start = start
    while window_start <= end:
        next_month_start = (window_start.replace(day=1) + timedelta(days=32)).replace(day=1)
        window_end = min(next_month_start - timedelta(days=1), end)
        yield window_start, window_end
        window_start = window_end + timedelta(days=1)


def resolve_start(raw: RawLayer, department_code: str, explicit_start: date | None,
                  lookback_days: int) -> date:
    """Choose the first open date to load.

    An explicit start wins. Otherwise restart `lookback_days` before the last
    succeeded window, because postings opened recently can still change status;
    with no successful load yet, backfill from 2017.
    """
    if explicit_start:
        return explicit_start
    last_end = raw.last_succeeded_window_end(SOURCE_NAME, department_code)
    if last_end is None:
        return DEFAULT_BACKFILL_START
    return max(DEFAULT_BACKFILL_START, last_end - timedelta(days=lookback_days))


def to_raw_row(posting: dict[str, Any], department_code: str, load_id: str,
               extracted_at: datetime) -> dict[str, Any]:
    """Wrap one API posting, unchanged, with the keys and load metadata the raw table needs."""
    return {
        "control_number": int(posting["usajobsControlNumber"]),
        "position_open_date": posting.get("positionOpenDate"),
        "department_code": department_code,
        "record": posting,
        "load_id": load_id,
        "extracted_at": extracted_at.isoformat(),
    }


def run(project_id: str, department_code: str, start: date | None, end: date,
        lookback_days: int) -> None:
    """Load each month window in order, logging every outcome and stopping at the first failure."""
    os.environ.setdefault("GOOGLE_CLOUD_PROJECT", project_id)  # silences google-auth's warning
    raw = RawLayer(bigquery.Client(project=project_id), RawTables(project_id=project_id))
    raw.ensure_tables()
    client = UsajobsClient()

    resolved_start = resolve_start(raw, department_code, start, lookback_days)
    logger.info("Loading %s postings opened %s to %s", department_code, resolved_start, end)

    for window_start, window_end in month_windows(resolved_start, end):
        load_id = str(uuid.uuid4())
        started_at = datetime.now(UTC)
        try:
            rows = [
                to_raw_row(posting, department_code, load_id, started_at)
                for posting in client.iter_postings(department_code, window_start, window_end)
            ]
            rows_loaded = raw.append_postings(rows, job_id=f"postings_{load_id}")
        except Exception as error:
            raw.log_window(
                load_id=load_id, source=SOURCE_NAME, department_code=department_code,
                window_start=window_start, window_end=window_end, rows_loaded=None,
                status="failed", started_at=started_at, finished_at=datetime.now(UTC),
                error_message=str(error)[:1000],
            )
            logger.error("Window %s to %s failed: %s", window_start, window_end, error)
            raise
        raw.log_window(
            load_id=load_id, source=SOURCE_NAME, department_code=department_code,
            window_start=window_start, window_end=window_end, rows_loaded=rows_loaded,
            status="succeeded", started_at=started_at, finished_at=datetime.now(UTC),
        )
        logger.info("Window %s to %s: %d rows", window_start, window_end, rows_loaded)


def main() -> None:
    """Parse command-line arguments and run the load."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", default=os.environ.get("GCP_PROJECT_ID", DEFAULT_PROJECT_ID))
    parser.add_argument("--department", default=DEFAULT_DEPARTMENT_CODE)
    parser.add_argument("--start", type=date.fromisoformat,
                        help="First open date to load (default: incremental from load_log).")
    parser.add_argument("--end", type=date.fromisoformat, default=date.today(),
                        help="Last open date to load (default: today).")
    parser.add_argument("--lookback-days", type=int, default=DEFAULT_LOOKBACK_DAYS)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.project, args.department, args.start, args.end, args.lookback_days)


if __name__ == "__main__":
    main()
