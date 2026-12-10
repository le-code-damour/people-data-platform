"""BigQuery raw layer: dataset, tables and append-only loads.

Raw tables keep source records unchanged (as JSON) plus load metadata. Every
load appends; nothing is updated or deleted. dbt staging models pick the latest
version of each record.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from google.api_core.exceptions import Conflict
from google.cloud import bigquery

DATASET_LOCATION = "US"

POSTINGS_SCHEMA = [
    bigquery.SchemaField("control_number", "INT64", mode="REQUIRED",
                         description="USAJOBS control number (posting ID)."),
    bigquery.SchemaField("position_open_date", "DATE",
                         description="Date the posting opened; partition column."),
    bigquery.SchemaField("department_code", "STRING", mode="REQUIRED",
                         description="Hiring department code requested from the API (e.g., NV)."),
    bigquery.SchemaField("record", "JSON", mode="REQUIRED",
                         description="The posting exactly as the API returned it."),
    bigquery.SchemaField("load_id", "STRING", mode="REQUIRED",
                         description="Load run that wrote this row; joins to load_log."),
    bigquery.SchemaField("extracted_at", "TIMESTAMP", mode="REQUIRED",
                         description="When the window was pulled from the API."),
]

LOAD_LOG_SCHEMA = [
    bigquery.SchemaField("load_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("source", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("department_code", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("window_start", "DATE", mode="REQUIRED"),
    bigquery.SchemaField("window_end", "DATE", mode="REQUIRED"),
    bigquery.SchemaField("rows_loaded", "INT64"),
    bigquery.SchemaField("status", "STRING", mode="REQUIRED",
                         description="succeeded or failed."),
    bigquery.SchemaField("started_at", "TIMESTAMP", mode="REQUIRED"),
    bigquery.SchemaField("finished_at", "TIMESTAMP", mode="REQUIRED"),
    bigquery.SchemaField("error_message", "STRING"),
]


@dataclass(frozen=True)
class RawTables:
    """Fully qualified names of the raw dataset and its two tables."""

    project_id: str
    dataset_id: str = "raw_usajobs"
    postings_table: str = "historicjoa_postings"
    load_log_table: str = "load_log"

    @property
    def postings_ref(self) -> str:
        return f"{self.project_id}.{self.dataset_id}.{self.postings_table}"

    @property
    def load_log_ref(self) -> str:
        return f"{self.project_id}.{self.dataset_id}.{self.load_log_table}"


class RawLayer:
    """Creates the raw tables, appends postings and records each load window's outcome."""

    def __init__(self, client: bigquery.Client, tables: RawTables) -> None:
        self.client = client
        self.tables = tables

    def ensure_tables(self) -> None:
        """Create the dataset and tables if missing (postings partitioned by open month)."""
        dataset = bigquery.Dataset(f"{self.tables.project_id}.{self.tables.dataset_id}")
        dataset.location = DATASET_LOCATION
        dataset.description = "Raw USAJOBS data, loaded unchanged and append-only."
        self.client.create_dataset(dataset, exists_ok=True)

        postings = bigquery.Table(self.tables.postings_ref, schema=POSTINGS_SCHEMA)
        postings.time_partitioning = bigquery.TimePartitioning(
            type_=bigquery.TimePartitioningType.MONTH, field="position_open_date"
        )
        postings.clustering_fields = ["control_number"]
        postings.description = "USAJOBS Historic JOA postings, one row per posting per load."
        self.client.create_table(postings, exists_ok=True)

        load_log = bigquery.Table(self.tables.load_log_ref, schema=LOAD_LOG_SCHEMA)
        load_log.description = "One row per load window: what was pulled, how many rows, outcome."
        self.client.create_table(load_log, exists_ok=True)

    def last_succeeded_window_end(self, source: str, department_code: str) -> date | None:
        """Return the end date of the latest succeeded window, or None before the first load."""
        query = f"""
            SELECT MAX(window_end) AS last_window_end
            FROM `{self.tables.load_log_ref}`
            WHERE source = @source AND department_code = @department_code
              AND status = 'succeeded'
        """
        job_config = bigquery.QueryJobConfig(query_parameters=[
            bigquery.ScalarQueryParameter("source", "STRING", source),
            bigquery.ScalarQueryParameter("department_code", "STRING", department_code),
        ])
        rows = list(self.client.query(query, job_config=job_config).result())
        last_window_end: date | None = rows[0]["last_window_end"] if rows else None
        return last_window_end

    def append_postings(self, rows: list[dict[str, Any]], job_id: str) -> int:
        """Append raw posting rows in one load job; return the number of rows written."""
        if not rows:
            return 0
        job = self._run_load(rows, self.tables.postings_ref, POSTINGS_SCHEMA, job_id)
        return job.output_rows or 0

    def _run_load(self, rows: list[dict[str, Any]], table_ref: str,
                  schema: list[bigquery.SchemaField], job_id: str) -> bigquery.LoadJob:
        """Run a load job with a caller-chosen ID, safe to retry.

        The client library retries uploads on network errors. If the first attempt
        reached BigQuery, the retry fails with 409 Already Exists even though the job
        ran. Using our own job ID lets us fetch that job and use its real outcome
        instead of loading the rows twice.
        """
        try:
            job = self.client.load_table_from_json(
                rows, table_ref, job_config=self._append_config(schema), job_id=job_id
            )
        except Conflict:
            existing_job = self.client.get_job(job_id, location=DATASET_LOCATION)
            if not isinstance(existing_job, bigquery.LoadJob):
                raise TypeError(f"Job {job_id} exists but is not a load job") from None
            job = existing_job
        job.result()
        return job

    def log_window(
        self, *, load_id: str, source: str, department_code: str,
        window_start: date, window_end: date, rows_loaded: int | None, status: str,
        started_at: datetime, finished_at: datetime, error_message: str | None = None,
    ) -> None:
        """Append one load_log row; the job ID includes the status so each outcome loads once."""
        row = {
            "load_id": load_id,
            "source": source,
            "department_code": department_code,
            "window_start": window_start.isoformat(),
            "window_end": window_end.isoformat(),
            "rows_loaded": rows_loaded,
            "status": status,
            "started_at": started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "error_message": error_message,
        }
        self._run_load([row], self.tables.load_log_ref, LOAD_LOG_SCHEMA,
                       job_id=f"load_log_{load_id}_{status}")

    @staticmethod
    def _append_config(schema: list[bigquery.SchemaField]) -> bigquery.LoadJobConfig:
        return bigquery.LoadJobConfig(
            schema=schema,
            source_format=bigquery.SourceFormat.NEWLINE_DELIMITED_JSON,
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        )
