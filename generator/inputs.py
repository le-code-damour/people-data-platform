"""Snapshot of the company's real requisitions, the generator's only input data.

The generator reads dbt's mapped postings (``int_postings__mapped``) and the
requisition-location bridge from BigQuery once, caches them as Parquet in a
gitignored folder, and reuses the cache so every run sees the same inputs.
``refresh=True`` re-reads BigQuery after the dbt models change.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from google.cloud import bigquery

from generator.config import (
    JOB_FUNCTIONS,
    LEVEL_CODES,
    POSTING_AUDIENCES,
    GeneratorConfig,
)

DEFAULT_CACHE_DIR = Path(__file__).with_name(".cache")
DEFAULT_PROJECT_ID = "people-data-platform"
DEFAULT_DATASET_PREFIX = "dev"

REQUISITION_COLUMNS: tuple[str, ...] = (
    "usajobs_control_number",
    "business_unit_code",
    "position_title",
    "job_series_code",
    "job_function",
    "job_family",
    "level_code",
    "level_number",
    "level_max_code",
    "is_people_manager",
    "pay_plan",
    "grade_min",
    "grade_max",
    "salary_type",
    "annual_minimum_salary",
    "annual_maximum_salary",
    "posting_audience",
    "has_veteran_program",
    "has_military_spouse_program",
    "clearance_level_name",
    "openings_to_fill",
    "openings_source",
    "requisition_status",
    "is_outcome_known",
    "is_filled",
    "primary_location_key",
    "primary_state",
    "primary_region",
    "location_count",
    "position_open_date",
    "position_close_date",
    "days_open",
)
REQUIRED_COLUMNS: tuple[str, ...] = tuple(
    column
    for column in REQUISITION_COLUMNS
    if column
    not in {
        "annual_minimum_salary",
        "annual_maximum_salary",
        "primary_state",
        "primary_region",
        "is_filled",  # null when the outcome is unknown
    }
)
LOCATION_COLUMNS: tuple[str, ...] = (
    "usajobs_control_number",
    "location_key",
    "location_sequence",
    "is_primary_location",
    "state",
    "region",
)
REQUISITION_STATUSES: tuple[str, ...] = (
    "Filled",
    "Under review - outcome unknown",
    "Closed - outcome unknown",
    "Cancelled",
    "Open",
)
OPENINGS_SOURCES: tuple[str, ...] = ("posted", "estimated", "defaulted")


class InputError(ValueError):
    """Raised when the requisition snapshot breaks an assumption the generator relies on."""


@dataclass(frozen=True)
class RequisitionInputs:
    """Requisitions (one row per posting) and their duty locations (one row per location)."""

    requisitions: pd.DataFrame
    locations: pd.DataFrame
    snapshot_at: datetime


def _requisitions_query(project_id: str, dataset_prefix: str) -> str:
    columns = ",\n    ".join(REQUISITION_COLUMNS)
    return (
        f"select\n    {columns}\n"
        f"from `{project_id}.{dataset_prefix}_intermediate.int_postings__mapped`\n"
        "order by usajobs_control_number"
    )


def _locations_query(project_id: str, dataset_prefix: str) -> str:
    marts = f"{project_id}.{dataset_prefix}_marts"
    return (
        "select\n"
        "    bridge.requisition_id as usajobs_control_number,\n"
        "    bridge.location_key,\n"
        "    bridge.location_sequence,\n"
        "    bridge.is_primary_location,\n"
        "    location.state,\n"
        "    location.region\n"
        f"from `{marts}.bridge_requisition_locations` as bridge\n"
        f"inner join `{marts}.dim_location` as location using (location_key)\n"
        "order by usajobs_control_number, location_sequence"
    )


def fetch_from_bigquery(
    project_id: str = DEFAULT_PROJECT_ID, dataset_prefix: str = DEFAULT_DATASET_PREFIX
) -> RequisitionInputs:
    """Read the requisition snapshot from BigQuery (authenticates with ADC)."""
    client = bigquery.Client(project=project_id)
    requisitions = client.query(_requisitions_query(project_id, dataset_prefix)).to_dataframe()
    locations = client.query(_locations_query(project_id, dataset_prefix)).to_dataframe()
    for column in ("annual_minimum_salary", "annual_maximum_salary"):
        # BigQuery NUMERIC arrives as Decimal objects; the generator works in floats.
        requisitions[column] = pd.to_numeric(requisitions[column], errors="raise").astype("float64")
    return RequisitionInputs(
        requisitions=requisitions, locations=locations, snapshot_at=datetime.now(UTC)
    )


def write_cache(inputs: RequisitionInputs, cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    inputs.requisitions.to_parquet(cache_dir / "requisitions.parquet", index=False)
    inputs.locations.to_parquet(cache_dir / "requisition_locations.parquet", index=False)
    metadata = {
        "snapshot_at": inputs.snapshot_at.isoformat(),
        "requisition_rows": len(inputs.requisitions),
        "location_rows": len(inputs.locations),
    }
    (cache_dir / "snapshot.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def read_cache(cache_dir: Path) -> RequisitionInputs | None:
    metadata_path = cache_dir / "snapshot.json"
    if not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    requisitions = pd.read_parquet(cache_dir / "requisitions.parquet")
    locations = pd.read_parquet(cache_dir / "requisition_locations.parquet")
    if len(requisitions) != metadata["requisition_rows"] or len(locations) != metadata["location_rows"]:
        raise InputError(f"{cache_dir}: cached row counts don't match snapshot.json; refresh the cache")
    return RequisitionInputs(
        requisitions=requisitions,
        locations=locations,
        snapshot_at=datetime.fromisoformat(str(metadata["snapshot_at"])),
    )


def _check_allowed(frame: pd.DataFrame, column: str, allowed: tuple[str, ...]) -> None:
    unexpected = sorted(set(frame[column].dropna().unique()) - set(allowed))
    if unexpected:
        raise InputError(f"{column}: unexpected values {unexpected}")


def prepare_requisitions(requisitions: pd.DataFrame, config: GeneratorConfig) -> pd.DataFrame:
    """Validate the snapshot and add the columns the generator derives from it.

    Added columns:
      level_max_number: level of the posting's highest grade, never below the entry level
      level_span: level_max_number - level_number (hire levels are drawn over this span)
      clearance_process: "Secret", "Top Secret" or None (no clearance needed)
      has_salary_range: False for the few postings without pay (e.g., "Without Compensation")
    """
    missing_columns = sorted(set(REQUISITION_COLUMNS) - set(requisitions.columns))
    if missing_columns:
        raise InputError(f"requisitions: missing columns {missing_columns}")

    null_counts = requisitions[list(REQUIRED_COLUMNS)].isna().sum()
    columns_with_nulls = {name: int(count) for name, count in null_counts.items() if count}
    if columns_with_nulls:
        raise InputError(f"requisitions: nulls in required columns {columns_with_nulls}")

    if requisitions["usajobs_control_number"].duplicated().any():
        raise InputError("requisitions: usajobs_control_number is not unique")

    _check_allowed(requisitions, "job_function", JOB_FUNCTIONS)
    _check_allowed(requisitions, "posting_audience", POSTING_AUDIENCES)
    _check_allowed(requisitions, "level_code", LEVEL_CODES)
    _check_allowed(requisitions, "level_max_code", LEVEL_CODES)
    _check_allowed(requisitions, "requisition_status", REQUISITION_STATUSES)
    _check_allowed(requisitions, "openings_source", OPENINGS_SOURCES)
    _check_allowed(
        requisitions, "clearance_level_name", tuple(config.clearance.process_by_clearance)
    )

    prepared = requisitions.copy()
    for column in ("position_open_date", "position_close_date"):
        # BigQuery returns dbdate; Parquet round-trips may differ. Use datetime64 everywhere.
        prepared[column] = pd.to_datetime(prepared[column].astype("str"), format="%Y-%m-%d")

    if prepared.loc[prepared["is_outcome_known"].astype("bool"), "is_filled"].isna().any():
        raise InputError("requisitions: is_filled is null on a posting with a known outcome")
    if (prepared["openings_to_fill"] < 1).any():
        raise InputError("requisitions: openings_to_fill must be at least 1")
    if (prepared["position_close_date"] < prepared["position_open_date"]).any():
        raise InputError("requisitions: a posting closes before it opens")
    for business_unit in (
        config.planted_effects.pe4_business_unit,
        config.planted_effects.pe5_business_unit,
    ):
        if business_unit not in set(prepared["business_unit_code"]):
            raise InputError(f"planted effects: business unit {business_unit!r} has no requisitions")

    level_max_number = prepared["level_max_code"].str.removeprefix("L").astype("int64")
    prepared["level_max_number"] = np.maximum(level_max_number, prepared["level_number"])
    prepared["level_span"] = prepared["level_max_number"] - prepared["level_number"]
    prepared["clearance_process"] = prepared["clearance_level_name"].map(
        config.clearance.process_by_clearance
    )
    prepared["has_salary_range"] = (
        prepared["annual_minimum_salary"].notna()
        & prepared["annual_maximum_salary"].notna()
        & (prepared["annual_maximum_salary"] >= prepared["annual_minimum_salary"])
    )
    return prepared


def validate_locations(locations: pd.DataFrame, requisitions: pd.DataFrame) -> None:
    """Every location row belongs to a requisition, and each requisition has one primary location."""
    missing_columns = sorted(set(LOCATION_COLUMNS) - set(locations.columns))
    if missing_columns:
        raise InputError(f"locations: missing columns {missing_columns}")
    known = set(requisitions["usajobs_control_number"])
    orphans = set(locations["usajobs_control_number"]) - known
    if orphans:
        raise InputError(f"locations: {len(orphans)} rows point at unknown requisitions")
    primary_counts = (
        locations[locations["is_primary_location"]].groupby("usajobs_control_number").size()
    )
    without_primary = known - set(primary_counts.index)
    if without_primary or (primary_counts > 1).any():
        raise InputError("locations: every requisition needs exactly one primary location")


def load_inputs(
    config: GeneratorConfig,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
    project_id: str = DEFAULT_PROJECT_ID,
    dataset_prefix: str = DEFAULT_DATASET_PREFIX,
) -> RequisitionInputs:
    """Return validated requisitions and locations, from the cache unless ``refresh``."""
    inputs = None if refresh else read_cache(cache_dir)
    if inputs is None:
        inputs = fetch_from_bigquery(project_id, dataset_prefix)
        write_cache(inputs, cache_dir)
    requisitions = prepare_requisitions(inputs.requisitions, config)
    validate_locations(inputs.locations, requisitions)
    return RequisitionInputs(
        requisitions=requisitions, locations=inputs.locations, snapshot_at=inputs.snapshot_at
    )
