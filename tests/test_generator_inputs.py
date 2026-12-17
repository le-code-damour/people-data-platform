"""Tests for the requisition snapshot: validation, derived columns and the local cache."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from generator.config import GeneratorConfig, load_config
from generator.inputs import (
    REQUISITION_COLUMNS,
    InputError,
    RequisitionInputs,
    _locations_query,
    _requisitions_query,
    prepare_requisitions,
    read_cache,
    validate_locations,
    write_cache,
)


@pytest.fixture(scope="module")
def config() -> GeneratorConfig:
    return load_config()


def _requisition(control_number: int, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "usajobs_control_number": control_number,
        "business_unit_code": "SHIP",
        "position_title": "General Engineer",
        "job_series_code": "0801",
        "job_function": "Engineering",
        "job_family": "General & Systems Engineering",
        "level_code": "L5",
        "level_number": 5,
        "level_max_code": "L6",
        "is_people_manager": False,
        "pay_plan": "GS",
        "grade_min": 11,
        "grade_max": 12,
        "salary_type": "Per Year",
        "annual_minimum_salary": 80000.0,
        "annual_maximum_salary": 120000.0,
        "posting_audience": "Restricted",
        "has_veteran_program": False,
        "has_military_spouse_program": False,
        "clearance_level_name": "Secret",
        "openings_to_fill": 1,
        "openings_source": "posted",
        "requisition_status": "Filled",
        "is_outcome_known": True,
        "is_filled": True,
        "primary_location_key": "washington|dc|us",
        "primary_state": "DC",
        "primary_region": "South Atlantic",
        "location_count": 1,
        "position_open_date": "2022-03-01",
        "position_close_date": "2022-03-15",
        "days_open": 14,
    }
    row.update(overrides)
    return row


def _frame(*rows: dict[str, Any]) -> pd.DataFrame:
    units = [
        _requisition(9001, business_unit_code="RSCH"),
        _requisition(9002, business_unit_code="STRAT"),
    ]
    frame = pd.DataFrame([*rows, *units])
    assert set(REQUISITION_COLUMNS) <= set(frame.columns)
    return frame


def _locations(*control_numbers: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "usajobs_control_number": list(control_numbers),
            "location_key": ["washington|dc|us"] * len(control_numbers),
            "location_sequence": [1] * len(control_numbers),
            "is_primary_location": [True] * len(control_numbers),
            "state": ["DC"] * len(control_numbers),
            "region": ["South Atlantic"] * len(control_numbers),
        }
    )


def test_prepare_adds_derived_columns(config: GeneratorConfig) -> None:
    prepared = prepare_requisitions(
        _frame(
            _requisition(1),
            _requisition(2, clearance_level_name="TS/SCI", level_max_code="L5"),
            _requisition(3, clearance_level_name="None", annual_minimum_salary=None),
        ),
        config,
    ).set_index("usajobs_control_number")
    assert prepared.loc[1, "level_span"] == 1
    assert prepared.loc[2, "level_span"] == 0
    assert prepared.loc[2, "clearance_process"] == "Top Secret"
    assert pd.isna(prepared.loc[3, "clearance_process"])
    assert not prepared.loc[3, "has_salary_range"]
    assert pd.api.types.is_datetime64_any_dtype(prepared["position_open_date"])


def test_top_level_below_entry_level_is_clamped(config: GeneratorConfig) -> None:
    prepared = prepare_requisitions(_frame(_requisition(1, level_max_code="L4")), config)
    first = prepared.iloc[0]
    assert first["level_max_number"] == 5
    assert first["level_span"] == 0


def test_unknown_outcome_may_have_null_is_filled(config: GeneratorConfig) -> None:
    row = _requisition(
        1,
        requisition_status="Under review - outcome unknown",
        is_outcome_known=False,
        is_filled=None,
    )
    assert len(prepare_requisitions(_frame(row), config)) == 3


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"job_function": "Marketing"}, "job_function: unexpected values"),
        ({"clearance_level_name": "Q"}, "clearance_level_name: unexpected values"),
        ({"is_filled": None}, "is_filled is null on a posting with a known outcome"),
        ({"openings_to_fill": 0}, "openings_to_fill must be at least 1"),
        ({"position_close_date": "2022-02-01"}, "closes before it opens"),
        ({"level_code": None}, "nulls in required columns"),
    ],
)
def test_invalid_requisitions_are_rejected(
    config: GeneratorConfig, overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(InputError, match=message):
        prepare_requisitions(_frame(_requisition(1, **overrides)), config)


def test_duplicate_requisitions_are_rejected(config: GeneratorConfig) -> None:
    with pytest.raises(InputError, match="not unique"):
        prepare_requisitions(_frame(_requisition(1), _requisition(1)), config)


def test_planted_effect_units_must_exist(config: GeneratorConfig) -> None:
    frame = pd.DataFrame([_requisition(1), _requisition(2, business_unit_code="RSCH")])
    with pytest.raises(InputError, match="'STRAT' has no requisitions"):
        prepare_requisitions(frame, config)


def test_locations_need_one_primary_per_requisition() -> None:
    requisitions = _frame(_requisition(1))
    validate_locations(_locations(1, 9001, 9002), requisitions)
    with pytest.raises(InputError, match="exactly one primary"):
        validate_locations(_locations(1, 9001), requisitions)
    with pytest.raises(InputError, match="unknown requisitions"):
        validate_locations(_locations(1, 9001, 9002, 77), requisitions)


def test_cache_round_trip(tmp_path: Path, config: GeneratorConfig) -> None:
    inputs = RequisitionInputs(
        requisitions=_frame(_requisition(1)),
        locations=_locations(1, 9001, 9002),
        snapshot_at=datetime(2026, 12, 17, tzinfo=UTC),
    )
    write_cache(inputs, tmp_path)
    cached = read_cache(tmp_path)
    assert cached is not None
    assert cached.snapshot_at == inputs.snapshot_at
    assert len(prepare_requisitions(cached.requisitions, config)) == 3
    assert read_cache(tmp_path / "missing") is None


def test_queries_read_the_dbt_models() -> None:
    assert "`p.dev_intermediate.int_postings__mapped`" in _requisitions_query("p", "dev")
    locations_query = _locations_query("p", "dev")
    assert "`p.dev_marts.bridge_requisition_locations`" in locations_query
    assert "`p.dev_marts.dim_location`" in locations_query
