"""Small synthetic requisitions for generator tests (no BigQuery needed)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from generator.config import JOB_FUNCTIONS


def requisition_row(control_number: int, **overrides: Any) -> dict[str, Any]:
    """One requisition with every column inputs.py expects, overridable per test."""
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


def company_requisitions() -> pd.DataFrame:
    """A small company: every level, several job functions and all four units, 2017-2019.

    Single-level postings with pay rising ~15% per level and ~3% per year,
    enough for pay bands and a starting workforce.
    """
    rows: list[dict[str, Any]] = []
    units = ("SHIP", "INFO", "RSCH", "STRAT")
    functions = JOB_FUNCTIONS[:4]
    control_number = 1
    for level in range(1, 11):
        for copy in range(8):
            year = 2017 + copy % 3
            midpoint = 40000 * 1.15 ** (level - 1) * 1.03 ** (year - 2017)
            rows.append(
                requisition_row(
                    control_number,
                    business_unit_code=units[copy % len(units)],
                    job_function=functions[copy % len(functions)],
                    level_code=f"L{level}",
                    level_number=level,
                    level_max_code=f"L{level}",
                    is_people_manager=level >= 7 and copy == 0,
                    annual_minimum_salary=round(midpoint / 1.15),
                    annual_maximum_salary=round(midpoint * 1.15),
                    position_open_date=f"{year}-0{1 + copy % 9}-10",
                    position_close_date=f"{year}-0{1 + copy % 9}-25",
                    openings_to_fill=1 + copy % 2,
                )
            )
            control_number += 1
    return pd.DataFrame(rows)


def primary_locations(requisitions: pd.DataFrame) -> pd.DataFrame:
    control_numbers = requisitions["usajobs_control_number"].tolist()
    return pd.DataFrame(
        {
            "usajobs_control_number": control_numbers,
            "location_key": ["washington|dc|us"] * len(control_numbers),
            "location_sequence": [1] * len(control_numbers),
            "is_primary_location": [True] * len(control_numbers),
            "state": ["DC"] * len(control_numbers),
            "region": ["South Atlantic"] * len(control_numbers),
        }
    )
