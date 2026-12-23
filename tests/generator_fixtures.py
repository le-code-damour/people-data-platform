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


def recruiting_postings() -> pd.DataFrame:
    """``company_requisitions`` plus postings that exercise roles, statuses and moves.

    - 9001-9003: one evergreen role (long-open, same unit/series/levels/title, reposted
      within 6 months), several openings each; 9003 opens before 9002 closes.
    - 9004: long-open, same keys but a different title (a different role).
    - 9005: long-open, same title, reposted more than 6 months after 9003 (a new role).
    - 9006: an ordinary posting with 6 openings (moves within one posting).
    - 9007: still accepting applications when the data ends (Open).
    - 9008: cancelled, 4 openings.
    """
    evergreen = {
        "business_unit_code": "SHIP",
        "job_series_code": "0801",
        "level_code": "L5",
        "level_number": 5,
        "level_max_code": "L6",
        "position_title": "General Engineer",
        "posting_audience": "Open",
    }
    extra = [
        requisition_row(
            9001,
            **evergreen,
            openings_to_fill=6,
            position_open_date="2019-01-02",
            position_close_date="2019-09-30",
            days_open=271,
        ),
        requisition_row(
            9002,
            **evergreen,
            openings_to_fill=5,
            position_open_date="2019-12-01",
            position_close_date="2020-07-31",
            days_open=243,
        ),
        requisition_row(
            9003,
            **evergreen,
            openings_to_fill=4,
            position_open_date="2020-07-01",
            position_close_date="2021-01-31",
            days_open=214,
        ),
        requisition_row(
            9004,
            **{**evergreen, "position_title": "Systems Engineer"},
            openings_to_fill=3,
            position_open_date="2019-02-01",
            position_close_date="2019-10-01",
            days_open=242,
        ),
        requisition_row(
            9005,
            **evergreen,
            openings_to_fill=3,
            position_open_date="2022-01-03",
            position_close_date="2022-08-01",
            days_open=210,
        ),
        requisition_row(
            9006,
            business_unit_code="INFO",
            job_function="Technology",
            job_series_code="2210",
            position_title="IT Specialist",
            openings_to_fill=6,
            position_open_date="2021-04-01",
            position_close_date="2021-04-20",
            days_open=19,
        ),
        requisition_row(
            9007,
            business_unit_code="RSCH",
            requisition_status="Open",
            is_outcome_known=False,
            is_filled=None,
            position_open_date="2026-12-01",
            position_close_date="2027-02-01",
            days_open=62,
        ),
        requisition_row(
            9008,
            business_unit_code="STRAT",
            requisition_status="Cancelled",
            is_filled=False,
            openings_to_fill=4,  # enough applicants that some reach the offer point
            position_open_date="2020-05-01",
            position_close_date="2020-05-20",
            days_open=19,
        ),
    ]
    return pd.concat([company_requisitions(), pd.DataFrame(extra)], ignore_index=True)
