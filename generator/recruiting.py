"""Postings, requisitions and evergreen roles.

A posting is one real USAJOBS announcement; candidates apply to it. Each of its
``openings_to_fill`` openings is a requisition: one approved position with its
own ID (e.g. 470248000-03), approved date and time-to-fill clock. Whether a
requisition is meant to be filled comes from the posting's real status:

- Filled: every requisition is filled.
- Cancelled: none are.
- Open (still accepting applications when the data was pulled): none are yet;
  they stay in process when the data ends.
- Under review / Closed (outcome unknown): each requisition fills with
  ``unknown_outcome_fill_probability``, except on postings opened on or after
  ``in_process_after``, which stay in process when the data ends.

On ordinary postings every requisition is approved shortly before the posting
opens. Long-open postings (``long_open_days`` or more) approve their
requisitions in stages across the open window.

An evergreen role is a chain of long-open postings for the same role (same
business unit, job series, level range and title), each reposted within
``evergreen_repost_window_days`` of the previous one's close. Candidates move
between the role's requisitions, across its postings, keeping one stage history.
Every other posting is a role of its own.

Exempt status is derived (the source has no FLSA field): hourly pay, entry levels,
and technician, assistant, clerical and student-trainee work below professional
levels are non-exempt. Recruiting desks split on it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from generator.config import GeneratorConfig

STATUS_FILLED = "Filled"
STATUS_OPEN = "Open"
STATUSES_NEVER_FILLED = ("Cancelled", STATUS_OPEN)

# Postings for the same evergreen role share all of these.
EVERGREEN_ROLE_KEYS: tuple[str, ...] = (
    "business_unit_code",
    "job_series_code",
    "level_code",
    "level_max_code",
    "position_title",
)


def requisition_id(control_number: int, sequence: int) -> str:
    """Stable requisition key, e.g. 470248000-03."""
    return f"{control_number}-{sequence:02d}"


def is_exempt(postings: pd.DataFrame, config: GeneratorConfig) -> pd.Series:
    """Whether each posting's job is exempt (see the module docstring)."""
    rule = config.exempt_status
    series = postings["job_series_code"].astype(str)
    technician_or_clerical = series.isin(rule.technician_and_clerical_series) | series.str.endswith(
        rule.student_trainee_series_suffix
    )
    non_exempt = (
        postings["salary_type"].eq(rule.hourly_salary_type)
        | postings["level_code"].isin(rule.non_exempt_levels)
        | (
            technician_or_clerical
            & postings["level_number"].le(rule.technician_and_clerical_max_level)
        )
    )
    return (~non_exempt).rename("is_exempt")


def build_requisitions(
    rng: np.random.Generator, postings: pd.DataFrame, config: GeneratorConfig
) -> pd.DataFrame:
    """One row per requisition: IDs, approved date, staging flag, exempt status, will it fill."""
    postings = postings.assign(is_exempt=is_exempt(postings, config).to_numpy())
    counts = postings["openings_to_fill"].to_numpy(dtype=np.int64)
    row_positions = np.repeat(np.arange(len(postings)), counts)
    requisitions = postings.iloc[row_positions][
        [
            "usajobs_control_number",
            "business_unit_code",
            "job_function",
            "level_code",
            "is_exempt",
            "posting_audience",
            "requisition_status",
            "position_open_date",
            "position_close_date",
            "days_open",
            "openings_to_fill",
        ]
    ].reset_index(drop=True)
    requisitions["requisition_sequence"] = (
        requisitions.groupby("usajobs_control_number").cumcount().to_numpy(dtype=np.int64) + 1
    )
    requisitions["requisition_id"] = [
        requisition_id(int(control), int(sequence))
        for control, sequence in zip(
            requisitions["usajobs_control_number"],
            requisitions["requisition_sequence"],
            strict=True,
        )
    ]

    # Approved dates: shortly before opening, or staged across a long-open window.
    low, high = config.requisitions.opening_approval_lead_days
    lead_days = rng.integers(int(low), int(high) + 1, len(requisitions))
    approved = requisitions["position_open_date"] - pd.to_timedelta(lead_days, unit="D")
    days_open = requisitions["days_open"].to_numpy(dtype=np.int64)
    staged = (days_open >= config.requisitions.long_open_days) & (
        requisitions["openings_to_fill"].to_numpy(dtype=np.int64) > 1
    )
    # Later requisitions on a staged posting get later, sorted approval points.
    stage_fraction = np.zeros(len(requisitions))
    staged_positions = np.flatnonzero(staged)
    if len(staged_positions):
        draws = pd.Series(rng.random(len(staged_positions)), index=staged_positions)
        groups = requisitions.loc[staged_positions, "usajobs_control_number"]
        ranked = draws.groupby(groups.to_numpy()).transform(
            lambda values: np.sort(values.to_numpy())
        )
        first = requisitions.loc[staged_positions, "requisition_sequence"].to_numpy() == 1
        stage_fraction[staged_positions] = np.where(first, 0.0, ranked.to_numpy())
    stage_offset = pd.to_timedelta(np.round(stage_fraction * days_open).astype(np.int64), unit="D")
    requisitions["approved_date"] = (approved + stage_offset).where(
        ~staged, requisitions["position_open_date"] + stage_offset
    )
    requisitions["is_staged_approval"] = staged

    # Whether each requisition is meant to be filled.
    status = requisitions["requisition_status"]
    unknown = ~status.eq(STATUS_FILLED) & ~status.isin(STATUSES_NEVER_FILLED)
    in_process = requisitions["position_open_date"] >= pd.Timestamp(config.window.in_process_after)
    fills_by_chance = (
        rng.random(len(requisitions)) < config.requisitions.unknown_outcome_fill_probability
    )
    requisitions["will_fill"] = status.eq(STATUS_FILLED) | (unknown & ~in_process & fills_by_chance)
    # Postings still accepting applications when the data was pulled are in process too.
    requisitions["is_in_process_at_end"] = (unknown & in_process) | status.eq(STATUS_OPEN)
    return requisitions.drop(columns=["openings_to_fill"])


def assign_evergreen_roles(postings: pd.DataFrame, config: GeneratorConfig) -> pd.Series:
    """Evergreen role ID per posting (e.g. 'EG-470248000', named for its first posting).

    Null for ordinary postings. Long-open postings with the same role keys join one role
    when each opens within ``evergreen_repost_window_days`` of the previous one's close.
    """
    long_open = postings[postings["days_open"] >= config.requisitions.long_open_days]
    ordered = long_open.sort_values(["position_open_date", "usajobs_control_number"])
    keys = [ordered[key] for key in EVERGREEN_ROLE_KEYS]
    previous_close = ordered.groupby(keys, sort=False, dropna=False)["position_close_date"].shift()
    gap_days = (ordered["position_open_date"] - previous_close).dt.days
    starts_role = gap_days.isna() | (gap_days > config.requisitions.evergreen_repost_window_days)
    chain = starts_role.astype(np.int64).groupby(keys, sort=False, dropna=False).cumsum()
    first_control = ordered.groupby([*keys, chain], sort=False, dropna=False)[
        "usajobs_control_number"
    ].transform("first")
    roles = pd.Series(None, index=postings.index, dtype=object, name="evergreen_role_id")
    roles.loc[ordered.index] = ("EG-" + first_control.astype(str)).to_numpy()
    return roles
