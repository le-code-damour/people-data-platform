"""Recruiting: openings on each requisition, then applicants, stages, offers and hires.

A requisition is one posting; each has ``openings_to_fill`` openings, each with
its own approved date and its own time-to-fill clock. Whether an opening is
meant to be filled comes from the posting's real status:

- Filled: every opening is filled.
- Cancelled: none are.
- Open (still accepting applications when the data was pulled): none are yet;
  they stay in process when the data ends.
- Under review / Closed (outcome unknown): each opening fills with
  ``unknown_outcome_fill_probability``, except on postings opened on or after
  ``in_process_after``, which stay in process when the data ends.

On ordinary postings every opening is approved shortly before the posting
opens. Long-open postings (``long_open_days`` or more) approve their openings
in stages across the open window, like an evergreen requisition.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from generator.config import GeneratorConfig

STATUS_FILLED = "Filled"
STATUS_OPEN = "Open"
STATUSES_NEVER_FILLED = ("Cancelled", STATUS_OPEN)


def opening_id(control_number: int, sequence: int) -> str:
    """Stable opening key, e.g. 470248000-03."""
    return f"{control_number}-{sequence:02d}"


def build_openings(
    rng: np.random.Generator, requisitions: pd.DataFrame, config: GeneratorConfig
) -> pd.DataFrame:
    """One row per opening: IDs, approved date, staging flag and whether it gets filled."""
    counts = requisitions["openings_to_fill"].to_numpy(dtype=np.int64)
    row_positions = np.repeat(np.arange(len(requisitions)), counts)
    openings = requisitions.iloc[row_positions][
        [
            "usajobs_control_number",
            "business_unit_code",
            "job_function",
            "posting_audience",
            "requisition_status",
            "position_open_date",
            "position_close_date",
            "days_open",
            "openings_to_fill",
        ]
    ].reset_index(drop=True)
    openings["opening_sequence"] = (
        openings.groupby("usajobs_control_number").cumcount().to_numpy(dtype=np.int64) + 1
    )
    openings["opening_id"] = [
        opening_id(int(control), int(sequence))
        for control, sequence in zip(
            openings["usajobs_control_number"], openings["opening_sequence"], strict=True
        )
    ]

    # Approved dates: shortly before opening, or staged across a long-open window.
    low, high = config.requisitions.opening_approval_lead_days
    lead_days = rng.integers(int(low), int(high) + 1, len(openings))
    approved = openings["position_open_date"] - pd.to_timedelta(lead_days, unit="D")
    days_open = openings["days_open"].to_numpy(dtype=np.int64)
    staged = (days_open >= config.requisitions.long_open_days) & (
        openings["openings_to_fill"].to_numpy(dtype=np.int64) > 1
    )
    # Later openings on a staged posting get later, sorted approval points.
    stage_fraction = np.zeros(len(openings))
    staged_positions = np.flatnonzero(staged)
    if len(staged_positions):
        draws = pd.Series(rng.random(len(staged_positions)), index=staged_positions)
        groups = openings.loc[staged_positions, "usajobs_control_number"]
        ranked = draws.groupby(groups.to_numpy()).transform(lambda values: np.sort(values.to_numpy()))
        first_opening = openings.loc[staged_positions, "opening_sequence"].to_numpy() == 1
        stage_fraction[staged_positions] = np.where(first_opening, 0.0, ranked.to_numpy())
    stage_offset = pd.to_timedelta(np.round(stage_fraction * days_open).astype(np.int64), unit="D")
    openings["approved_date"] = (approved + stage_offset).where(
        ~staged, openings["position_open_date"] + stage_offset
    )
    openings["is_staged_approval"] = staged

    # Whether each opening is meant to be filled.
    status = openings["requisition_status"]
    unknown = ~status.eq(STATUS_FILLED) & ~status.isin(STATUSES_NEVER_FILLED)
    in_process = openings["position_open_date"] >= pd.Timestamp(config.window.in_process_after)
    fills_by_chance = rng.random(len(openings)) < config.requisitions.unknown_outcome_fill_probability
    openings["will_fill"] = status.eq(STATUS_FILLED) | (unknown & ~in_process & fills_by_chance)
    # Postings still accepting applications when the data was pulled are in process too.
    still_open = status.eq(STATUS_OPEN)
    openings["is_in_process_at_end"] = (unknown & in_process) | still_open
    return openings.drop(columns=["openings_to_fill"])
