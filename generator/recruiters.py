"""Recruiting teams, their size over time, and who works each requisition.

Each business unit has one recruiting team with a recruiting manager. The
team's size follows the unit's hiring volume year by year: enough recruiters
to carry ``open_requisitions_per_recruiter`` open requisitions each (Gem's 14).
Recruiters leave at the company's annual separation rate and are replaced;
when volume falls, the excess are let go at the start of the year. PE7's
recruiters stay for the whole window.

Requisitions are assigned when approved, to the active recruiter in the unit
carrying the fewest open requisitions. All requisitions on one posting share a
recruiter, and so does an evergreen role across its postings. When a recruiter
leaves, their open requisitions move to the least-loaded remaining recruiter
(a recorded reassignment).

How long a requisition stays open for workload purposes is estimated before
the funnel runs: from its approved date to the posting's close plus the job
function's average days to hire. Recruiters hired after the start date have no
``worker_id`` yet; the monthly workforce simulation creates their HRIS records.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd

from generator.config import GeneratorConfig

IntArray = npt.NDArray[np.int64]

ROLE_RECRUITER = "Recruiter"
ROLE_RECRUITING_MANAGER = "Recruiting manager"
END_LEFT = "Left the company"
END_LET_GO = "Let go"
ASSIGNED = "Assigned"
REASSIGNED = "Reassigned"
# Days between a recruiter leaving and their replacement starting.
REPLACEMENT_LAG_DAYS = (30, 90)
# New recruiters (growth) start within this many days of January 1.
YEAR_START_SPREAD_DAYS = 60


def recruiter_id(number: int) -> str:
    """ATS user ID, e.g. U0007 (ATS IDs differ from HRIS worker IDs)."""
    return f"U{number:04d}"


@dataclass(frozen=True)
class RecruiterPlan:
    recruiters: pd.DataFrame
    """One row per recruiter or recruiting manager: unit, dates, end reason, PE7 flag."""
    assignments: pd.DataFrame
    """One row per requisition assignment or reassignment, with its date."""
    team_size: pd.DataFrame
    """Per unit and year: average open requisitions and recruiters needed."""


def _days(dates: pd.Series) -> IntArray:
    return dates.to_numpy(dtype="datetime64[D]").astype(np.int64)


def expected_open_days(
    requisitions: pd.DataFrame, config: GeneratorConfig
) -> tuple[IntArray, IntArray]:
    """Estimated (first, last) day each requisition is open, for workload."""
    start = _days(requisitions["approved_date"])
    close = np.maximum(_days(requisitions["position_close_date"]), start)
    days_to_hire = (
        requisitions["job_function"]
        .map(config.stage_days.total_by_job_function)
        .to_numpy()
        .astype(np.int64)
    )
    return start, close + days_to_hire


def recruiters_needed(requisitions: pd.DataFrame, config: GeneratorConfig) -> pd.DataFrame:
    """Average open requisitions per unit and year, and the recruiters that takes (at least 1)."""
    start, end = expected_open_days(requisitions, config)
    first_year, last_year = config.window.start.year, config.window.end.year
    months = pd.date_range(config.window.start, config.window.end, freq="MS")
    month_days = months.to_numpy(dtype="datetime64[D]").astype(np.int64)
    rows = []
    units = requisitions["business_unit_code"].to_numpy()
    for unit in sorted(set(units)):
        in_unit = units == unit
        starts = np.sort(start[in_unit])
        ends = np.sort(end[in_unit])
        open_count = np.searchsorted(starts, month_days, side="right") - np.searchsorted(
            ends, month_days, side="right"
        )
        by_year = pd.Series(open_count, index=months.year).groupby(level=0).mean()
        for year in range(first_year, last_year + 1):
            average = float(by_year.get(year, 0.0))
            needed = max(1, round(average / config.recruiters.open_requisitions_per_recruiter))
            rows.append(
                {
                    "business_unit_code": unit,
                    "year": year,
                    "average_open_requisitions": average,
                    "recruiters_needed": needed,
                }
            )
    return pd.DataFrame(rows)


@dataclass
class _Recruiter:
    number: int
    unit: str
    role: str
    start: int
    end: int | None = None
    end_reason: str | None = None
    is_pe7: bool = False
    worker_id: str | None = None
    open_ends: list[int] = field(default_factory=list)  # heap of open requisitions' end days
    groups: set[str] = field(default_factory=set)

    def active_on(self, day: int) -> bool:
        return self.start <= day and (self.end is None or self.end > day)

    def load_on(self, day: int) -> int:
        while self.open_ends and self.open_ends[0] <= day:
            heapq.heappop(self.open_ends)
        return len(self.open_ends)


def _staff_unit(
    rng: np.random.Generator,
    unit: str,
    needed_by_year: dict[int, int],
    pe7_count: int,
    config: GeneratorConfig,
    numbers: list[int],
) -> list[_Recruiter]:
    """Recruiters for one unit across the window (dates as day numbers)."""
    window_start = int(np.datetime64(config.window.start, "D").astype(np.int64))
    window_end = int(np.datetime64(config.window.end, "D").astype(np.int64))
    annual_rate = config.exits.annual_rate

    def new_recruiter(start: int, is_pe7: bool = False) -> _Recruiter:
        numbers[0] += 1
        return _Recruiter(numbers[0], unit, ROLE_RECRUITER, start, is_pe7=is_pe7)

    first_year = config.window.start.year
    team = [
        new_recruiter(window_start, is_pe7=index < pe7_count)
        for index in range(max(needed_by_year[first_year], pe7_count))
    ]
    for year in sorted(needed_by_year):
        year_start = int(np.datetime64(f"{year}-01-01", "D").astype(np.int64))
        year_end = min(int(np.datetime64(f"{year}-12-31", "D").astype(np.int64)), window_end)
        target = max(needed_by_year[year], pe7_count)
        if year != first_year:
            current = [r for r in team if r.end is None]
            for _ in range(target - len(current)):
                offset = int(rng.integers(0, YEAR_START_SPREAD_DAYS + 1))
                team.append(new_recruiter(year_start + offset))
            removable = [r for r in current if not r.is_pe7]
            excess = len(current) - target
            if excess > 0:
                for index in rng.choice(len(removable), size=excess, replace=False):
                    leaving = removable[int(index)]
                    leaving.end = max(
                        leaving.start + 1,
                        year_start + int(rng.integers(0, YEAR_START_SPREAD_DAYS + 1)),
                    )
                    leaving.end_reason = END_LET_GO
        # Departures during the year, each replaced after a lag.
        for recruiter in [r for r in team if r.end is None and not r.is_pe7]:
            if rng.random() < annual_rate:
                earliest = max(recruiter.start + 1, year_start)
                if earliest >= year_end:
                    continue
                leave_day = int(rng.integers(earliest, year_end + 1))
                recruiter.end = leave_day
                recruiter.end_reason = END_LEFT
                lag = int(rng.integers(REPLACEMENT_LAG_DAYS[0], REPLACEMENT_LAG_DAYS[1] + 1))
                if leave_day + lag <= window_end:
                    team.append(new_recruiter(leave_day + lag))
    return team


def plan_recruiters(
    rng: np.random.Generator,
    requisitions: pd.DataFrame,
    config: GeneratorConfig,
    workers: pd.DataFrame | None = None,
) -> RecruiterPlan:
    """Staff each unit's recruiting team and assign every requisition.

    ``requisitions`` needs ``evergreen_role_id`` (null for ordinary postings).
    ``workers`` (the starting workforce) supplies worker IDs for the recruiters and
    recruiting managers on the team at the start; People-function employees of the unit.
    """
    team_size = recruiters_needed(requisitions, config)
    numbers = [0]
    window_start = int(np.datetime64(config.window.start, "D").astype(np.int64))
    staff: list[_Recruiter] = []
    for unit, unit_rows in team_size.groupby("business_unit_code"):
        needed = dict(
            zip(
                unit_rows["year"].astype(int),
                unit_rows["recruiters_needed"].astype(int),
                strict=True,
            )
        )
        pe7_count = config.planted_effects.pe7_recruiters_by_unit.get(str(unit), 0)
        numbers[0] += 1
        staff.append(_Recruiter(numbers[0], str(unit), ROLE_RECRUITING_MANAGER, window_start))
        staff.extend(_staff_unit(rng, str(unit), needed, pe7_count, config, numbers))
    if workers is not None:
        _link_starting_staff(rng, staff, workers, window_start)

    assignments = _assign(rng, requisitions, staff, config)
    recruiters = pd.DataFrame(
        {
            "recruiter_id": [recruiter_id(r.number) for r in staff],
            "business_unit_code": [r.unit for r in staff],
            "role": [r.role for r in staff],
            "worker_id": pd.array([r.worker_id for r in staff], dtype="string"),
            "start_date": _to_dates([r.start for r in staff]),
            "end_date": _to_dates([r.end for r in staff]),
            "end_reason": [r.end_reason for r in staff],
            "is_pe7": [r.is_pe7 for r in staff],
        }
    )
    return RecruiterPlan(recruiters=recruiters, assignments=assignments, team_size=team_size)


def _to_dates(days: list[int | None]) -> pd.Series:
    values = np.array([np.iinfo(np.int64).min if d is None else d for d in days], dtype=np.int64)
    dates = values.astype("datetime64[D]").astype("datetime64[ns]")
    return pd.Series(np.where(values == np.iinfo(np.int64).min, np.datetime64("NaT", "ns"), dates))


def _link_starting_staff(
    rng: np.random.Generator, staff: list[_Recruiter], workers: pd.DataFrame, window_start: int
) -> None:
    """Give the team on the start date worker IDs from the unit's People-function employees."""
    people = workers[workers["job_function"].eq("People")]
    for unit in sorted({r.unit for r in staff}):
        in_unit = people[people["business_unit_code"].eq(unit)]
        for role, pool in (
            (ROLE_RECRUITING_MANAGER, in_unit[in_unit["is_people_manager"]]),
            (ROLE_RECRUITER, in_unit[~in_unit["is_people_manager"]]),
        ):
            starting = [
                r for r in staff if r.unit == unit and r.role == role and r.start == window_start
            ]
            chosen = rng.permutation(pool["worker_id"].to_numpy())[: len(starting)]
            for recruiter, worker in zip(starting, chosen, strict=False):
                recruiter.worker_id = str(worker)


def _assign(
    rng: np.random.Generator,
    requisitions: pd.DataFrame,
    staff: list[_Recruiter],
    config: GeneratorConfig,
) -> pd.DataFrame:
    """Assign requisitions by group (posting or evergreen role); reassign on departures."""
    start, end = expected_open_days(requisitions, config)
    group_of = (
        requisitions["evergreen_role_id"]
        .fillna(requisitions["usajobs_control_number"].astype(str))
        .to_numpy(dtype=object)
    )
    frame = pd.DataFrame(
        {
            "group": group_of,
            "unit": requisitions["business_unit_code"].to_numpy(),
            "requisition_id": requisitions["requisition_id"].to_numpy(),
            "start": start,
            "end": end,
        }
    ).sort_values(["start", "requisition_id"])
    members = {
        str(group): rows[["requisition_id", "start", "end"]].to_numpy(dtype=object)
        for group, rows in frame.groupby("group", sort=False)
    }
    group_start = frame.groupby("group", sort=False)["start"].min()
    group_unit = frame.groupby("group", sort=False)["unit"].first()
    recruiters = [r for r in staff if r.role == ROLE_RECRUITER]
    by_unit: dict[str, list[_Recruiter]] = {}
    for recruiter in recruiters:
        by_unit.setdefault(recruiter.unit, []).append(recruiter)

    # Events: departures (kind 0) before group arrivals (kind 1) on the same day.
    events: list[tuple[int, int, str]] = [
        (int(r.end), 0, recruiter_id(r.number)) for r in recruiters if r.end is not None
    ]
    events += [(int(day), 1, str(group)) for group, day in group_start.items()]
    events.sort()
    lookup = {recruiter_id(r.number): r for r in recruiters}
    owner: dict[str, _Recruiter] = {}
    rows: list[tuple[str, str, int, str]] = []

    def pick(unit: str, day: int, excluding: _Recruiter | None = None) -> _Recruiter:
        candidates = [r for r in by_unit[unit] if r.active_on(day) and r is not excluding]
        if not candidates:  # gap between a departure and a replacement: next to start
            later = [r for r in by_unit[unit] if r.start > day and r is not excluding]
            candidates = [min(later, key=lambda r: r.start)] if later else by_unit[unit][:1]
        loads = np.array([r.load_on(day) for r in candidates])
        lightest = np.flatnonzero(loads == loads.min())
        return candidates[int(lightest[int(rng.integers(len(lightest)))])]

    for day, kind, key in events:
        if kind == 1:
            recruiter = pick(str(group_unit[key]), day)
            owner[key] = recruiter
            recruiter.groups.add(key)
            for requisition, req_start, req_end in members[key]:
                heapq.heappush(recruiter.open_ends, int(req_end))
                rows.append(
                    (str(requisition), recruiter_id(recruiter.number), int(req_start), ASSIGNED)
                )
            continue
        leaving = lookup[key]
        for group in sorted(leaving.groups):
            still_open = [m for m in members[group] if int(m[2]) > day]
            if not still_open:
                continue
            successor = pick(leaving.unit, day, excluding=leaving)
            owner[group] = successor
            successor.groups.add(group)
            for requisition, req_start, req_end in still_open:
                heapq.heappush(successor.open_ends, int(req_end))
                rows.append(
                    (
                        str(requisition),
                        recruiter_id(successor.number),
                        max(day, int(req_start)),
                        REASSIGNED,
                    )
                )
        leaving.groups.clear()

    assignments = pd.DataFrame(rows, columns=["requisition_id", "recruiter_id", "day", "reason"])
    assignments["assigned_date"] = (
        assignments["day"].to_numpy(dtype=np.int64).astype("datetime64[D]").astype("datetime64[ns]")
    )
    return (
        assignments.drop(columns=["day"])
        .sort_values(["requisition_id", "assigned_date"])
        .reset_index(drop=True)
    )


def first_recruiter_by_requisition(plan: RecruiterPlan) -> pd.DataFrame:
    """Each requisition's first recruiter and whether that recruiter is one of PE7's."""
    first = plan.assignments[plan.assignments["reason"].eq(ASSIGNED)][
        ["requisition_id", "recruiter_id"]
    ]
    is_pe7 = plan.recruiters.set_index("recruiter_id")["is_pe7"]
    return first.assign(is_pe7_recruiter=first["recruiter_id"].map(is_pe7).astype(bool))
