"""The monthly workforce simulation (HRIS): hires, exits, promotions, transfers, merit, seats.

Starting from the starting workforce on the window's start date, each month:

1. **Hiring managers:** requisitions approved this month get a hiring manager from the
   reporting tree (a people manager in the unit and job function, senior to the opening).
   When a hiring manager leaves, their open requisitions go to their own manager until
   someone fills the seat, then to the new seat holder.
2. **Starts:** external hires who start this month become employees (or come back:
   rehires). Supervisory hires take a vacant seat in their unit and function, split a
   team larger than ``split_team_above`` (only while fewer than
   ``split_max_manager_share`` of employees manage people), or start as team leads. Others report to the
   requisition's hiring manager (or a manager with room in the same unit and family).
3. **Merit** (April): eligible if hired by Dec 31 of the prior year, prorated by months
   employed in the prior year; a share gets no increase.
4. **Exits:** monthly hazards by type (voluntary, involuntary, other) with the approved
   modifiers and the planted effects (PE1, PE2, PE3, PE6), scaled each month so the active
   population's total matches the annual rate times the JOLTS quits shape: planted effects
   move exits between groups without raising the company's rate. Someone who starts
   mid-month carries those days into the next month's chance. PE5 is a reduction in
   force in one month, on top. Recruiters linked to employees leave on their recruiting
   plan's end dates instead.
   Every action dated within a month runs in date order, so no event follows an exit.
5. **Promotions** in place (monthly chance by level, minimum months in level).
6. **Transfers** (lateral: manager, location or business unit).
7. **Seats:** team leads take vacant seats or split large teams; seats vacant longer than
   ``vacant_seat_fallback_days`` are filled by promoting a team member or folded into
   managers in the same unit and job family, then function.

Internal candidates and fills, and records for recruiters hired after the start, come in
a later step.
"""

from __future__ import annotations

import calendar
import math
from collections.abc import Callable, Hashable, Iterator
from dataclasses import dataclass, field
from datetime import date
from functools import partial
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from generator.config import GeneratorConfig
from generator.pay import PayBands
from generator.people import (
    draw_ages,
    draw_gender_and_ethnicity,
    draw_names,
    minimum_ages_for_levels,
    work_emails,
    worker_id,
)
from generator.recruiters import END_LEFT
from generator.simulate_recruiting import RecruitingResult
from generator.workforce import StartingWorkforce, draw_work_arrangements

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

ROLE_INDIVIDUAL = "Individual contributor"
ROLE_MANAGER = "People manager"
ROLE_TEAM_LEAD = "Team lead"

EXIT_VOLUNTARY = "Voluntary"
EXIT_INVOLUNTARY = "Involuntary"
EXIT_OTHER = "Other"
REASON_RESIGNATION = "Resignation"
REASON_POSITION_ELIMINATED = "Position eliminated"
REASON_DISMISSAL = "Dismissal"
REASON_RIF = "Reduction in force"
REASON_RETIREMENT = "Retirement"
REASON_OTHER = "Death, disability or other"
LAYOFF_REASONS = (REASON_POSITION_ELIMINATED, REASON_RIF)
RETIREMENT_AGE = 55  # "other" exits at or above this age are retirements (other_by_age bands)

ACTION_START = "Starting record"
ACTION_HIRE = "Hire"
ACTION_REHIRE = "Rehire"
ACTION_TERMINATION = "Termination"
ACTION_PROMOTION = "Promotion"
ACTION_TRANSFER = "Transfer"
ACTION_PAY = "Pay change"
ACTION_MANAGER = "Manager change"
ACTION_ROLE = "Role change"

HM_ASSIGNED = "Assigned"
HM_MANAGER_LEFT = "Hiring manager left"
HM_SEAT_FILLED = "Seat filled"
HM_TEAM_FOLDED = "Team folded"

ORDER_EXIT, ORDER_HIRING_MANAGER, ORDER_START, ORDER_PROMOTION, ORDER_TRANSFER = range(5)
PE5_DAY_OF_MONTH = 15  # the reduction in force takes effect mid-month
DAYS_PER_MONTH = 365.25 / 12
NO_DAY = -(10**9)


@dataclass(frozen=True)
class WorkforceHistory:
    workers: pd.DataFrame
    """One row per worker record: attributes and status at the end of the data."""
    job_history: pd.DataFrame
    """One row per effective-dated event (starting record, hire, promotion, transfer, ...)."""
    terminations: pd.DataFrame
    hiring_managers: pd.DataFrame
    """One row per hiring manager assignment of a requisition (assigned, reassigned)."""
    monthly_headcount: pd.DataFrame
    """Per month and business unit: start, hires, exits, transfers in and out, end."""
    ground_truth: dict[str, pd.DataFrame]


def _day(value: Any) -> int:
    return int(np.datetime64(pd.Timestamp(value).date(), "D").astype(np.int64))


def _records(frame: pd.DataFrame) -> Iterator[Any]:
    """Rows as named tuples (typed loosely: column types vary)."""
    return frame.itertuples(index=False)


def _objects(capacity: int) -> npt.NDArray[np.object_]:
    return np.empty(capacity, dtype=object)


def _dates(days: list[int] | IntArray) -> pd.Series:
    values = np.asarray(days, dtype=np.int64)
    missing = values == NO_DAY
    out = np.where(missing, 0, values).astype("datetime64[D]").astype("datetime64[ns]")
    out[missing] = np.datetime64("NaT", "ns")
    return pd.Series(out)


@dataclass(frozen=True)
class _Drawn:
    """A hire's attributes drawn at the start of their month."""

    gender: object
    ethnicity: object
    first_name: object
    last_name: object
    age: float
    arrangement: str
    rehire: bool


def _month_end(day: int) -> int:
    value = np.datetime64(day, "D").astype("datetime64[M]") + np.timedelta64(1, "M")
    return int(value.astype("datetime64[D]").astype(np.int64)) - 1


@dataclass
class _Vacancy:
    unit: str
    function: str
    family: str
    level: int
    parent: int
    members: set[int]
    opened: int
    requisitions: set[str] = field(default_factory=set)


class _Roster:
    """Employees as growable arrays (one row per worker record) plus team indexes."""

    def __init__(self, capacity: int) -> None:
        self.size = 0
        self.capacity = capacity
        self.worker_id = _objects(capacity)
        self.unit, self.function, self.family, self.series = (
            _objects(capacity),
            _objects(capacity),
            _objects(capacity),
            _objects(capacity),
        )
        self.location, self.state, self.region = (
            _objects(capacity),
            _objects(capacity),
            _objects(capacity),
        )
        self.arrangement, self.clearance, self.role = (
            _objects(capacity),
            _objects(capacity),
            _objects(capacity),
        )
        self.gender, self.ethnicity, self.first_name, self.last_name = (
            _objects(capacity),
            _objects(capacity),
            _objects(capacity),
            _objects(capacity),
        )
        self.exit_type, self.exit_reason, self.source = (
            _objects(capacity),
            _objects(capacity),
            _objects(capacity),
        )
        self.level = np.zeros(capacity, dtype=np.int64)
        self.salary = np.zeros(capacity, dtype=np.float64)
        self.manager = np.full(capacity, -1, dtype=np.int64)
        self.active = np.zeros(capacity, dtype=bool)
        self.hire_day = np.full(capacity, NO_DAY, dtype=np.int64)
        self.original_hire_day = np.full(capacity, NO_DAY, dtype=np.int64)
        self.birth_day = np.zeros(capacity, dtype=np.int64)
        self.level_since = np.zeros(capacity, dtype=np.int64)
        self.last_promotion = np.full(capacity, NO_DAY, dtype=np.int64)
        self.exit_day = np.full(capacity, NO_DAY, dtype=np.int64)
        self.referral_hire = np.zeros(capacity, dtype=bool)
        self.supervisory_hire = np.zeros(capacity, dtype=bool)
        self.exempt = np.zeros(capacity, dtype=bool)  # company and unit heads
        self.recruiter_end = np.full(capacity, NO_DAY, dtype=np.int64)
        self.recruiter_end_reason = _objects(capacity)
        self.manager_effect = np.ones(capacity, dtype=np.float64)
        self.pe6 = np.zeros(capacity, dtype=bool)
        self.carry_days = np.zeros(capacity, dtype=np.int64)  # exposure from a part start month
        self.reports: dict[int, set[int]] = {}
        self.managers_by_function: dict[tuple[str, str], set[int]] = {}
        self.managers_by_family: dict[tuple[str, str], set[int]] = {}

    def add(self) -> int:
        if self.size >= self.capacity:
            raise RuntimeError("roster capacity exceeded")
        row = self.size
        self.size += 1
        return row

    def team_size(self, row: int) -> int:
        return len(self.reports.get(row, ()))

    def set_manager(self, row: int, new_manager: int) -> None:
        old = int(self.manager[row])
        if old >= 0:
            self.reports.get(old, set()).discard(row)
        self.manager[row] = new_manager
        if new_manager >= 0:
            self.reports.setdefault(new_manager, set()).add(row)

    def make_manager(self, row: int) -> None:
        self.role[row] = ROLE_MANAGER
        self.reports.setdefault(row, set())
        self.managers_by_function.setdefault((self.unit[row], self.function[row]), set()).add(row)
        self.managers_by_family.setdefault((self.unit[row], self.family[row]), set()).add(row)

    def drop_manager(self, row: int) -> None:
        self.managers_by_function.get((self.unit[row], self.function[row]), set()).discard(row)
        self.managers_by_family.get((self.unit[row], self.family[row]), set()).discard(row)


class _Simulation:
    def __init__(
        self,
        rng: np.random.Generator,
        starting: StartingWorkforce,
        recruiting: RecruitingResult,
        postings: pd.DataFrame,
        locations: pd.DataFrame,
        bands: PayBands,
        config: GeneratorConfig,
    ) -> None:
        self.rng = rng
        self.config = config
        self.bands = bands
        self.window_start = _day(config.window.start)
        self.window_end = _day(config.window.end)
        self.postings = postings.set_index("usajobs_control_number")
        self.locations_by_posting = {
            int(str(control)): group[["location_key", "state", "region"]].to_numpy(dtype=object)
            for control, group in locations.groupby("usajobs_control_number")
        }
        self.events: list[tuple[object, ...]] = []
        self.terminations: list[tuple[object, ...]] = []
        self.hm_rows: list[tuple[str, str, int, str]] = []
        self.headcount_rows: list[dict[str, object]] = []
        self.manager_effect_rows: list[tuple[str, float, int]] = []
        self.rehire_links: list[tuple[str, str]] = []
        self.pe5_rows: list[str] = []
        self.vacancies: list[_Vacancy] = []
        self.hiring_manager: dict[str, int] = {}
        self.requisition_open_until: dict[str, int] = {}
        self.month_tally: dict[tuple[str, str], int] = {}
        self.schedule: list[tuple[int, int, int, Callable[[], None]]] = []
        self.next_worker = starting.next_worker_number
        hires = self._prepare_hires(recruiting)
        self.hires_by_month = {str(key): frame for key, frame in hires.groupby("start_month")}
        self.roster = _Roster(len(starting.workers) + len(hires) + 16)
        self.unit_locations = self._unit_locations(recruiting.requisitions)
        self._load_starting(starting.workers, recruiting)
        self.approvals_by_month = self._prepare_approvals(recruiting.requisitions)
        self.shape = self._quits_shape()

    # --- inputs -----------------------------------------------------------------------

    def _prepare_hires(self, recruiting: RecruitingResult) -> pd.DataFrame:
        hires = recruiting.offers.hires
        hires = hires[hires["status"].eq("Started")]
        requisitions = recruiting.requisitions.set_index("requisition_id")
        source = recruiting.funnel.applications.set_index("application_id")["source"]
        frame = hires.assign(
            usajobs_control_number=hires["requisition_id"].map(
                requisitions["usajobs_control_number"]
            ),
            source=hires["application_id"].map(source),
        ).sort_values(["start_date", "application_id"], ignore_index=True)
        frame["start_month"] = frame["start_date"].dt.to_period("M").astype(str)
        return frame

    def _unit_locations(self, requisitions: pd.DataFrame) -> dict[str, list[tuple[str, str, str]]]:
        found: dict[str, set[tuple[str, str, str]]] = {}
        for control, unit in (
            requisitions[["usajobs_control_number", "business_unit_code"]]
            .pipe(lambda f: f.drop_duplicates())
            .pipe(_records)
        ):
            for location in self.locations_by_posting.get(int(control), []):
                found.setdefault(str(unit), set()).add(tuple(str(v) for v in location))  # type: ignore[arg-type]
        return {unit: sorted(values) for unit, values in found.items()}

    def _prepare_approvals(self, requisitions: pd.DataFrame) -> dict[str, pd.DataFrame]:
        frame = requisitions[
            [
                "requisition_id",
                "business_unit_code",
                "job_function",
                "level_code",
                "approved_date",
                "filled_date",
                "position_close_date",
                "reopened_date",
            ]
        ].copy()
        window_start = pd.Timestamp(self.config.window.start)
        frame["approved_date"] = frame["approved_date"].where(
            frame["approved_date"] >= window_start, window_start
        )
        for row in _records(frame):
            if pd.notna(row.filled_date):
                until = _day(row.filled_date)
            elif pd.notna(row.reopened_date):
                until = _day(row.reopened_date)
            else:
                until = max(_day(row.position_close_date), _day(row.approved_date))
            self.requisition_open_until[str(row.requisition_id)] = until
        frame["month"] = frame["approved_date"].dt.to_period("M").astype(str)
        return {str(key): group for key, group in frame.groupby("month")}

    def _quits_shape(self) -> dict[tuple[int, int], float]:
        series = pd.read_csv(self.config.exits.voluntary_shape_series, comment="#")
        values = {(int(r.year), int(r.month)): float(r.quits_rate) for r in _records(series)}
        months = [
            (year, month)
            for year in range(self.config.window.start.year, self.config.window.end.year + 1)
            for month in range(1, 13)
        ]
        filled: dict[tuple[int, int], float] = {}
        last = next(iter(values.values()))
        for key in months:
            last = values.get(key, last)
            filled[key] = last
        mean = float(np.mean(list(filled.values())))
        return {key: value / mean for key, value in filled.items()}

    def _load_starting(self, workers: pd.DataFrame, recruiting: RecruitingResult) -> None:
        roster = self.roster
        row_of: dict[str, int] = {}
        for record in _records(workers):
            row = roster.add()
            row_of[str(record.worker_id)] = row
            self._set_static(
                row,
                record.gender,
                record.ethnicity,
                record.first_name,
                record.last_name,
                _day(record.birth_date),
            )
            roster.worker_id[row] = str(record.worker_id)
            roster.unit[row] = str(record.business_unit_code)
            roster.function[row] = str(record.job_function)
            roster.family[row] = str(record.job_family)
            roster.series[row] = str(record.job_series_code)
            roster.level[row] = int(record.level_number)
            roster.salary[row] = float(record.annual_salary)
            roster.location[row], roster.state[row], roster.region[row] = (
                str(record.location_key),
                str(record.state),
                str(record.region),
            )
            roster.arrangement[row] = str(record.work_arrangement)
            roster.clearance[row] = str(record.clearance_level_name)
            roster.role[row] = ROLE_INDIVIDUAL
            roster.active[row] = True
            roster.hire_day[row] = roster.original_hire_day[row] = _day(record.hire_date)
            roster.level_since[row] = self.window_start - int(self.rng.integers(0, 730))
            roster.source[row] = None
        for record in _records(workers):
            row = row_of[str(record.worker_id)]
            if bool(record.is_people_manager):
                roster.make_manager(row)
            if pd.notna(record.manager_worker_id):
                roster.set_manager(row, row_of[str(record.manager_worker_id)])
        heads = [row for row in range(roster.size) if roster.manager[row] < 0]
        for head in heads:
            roster.exempt[head] = True
            for unit_head in roster.reports.get(head, set()):
                roster.exempt[unit_head] = True
        for row in range(roster.size):
            if roster.role[row] == ROLE_MANAGER:
                self._new_manager_effect(row, self.window_start)
        # PE6: a few managers whose teams leave at twice the rate.
        candidates = [
            row
            for row in range(roster.size)
            if roster.role[row] == ROLE_MANAGER
            and not roster.exempt[row]
            and roster.team_size(row) >= self.config.managers.span_min
        ]
        count = self.config.planted_effects.pe6_manager_count
        for index in self.rng.choice(
            len(candidates), size=min(count, len(candidates)), replace=False
        ):
            roster.pe6[candidates[int(index)]] = True
        # Recruiters linked to employees leave on their recruiting plan's dates.
        staff = recruiting.recruiters.recruiters
        linked = staff[staff["worker_id"].notna()]
        for record in _records(linked):
            if str(record.worker_id) not in row_of:
                continue
            row = row_of[str(record.worker_id)]
            roster.exempt[row] = False
            if pd.notna(record.end_date):
                roster.recruiter_end[row] = _day(record.end_date)
                roster.recruiter_end_reason[row] = str(record.end_reason)
            else:
                roster.recruiter_end[row] = self.window_end + 10**6  # stays through the data
        for row in range(roster.size):
            self._event(row, self.window_start, ACTION_START, "Data begins")

    def _set_static(
        self,
        row: int,
        gender: object,
        ethnicity: object,
        first: object,
        last: object,
        birth_day: int,
    ) -> None:
        roster = self.roster
        roster.gender[row], roster.ethnicity[row] = gender, ethnicity
        roster.first_name[row], roster.last_name[row] = first, last
        roster.birth_day[row] = birth_day

    def _new_manager_effect(self, row: int, day: int) -> None:
        low, high = self.config.exits.manager_effect_range
        effect = float(self.rng.uniform(low, high))
        self.roster.manager_effect[row] = effect
        self.manager_effect_rows.append((str(self.roster.worker_id[row]), effect, day))

    # --- records ----------------------------------------------------------------------

    def _event(
        self, row: int, day: int, action: str, reason: str, requisition_id: str | None = None
    ) -> None:
        roster = self.roster
        manager = int(roster.manager[row])
        self.events.append(
            (
                roster.worker_id[row],
                day,
                action,
                reason,
                roster.unit[row],
                roster.function[row],
                roster.family[row],
                roster.series[row],
                int(roster.level[row]),
                roster.location[row],
                roster.state[row],
                roster.region[row],
                roster.worker_id[manager] if manager >= 0 else None,
                float(roster.salary[row]),
                roster.role[row],
                roster.arrangement[row],
                roster.clearance[row],
                requisition_id,
            )
        )

    def _tally(self, unit: str, kind: str, count: int = 1) -> None:
        self.month_tally[(unit, kind)] = self.month_tally.get((unit, kind), 0) + count

    # --- manager lookups ----------------------------------------------------------------

    def _pick_manager(
        self,
        unit: str,
        family: str,
        function: str,
        level: int,
        exclude: int = -1,
        room: bool = True,
    ) -> int:
        """A people manager in the unit: same family, then function, senior first, with room."""
        roster = self.roster
        span_max = self.config.managers.span_max
        pools = [
            roster.managers_by_family.get((unit, family), set()),
            roster.managers_by_function.get((unit, function), set()),
        ]
        for pool in pools:
            for senior_only in (True, False):
                options = [
                    m
                    for m in pool
                    if m != exclude
                    and roster.active[m]
                    and (not senior_only or roster.level[m] > level)
                    and (not room or roster.team_size(m) < span_max)
                ]
                if options:
                    return min(options, key=lambda m: (roster.team_size(m), m))
        unit_managers = [
            m
            for (u, _), members in roster.managers_by_function.items()
            if u == unit
            for m in members
            if m != exclude and roster.active[m] and (not room or roster.team_size(m) < span_max)
        ]
        if unit_managers:
            return min(
                unit_managers, key=lambda m: (-int(roster.level[m] > level), roster.team_size(m), m)
            )
        if room:  # every team is full: the least-loaded manager nearby, not the unit head
            return self._pick_manager(unit, family, function, level, exclude=exclude, room=False)
        return self._unit_head(unit)

    def _unit_head(self, unit: str) -> int:
        roster = self.roster
        for row in range(roster.size):
            if (
                roster.exempt[row]
                and roster.unit[row] == unit
                and roster.manager[row] >= 0
                and roster.active[row]
            ):
                return row
        raise RuntimeError(f"no head for unit {unit}")

    # --- month steps --------------------------------------------------------------------

    def run(self) -> None:
        start, end = self.config.window.start, self.config.window.end
        year, month = start.year, start.month
        while (year, month) <= (end.year, end.month):
            first = _day(date(year, month, 1))
            last = _day(date(year, month, calendar.monthrange(year, month)[1]))
            self.month_tally = {}
            opening = self._unit_counts()
            key = f"{year:04d}-{month:02d}"
            if month == self.config.pay.merit_month:
                self._merit(year, first)
            # Everything dated within the month runs in date order, so no event follows an exit.
            self.schedule = []
            self._plan_exits(year, month, first, last)
            self._plan_hiring_managers(key)
            self._plan_starts(key)
            if date(year, month, 1) == self.config.planted_effects.pe5_month.replace(day=1):
                rif_day = first + PE5_DAY_OF_MONTH - 1
                self._schedule(rif_day, ORDER_EXIT, partial(self._reduction_in_force, rif_day))
            self._plan_promotions(year, first, last)
            self._plan_transfers(first, last)
            for _, _, _, action in sorted(self.schedule, key=lambda item: item[:3]):
                action()
            self._maintain_seats(last)
            closing = self._unit_counts()
            for unit in sorted(set(opening) | set(closing)):
                self.headcount_rows.append(
                    {
                        "month": key,
                        "business_unit_code": unit,
                        "start": opening.get(unit, 0),
                        "hires": self.month_tally.get((unit, "hires"), 0),
                        "exits": self.month_tally.get((unit, "exits"), 0),
                        "transfers_in": self.month_tally.get((unit, "transfers_in"), 0),
                        "transfers_out": self.month_tally.get((unit, "transfers_out"), 0),
                        "end": closing.get(unit, 0),
                    }
                )
            year, month = (year + 1, 1) if month == 12 else (year, month + 1)

    def _schedule(self, day: int, order: int, action: Callable[[], None]) -> None:
        self.schedule.append((day, order, len(self.schedule), action))

    def _unit_counts(self) -> dict[str, int]:
        roster = self.roster
        active = np.flatnonzero(roster.active[: roster.size])
        units, counts = np.unique(roster.unit[active].astype(str), return_counts=True)
        return {str(u): int(c) for u, c in zip(units, counts, strict=True)}

    def _plan_hiring_managers(self, key: str) -> None:
        approvals = self.approvals_by_month.get(key)
        if approvals is None:
            return
        for row in _records(approvals):
            requisition, unit, function = (
                str(row.requisition_id),
                str(row.business_unit_code),
                str(row.job_function),
            )
            level, day = int(str(row.level_code)[1:]), _day(row.approved_date)
            self._schedule(
                day,
                ORDER_HIRING_MANAGER,
                partial(self._assign_hiring_manager, requisition, unit, function, level, day),
            )

    def _assign_hiring_manager(
        self, requisition: str, unit: str, function: str, level: int, day: int
    ) -> None:
        manager = self._pick_manager(unit, "", function, level, room=False)
        self.hiring_manager[requisition] = manager
        self.hm_rows.append((requisition, str(self.roster.worker_id[manager]), day, HM_ASSIGNED))

    def _plan_starts(self, key: str) -> None:
        hires = self.hires_by_month.get(key)
        if hires is None or hires.empty:
            return
        posting = self.postings.loc[hires["usajobs_control_number"].to_numpy()]
        functions = pd.Series(posting["job_function"].to_numpy(), index=hires.index)
        levels = hires["level_code"]
        demographics = draw_gender_and_ethnicity(self.rng, functions, self.config.demographics)
        names = draw_names(
            self.rng, demographics["gender"], self.config.demographics.name_from_other_gender_list
        )
        ages = draw_ages(
            self.rng,
            functions,
            self.config.demographics,
            minimum_ages=minimum_ages_for_levels(levels, self.config.demographics),
        )
        arrangements = draw_work_arrangements(self.rng, functions, self.config)
        rehire_draw = self.rng.random(len(hires))
        for position, hire in enumerate(hires.to_dict(orient="records")):
            drawn = _Drawn(
                gender=demographics["gender"].iloc[position],
                ethnicity=demographics["ethnicity"].iloc[position],
                first_name=names["first_name"].iloc[position],
                last_name=names["last_name"].iloc[position],
                age=float(ages.iloc[position]),
                arrangement=str(arrangements.iloc[position]),
                rehire=bool(rehire_draw[position] < self.config.rehires.share_of_external_hires),
            )
            info = posting.iloc[position]
            start = _day(hire["start_date"])
            self._schedule(start, ORDER_START, partial(self._start, hire, info, drawn))

    def _start(self, hire: dict[Hashable, Any], info: pd.Series, drawn: _Drawn) -> None:
        roster = self.roster
        start = _day(hire["start_date"])
        function = str(info["job_function"])
        row = -1
        action = ACTION_HIRE
        if drawn.rehire:
            former = self._eligible_former(function, start)
            if former >= 0:
                if self.rng.random() < self.config.rehires.new_id_share:
                    row = roster.add()
                    self._copy_static(former, row)
                    roster.worker_id[row] = worker_id(self._next_worker_number())
                    self.rehire_links.append(
                        (str(roster.worker_id[former]), str(roster.worker_id[row]))
                    )
                    roster.original_hire_day[row] = start
                else:
                    row = former
                action = ACTION_REHIRE
        if row < 0:
            row = roster.add()
            roster.worker_id[row] = worker_id(self._next_worker_number())
            age = drawn.age + float(self.rng.uniform(0.0, 0.999))
            self._set_static(
                row,
                drawn.gender,
                drawn.ethnicity,
                drawn.first_name,
                drawn.last_name,
                start - int(age * 365.25),
            )
            roster.original_hire_day[row] = start
        roster.unit[row] = str(info["business_unit_code"])
        roster.function[row] = function
        roster.family[row] = str(info["job_family"])
        roster.series[row] = str(info["job_series_code"])
        roster.level[row] = int(str(hire["level_code"])[1:])
        roster.salary[row] = float(hire["annual_salary"])
        choices = self.locations_by_posting[int(hire["usajobs_control_number"])]
        location = choices[int(self.rng.integers(len(choices)))]
        roster.location[row], roster.state[row], roster.region[row] = (
            str(location[0]),
            str(location[1]),
            str(location[2]),
        )
        roster.arrangement[row] = drawn.arrangement
        roster.clearance[row] = str(info["clearance_level_name"])
        roster.role[row] = ROLE_INDIVIDUAL
        roster.active[row] = True
        roster.hire_day[row] = start
        roster.level_since[row] = start
        roster.carry_days[row] = _month_end(start) - start + 1
        roster.last_promotion[row] = NO_DAY
        roster.exit_day[row], roster.exit_type[row], roster.exit_reason[row] = NO_DAY, None, None
        roster.referral_hire[row] = hire["source"] == "referral"
        roster.supervisory_hire[row] = bool(info["is_people_manager"])
        roster.source[row] = hire["source"]
        roster.manager[row] = -1
        requisition = str(hire["requisition_id"])
        if roster.supervisory_hire[row] and self._seat_for(row, start):
            pass
        else:
            if roster.supervisory_hire[row]:
                roster.role[row] = ROLE_TEAM_LEAD
            manager = self.hiring_manager.get(requisition, -1)
            if (
                manager < 0
                or not roster.active[manager]
                or roster.team_size(manager) >= self.config.managers.span_max
            ):
                manager = self._pick_manager(
                    roster.unit[row], roster.family[row], function, int(roster.level[row])
                )
            roster.set_manager(row, manager)
        self._event(row, start, action, "External hire", requisition)
        self._tally(roster.unit[row], "hires")

    def _next_worker_number(self) -> int:
        number = self.next_worker
        self.next_worker += 1
        return number

    def _copy_static(self, source: int, target: int) -> None:
        roster = self.roster
        self._set_static(
            target,
            roster.gender[source],
            roster.ethnicity[source],
            roster.first_name[source],
            roster.last_name[source],
            int(roster.birth_day[source]),
        )

    def _eligible_former(self, function: str, day: int) -> int:
        roster = self.roster
        size = roster.size
        gap = day - roster.exit_day[:size]
        low, high = self.config.rehires.voluntary_gap_months
        voluntary = (
            (roster.exit_type[:size] == EXIT_VOLUNTARY)
            & (gap >= low * DAYS_PER_MONTH)
            & (gap <= high * DAYS_PER_MONTH)
        )
        laid_off = np.isin(roster.exit_reason[:size].astype(str), LAYOFF_REASONS) & (gap > 0)
        eligible = np.flatnonzero(
            ~roster.active[:size]
            & (roster.exit_day[:size] != NO_DAY)
            & (roster.function[:size] == function)
            & (voluntary | laid_off)
        )
        if not len(eligible):
            return -1
        return int(eligible[int(self.rng.integers(len(eligible)))])

    # --- seats ---------------------------------------------------------------------------

    def _seat_for(self, row: int, day: int) -> bool:
        """Give a supervisory hire or team lead a seat: a vacancy, else split a large team."""
        roster = self.roster
        unit, function = roster.unit[row], roster.function[row]
        for vacancy in sorted(self.vacancies, key=lambda v: v.opened):
            if vacancy.unit == unit and vacancy.function == function:
                self._fill_vacancy(vacancy, row, day)
                return True
        if self._manager_share() >= self.config.managers.split_max_manager_share:
            return False
        waiting = {member for vacancy in self.vacancies for member in vacancy.members}
        managers = roster.managers_by_function.get((unit, function), set())
        own_teams = {
            m: self._own_team(m, waiting, exclude=row) for m in managers if roster.active[m]
        }
        large = [
            m for m, team in own_teams.items() if len(team) > self.config.managers.split_team_above
        ]
        if not large:
            return False
        source = max(large, key=lambda m: (len(own_teams[m]), -m))
        members = sorted(
            own_teams[source], key=lambda m: (roster.family[m] != roster.family[row], m)
        )
        moving = members[: len(members) // 2]
        roster.make_manager(row)
        self._new_manager_effect(row, day)
        parent = int(roster.manager[source])
        roster.set_manager(row, parent if parent >= 0 else source)
        for member in moving:
            roster.set_manager(member, row)
            self._event(member, day, ACTION_MANAGER, "Team split")
        if day > roster.hire_day[row]:
            self._event(row, day, ACTION_ROLE, "Took a people manager seat")
        return True

    def _manager_share(self) -> float:
        roster = self.roster
        active = roster.active[: roster.size]
        return float((active & (roster.role[: roster.size] == ROLE_MANAGER)).sum() / active.sum())

    def _own_team(self, manager: int, waiting: set[int], exclude: int) -> list[int]:
        """A manager's own reports: not managers themselves, not waiting for a vacant seat."""
        roster = self.roster
        return [
            m
            for m in roster.reports.get(manager, set())
            if m != exclude and m not in waiting and roster.role[m] != ROLE_MANAGER
        ]

    def _fill_vacancy(self, vacancy: _Vacancy, row: int, day: int) -> None:
        roster = self.roster
        self.vacancies.remove(vacancy)
        roster.make_manager(row)
        self._new_manager_effect(row, day)
        parent = (
            vacancy.parent
            if roster.active[vacancy.parent]
            else self._pick_manager(
                vacancy.unit, vacancy.family, vacancy.function, vacancy.level, room=False
            )
        )
        if row != parent:
            roster.set_manager(row, parent)
        for member in sorted(vacancy.members):
            if member != row and roster.active[member] and roster.manager[member] == vacancy.parent:
                roster.set_manager(member, row)
                self._event(member, day, ACTION_MANAGER, "Seat filled")
        self._move_requisitions(vacancy.requisitions, row, day, HM_SEAT_FILLED)
        if day > roster.hire_day[row]:
            self._event(row, day, ACTION_ROLE, "Took a people manager seat")

    def _move_requisitions(
        self, requisitions: set[str], manager: int, day: int, reason: str
    ) -> None:
        for requisition in sorted(requisitions):
            if self.requisition_open_until.get(requisition, NO_DAY) > day:
                self.hiring_manager[requisition] = manager
                self.hm_rows.append((requisition, str(self.roster.worker_id[manager]), day, reason))

    def _open_requisitions_of(self, manager: int, day: int) -> set[str]:
        return {
            r
            for r, m in self.hiring_manager.items()
            if m == manager and self.requisition_open_until.get(r, NO_DAY) > day
        }

    def _maintain_seats(self, day: int) -> None:
        roster = self.roster
        leads = [
            r for r in range(roster.size) if roster.active[r] and roster.role[r] == ROLE_TEAM_LEAD
        ]
        for lead in sorted(leads, key=lambda r: (roster.hire_day[r], r)):
            self._seat_for(lead, day)
        settings = self.config.managers
        for vacancy in list(self.vacancies):
            members = [
                m
                for m in vacancy.members
                if roster.active[m] and roster.manager[m] == vacancy.parent
            ]
            if not members:
                self.vacancies.remove(vacancy)
                self._move_requisitions(
                    vacancy.requisitions,
                    vacancy.parent
                    if roster.active[vacancy.parent]
                    else self._unit_head(vacancy.unit),
                    day,
                    HM_TEAM_FOLDED,
                )
                continue
            if day - vacancy.opened < settings.vacant_seat_fallback_days:
                continue
            if self.rng.random() >= settings.vacant_seat_promote_share and self._fold(
                vacancy, members, day
            ):
                continue
            promoted = max(members, key=lambda m: (roster.level[m], -roster.hire_day[m], -m))
            vacancy.members.discard(promoted)
            self._fill_vacancy(vacancy, promoted, day)

    def _fold(self, vacancy: _Vacancy, members: list[int], day: int) -> bool:
        roster = self.roster
        span_max = self.config.managers.span_max
        placements: dict[int, int] = {}
        load: dict[int, int] = {}
        for member in members:
            pools = [
                roster.managers_by_family.get((vacancy.unit, roster.family[member]), set()),
                roster.managers_by_function.get((vacancy.unit, roster.function[member]), set()),
            ]
            chosen = -1
            for pool in pools:
                options = [
                    m
                    for m in pool
                    if roster.active[m]
                    and m != member
                    and roster.team_size(m) + load.get(m, 0) < span_max
                ]
                if options:
                    chosen = min(options, key=lambda m: (roster.team_size(m) + load.get(m, 0), m))
                    break
            if chosen < 0:
                return False
            placements[member] = chosen
            load[chosen] = load.get(chosen, 0) + 1
        self.vacancies.remove(vacancy)
        for member, manager in placements.items():
            roster.set_manager(member, manager)
            self._event(member, day, ACTION_MANAGER, "Team folded")
        target = max(load, key=lambda m: load[m])
        self._move_requisitions(vacancy.requisitions, target, day, HM_TEAM_FOLDED)
        return True

    # --- exits ---------------------------------------------------------------------------

    def _hazards(
        self, rows: IntArray, year: int, month: int, first: int
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Monthly (voluntary, involuntary, other) hazards and the planted-effect multiplier."""
        roster = self.roster
        exits = self.config.exits
        tenure_months = (first - roster.hire_day[rows]) / DAYS_PER_MONTH
        tenure = np.select(
            [tenure_months < 3, tenure_months < 12, tenure_months < 60],
            [
                exits.tenure_multiplier["months_0_2"],
                exits.tenure_multiplier["months_3_11"],
                exits.tenure_multiplier["years_1_4"],
            ],
            exits.tenure_multiplier["years_5_plus"],
        )
        level = roster.level[rows]
        managers = roster.manager[rows]
        effect = np.where(managers >= 0, roster.manager_effect[np.maximum(managers, 0)], 1.0)
        voluntary = tenure * effect
        voluntary = np.where(
            first - roster.last_promotion[rows] < 365,
            voluntary * exits.recent_promotion_multiplier,
            voluntary,
        )
        voluntary = np.where(
            level <= 4, voluntary * exits.junior_levels_voluntary_multiplier, voluntary
        )
        involuntary = (
            tenure * effect * np.where(level >= 7, exits.senior_levels_involuntary_multiplier, 1.0)
        )
        age = (first - roster.birth_day[rows]) / 365.25
        other = np.select(
            [age < 55, age < 62, age < 67],
            [
                exits.other_by_age["under_55"],
                exits.other_by_age["55_to_61"],
                exits.other_by_age["62_to_66"],
            ],
            exits.other_by_age["67_plus"],
        )
        # The rate is exits per average headcount (the JOLTS and HR measure), a constant hazard.
        monthly = 1.0 - math.exp(-exits.annual_rate / 12.0)
        targets = (
            monthly * exits.split["voluntary"] * self.shape[(year, month)],
            monthly * exits.split["involuntary"],
            monthly * exits.split["other"],
        )
        hazards = [
            target * values / values.mean()
            for target, values in zip(targets, (voluntary, involuntary, other), strict=True)
        ]
        # Planted effects (the scale below keeps the company total at the base).
        effects = self.config.planted_effects
        planted_voluntary = np.ones(len(rows))
        low_year, high_year = effects.pe1_years
        if low_year <= year <= high_year:
            planted_voluntary[roster.function[rows] == effects.pe1_job_function] *= (
                effects.pe1_multiplier
            )
        midpoint = self.bands.midpoints(
            pd.Series(year, index=range(len(rows))),
            pd.Series(level),
            pd.Series(roster.function[rows]),
        ).to_numpy()
        planted_voluntary[roster.salary[rows] < midpoint] *= effects.pe2_multiplier
        planted_all = np.ones(len(rows))
        planted_all[roster.referral_hire[rows] & (first - roster.hire_day[rows] < 365)] *= (
            effects.pe3_first_year_attrition_multiplier
        )
        planted_all[(managers >= 0) & roster.pe6[np.maximum(managers, 0)]] *= effects.pe6_multiplier
        # Each type keeps its target (and so the 70/20/10 split): planted effects shift exits
        # between groups, not the company's rate.
        voluntary_total, involuntary_total, other_total = (
            target * values / float(values.mean())
            for target, values in zip(
                targets,
                (
                    hazards[0] * planted_voluntary * planted_all,
                    hazards[1] * planted_all,
                    hazards[2] * planted_all,
                ),
                strict=True,
            )
        )
        return voluntary_total, involuntary_total, other_total, planted_all

    def _plan_exits(self, year: int, month: int, first: int, last: int) -> None:
        """Exits among those employed at the month's start; a part start month carries over."""
        roster = self.roster
        size = roster.size
        rows = np.flatnonzero(
            roster.active[:size] & ~roster.exempt[:size] & (roster.recruiter_end[:size] == NO_DAY)
        )
        voluntary, involuntary, other, _ = self._hazards(rows, year, month, first)
        total = voluntary + involuntary + other
        month_days = last - first + 1
        days = month_days + roster.carry_days[rows]
        roster.carry_days[rows] = 0
        chance = 1.0 - (1.0 - np.minimum(total, 0.999)) ** (days / month_days)
        leaving = np.flatnonzero(self.rng.random(len(rows)) < chance)
        kind_draw = self.rng.random(len(leaving)) * total[leaving]
        for position, index in enumerate(leaving):
            row = int(rows[index])
            if kind_draw[position] < voluntary[index]:
                kind, reason = EXIT_VOLUNTARY, REASON_RESIGNATION
            elif kind_draw[position] < voluntary[index] + involuntary[index]:
                kind = EXIT_INVOLUNTARY
                reason = (
                    REASON_POSITION_ELIMINATED
                    if self.rng.random() < self.config.exits.involuntary_layoff_share
                    else REASON_DISMISSAL
                )
            else:
                kind = EXIT_OTHER
                age = (first - roster.birth_day[row]) / 365.25
                reason = REASON_RETIREMENT if age >= RETIREMENT_AGE else REASON_OTHER
            day = int(self.rng.integers(first, last + 1))
            self._schedule(day, ORDER_EXIT, partial(self._terminate, row, day, kind, reason))
        # Recruiters leave on their plan's dates.
        planned = np.flatnonzero(
            roster.active[:size]
            & (roster.recruiter_end[:size] >= first)
            & (roster.recruiter_end[:size] <= last)
        )
        for planned_row in planned:
            row, day = int(planned_row), int(roster.recruiter_end[planned_row])
            left = roster.recruiter_end_reason[row] == END_LEFT
            kind = EXIT_VOLUNTARY if left else EXIT_INVOLUNTARY
            reason = REASON_RESIGNATION if left else REASON_POSITION_ELIMINATED
            self._schedule(day, ORDER_EXIT, partial(self._terminate, row, day, kind, reason))

    def _reduction_in_force(self, day: int) -> None:
        roster = self.roster
        effects = self.config.planted_effects
        size = roster.size
        rows = np.flatnonzero(
            roster.active[:size]
            & ~roster.exempt[:size]
            & (roster.recruiter_end[:size] == NO_DAY)
            & (roster.unit[:size] == effects.pe5_business_unit)
            & (roster.hire_day[:size] <= day)
        )
        count = round(effects.pe5_share * len(rows))
        for index in self.rng.choice(len(rows), size=count, replace=False):
            row = int(rows[int(index)])
            self.pe5_rows.append(str(roster.worker_id[row]))
            self._terminate(row, day, EXIT_INVOLUNTARY, REASON_RIF)

    def _terminate(self, row: int, day: int, kind: str, reason: str) -> None:
        roster = self.roster
        if not roster.active[row]:
            return
        self._event(row, day, ACTION_TERMINATION, reason)
        self.terminations.append((roster.worker_id[row], day, kind, reason))
        roster.active[row] = False
        roster.exit_day[row], roster.exit_type[row], roster.exit_reason[row] = day, kind, reason
        self._tally(roster.unit[row], "exits")
        parent = int(roster.manager[row])
        roster.set_manager(row, -1)
        if roster.role[row] == ROLE_MANAGER:
            roster.drop_manager(row)
            members = set(roster.reports.pop(row, set()))
            new_parent = parent if parent >= 0 else self._unit_head(roster.unit[row])
            for member in sorted(members):
                roster.set_manager(member, new_parent)
                self._event(member, day, ACTION_MANAGER, "Manager left")
            for vacancy in self.vacancies:
                if vacancy.parent == row:  # a team already waiting moves up with the others
                    vacancy.parent = new_parent
            requisitions = self._open_requisitions_of(row, day)
            self._move_requisitions(requisitions, new_parent, day, HM_MANAGER_LEFT)
            if members:
                self.vacancies.append(
                    _Vacancy(
                        roster.unit[row],
                        roster.function[row],
                        roster.family[row],
                        int(roster.level[row]),
                        new_parent,
                        members,
                        day,
                        requisitions,
                    )
                )
        else:
            requisitions = self._open_requisitions_of(row, day)
            if requisitions:
                self._move_requisitions(
                    requisitions,
                    parent if parent >= 0 else self._unit_head(roster.unit[row]),
                    day,
                    HM_MANAGER_LEFT,
                )
        roster.role[row] = ROLE_INDIVIDUAL

    # --- promotions, transfers, merit ----------------------------------------------------

    def _plan_promotions(self, year: int, first: int, last: int) -> None:
        roster = self.roster
        size = roster.size
        settings = self.config.promotions
        months_in_level = (first - roster.level_since[:size]) / DAYS_PER_MONTH
        rows = np.flatnonzero(
            roster.active[:size]
            & ~roster.exempt[:size]
            & (months_in_level >= settings.minimum_months_in_level)
            & (roster.level[:size] < 10)
        )
        annual = np.array(
            [settings.annual_rate_by_level[f"L{level}"] for level in roster.level[rows]]
        )
        chance = 1.0 - (1.0 - annual) ** (1.0 / 12.0)
        promoted = rows[self.rng.random(len(rows)) < chance]
        for row in promoted:
            day = int(self.rng.integers(first, last + 1))
            self._schedule(day, ORDER_PROMOTION, partial(self._promote, int(row), day, year))

    def _promote(self, row: int, day: int, year: int) -> None:
        roster = self.roster
        if not roster.active[row]:
            return
        low, high = self.config.promotions.pay_increase
        roster.level[row] += 1
        band = self.bands.ranges(
            pd.Series([year]),
            pd.Series([int(roster.level[row])]),
            pd.Series([roster.function[row]]),
        )
        raised = roster.salary[row] * (1.0 + self.rng.uniform(low, high))
        roster.salary[row] = float(np.round(max(raised, float(band["band_minimum"].iloc[0])), -2))
        roster.level_since[row] = day
        roster.last_promotion[row] = day
        self._event(row, day, ACTION_PROMOTION, "In-place promotion")

    def _plan_transfers(self, first: int, last: int) -> None:
        roster = self.roster
        size = roster.size
        rows = np.flatnonzero(
            roster.active[:size]
            & ~roster.exempt[:size]
            & (roster.role[:size] != ROLE_MANAGER)
            & (roster.recruiter_end[:size] == NO_DAY)
            & (roster.hire_day[:size] < first)
        )
        chance = 1.0 - (1.0 - self.config.transfer_annual_rate) ** (1.0 / 12.0)
        moving = rows[self.rng.random(len(rows)) < chance]
        split = self.config.transfer_split
        kinds = list(split)
        picks = self.rng.choice(len(kinds), size=len(moving), p=[split[k] for k in kinds])
        for row, pick in zip(moving, picks, strict=True):
            day = int(self.rng.integers(first, last + 1))
            kind = kinds[int(pick)]
            self._schedule(day, ORDER_TRANSFER, partial(self._transfer, int(row), day, kind))

    def _transfer(self, row: int, day: int, kind: str) -> None:
        roster = self.roster
        if not roster.active[row] or roster.role[row] == ROLE_MANAGER:
            return
        unit = roster.unit[row]
        if kind == "manager":
            current = int(roster.manager[row])
            manager = self._pick_manager(
                unit,
                roster.family[row],
                roster.function[row],
                int(roster.level[row]),
                exclude=current,
            )
            if manager == current or manager < 0:
                return
            roster.set_manager(row, manager)
            self._event(row, day, ACTION_TRANSFER, "New manager")
        elif kind == "location":
            options = [
                loc for loc in self.unit_locations.get(unit, []) if loc[0] != roster.location[row]
            ]
            if not options:
                return
            location = options[int(self.rng.integers(len(options)))]
            roster.location[row], roster.state[row], roster.region[row] = location
            self._event(row, day, ACTION_TRANSFER, "New location")
        else:
            units = sorted(
                u
                for (u, f), managers in roster.managers_by_function.items()
                if u != unit
                and f == roster.function[row]
                and any(roster.active[m] for m in managers)
            )
            if not units:
                return
            new_unit = units[int(self.rng.integers(len(units)))]
            roster.unit[row] = new_unit
            manager = self._pick_manager(
                new_unit, roster.family[row], roster.function[row], int(roster.level[row])
            )
            roster.set_manager(row, manager)
            locations = self.unit_locations.get(new_unit, [])
            if locations:
                roster.location[row], roster.state[row], roster.region[row] = locations[
                    int(self.rng.integers(len(locations)))
                ]
            self._tally(unit, "transfers_out")
            self._tally(new_unit, "transfers_in")
            self._event(row, day, ACTION_TRANSFER, "New business unit")

    def _merit(self, year: int, first: int) -> None:
        roster = self.roster
        size = roster.size
        pay = self.config.pay
        prior_start, prior_end = _day(date(year - 1, 1, 1)), _day(date(year - 1, 12, 31))
        rows = np.flatnonzero(roster.active[:size] & (roster.hire_day[:size] <= prior_end))
        if not len(rows):
            return
        employed_from = np.maximum(roster.hire_day[rows], prior_start)
        months = np.minimum(12, np.round((prior_end - employed_from + 1) / DAYS_PER_MONTH))
        prorate = months / 12.0
        midpoint = self.bands.midpoints(
            pd.Series(year, index=range(len(rows))),
            pd.Series(roster.level[rows]),
            pd.Series(roster.function[rows]),
        ).to_numpy()
        increase = self.rng.normal(pay.merit_mean, pay.merit_sd, len(rows)) + np.where(
            roster.salary[rows] < midpoint, pay.below_midpoint_bonus, 0.0
        )
        increase = np.maximum(increase, 0.0) * prorate
        increase[self.rng.random(len(rows)) < pay.merit_no_increase_share] = 0.0
        for row, value in zip(rows, increase, strict=True):
            if value <= 0:
                continue
            roster.salary[row] = float(round(roster.salary[row] * (1.0 + value)))
            self._event(int(row), first, ACTION_PAY, "Merit")

    # --- output --------------------------------------------------------------------------

    def result(self) -> WorkforceHistory:
        roster = self.roster
        size = roster.size
        rows = range(size)
        emails = work_emails(
            [str(roster.first_name[r]) for r in rows], [str(roster.last_name[r]) for r in rows]
        )
        workers = pd.DataFrame(
            {
                "worker_id": roster.worker_id[:size],
                "first_name": roster.first_name[:size],
                "last_name": roster.last_name[:size],
                "work_email": emails,
                "gender": roster.gender[:size],
                "ethnicity": roster.ethnicity[:size],
                "birth_date": _dates(roster.birth_day[:size]),
                "original_hire_date": _dates(roster.original_hire_day[:size]),
                "hire_date": _dates(roster.hire_day[:size]),
                "termination_date": _dates(roster.exit_day[:size]),
                "is_active": roster.active[:size],
                "business_unit_code": roster.unit[:size],
                "job_function": roster.function[:size],
                "job_family": roster.family[:size],
                "level_code": ["L" + str(level) for level in roster.level[:size]],
                "annual_salary": roster.salary[:size],
                "role_type": roster.role[:size],
                "was_supervisory_hire": roster.supervisory_hire[:size],
                "manager_worker_id": [
                    roster.worker_id[m] if m >= 0 else None for m in roster.manager[:size]
                ],
            }
        )
        columns = [
            "worker_id",
            "effective_day",
            "action",
            "reason",
            "business_unit_code",
            "job_function",
            "job_family",
            "job_series_code",
            "level_number",
            "location_key",
            "state",
            "region",
            "manager_worker_id",
            "annual_salary",
            "role_type",
            "work_arrangement",
            "clearance_level_name",
            "requisition_id",
        ]
        history = pd.DataFrame(self.events, columns=columns)
        history.insert(1, "effective_date", _dates(history.pop("effective_day").to_numpy()))
        history["level_code"] = "L" + history.pop("level_number").astype(str)
        history = history.sort_values(
            ["worker_id", "effective_date"], kind="stable", ignore_index=True
        )
        terminations = pd.DataFrame(
            self.terminations,
            columns=["worker_id", "termination_day", "termination_type", "reason"],
        )
        terminations.insert(
            1, "termination_date", _dates(terminations.pop("termination_day").to_numpy())
        )
        hiring_managers = pd.DataFrame(
            self.hm_rows, columns=["requisition_id", "worker_id", "assigned_day", "reason"]
        )
        hiring_managers.insert(
            2, "assigned_date", _dates(hiring_managers.pop("assigned_day").to_numpy())
        )
        effects = pd.DataFrame(
            self.manager_effect_rows, columns=["worker_id", "voluntary_exit_multiplier", "from_day"]
        )
        effects.insert(2, "from_date", _dates(effects.pop("from_day").to_numpy()))
        return WorkforceHistory(
            workers=workers,
            job_history=history,
            terminations=terminations,
            hiring_managers=hiring_managers,
            monthly_headcount=pd.DataFrame(self.headcount_rows),
            ground_truth={
                "manager_effects": effects,
                "pe6_managers": pd.DataFrame(
                    {"worker_id": roster.worker_id[:size][roster.pe6[:size]]}
                ),
                "pe5_reduction_in_force": pd.DataFrame({"worker_id": self.pe5_rows}),
                "rehires_with_new_id": pd.DataFrame(
                    self.rehire_links, columns=["original_worker_id", "new_worker_id"]
                ),
            },
        )


def simulate_workforce(
    rng: np.random.Generator,
    starting: StartingWorkforce,
    recruiting: RecruitingResult,
    postings: pd.DataFrame,
    locations: pd.DataFrame,
    bands: PayBands,
    config: GeneratorConfig,
) -> WorkforceHistory:
    """Run the monthly simulation from the starting workforce through the window's end."""
    simulation = _Simulation(rng, starting, recruiting, postings, locations, bands, config)
    simulation.run()
    return simulation.result()


__all__ = ["WorkforceHistory", "simulate_workforce"]
