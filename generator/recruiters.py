"""Recruiting teams, their size over time, and who works each requisition.

Each business unit has one recruiting team with a recruiting manager. The
team's size follows the unit's hiring volume year by year: enough recruiters
to average ``open_requisitions_per_recruiter`` open requisitions each (Gem's 14).
In years when a unit's non-exempt volume needs at least
``non_exempt_desk_minimum_recruiters`` recruiters, part of the team works a
non-exempt desk; otherwise the exempt recruiters carry those requisitions.

Workload is weighted by level (``level_weights``): a senior requisition takes more
of a recruiter's time, so recruiters on senior work carry fewer. Each recruiter
has their own capacity in ``capacity_range``; a requisition goes to the
recruiter on its desk with the lowest weighted load for their capacity, among
those below ``max_open_requisitions`` (a soft ceiling: when nobody has room, the
least-loaded recruiter goes over). All requisitions on one posting share a
recruiter, and so does an evergreen role across its postings. PE7's recruiters
are given a few of their unit's evergreen roles and stay for the whole window.

Recruiters leave at the company's annual separation rate and are replaced after
``recruiter_replacement_lag_days`` (the replacement takes the leaver's desk);
when volume falls, the excess are let go at the start of the year. When a
recruiter leaves, their open requisitions move to the least-loaded remaining
recruiter (a recorded reassignment). Recruiting managers leave at
``recruiting_manager_annual_exit_rate``; the seat stays empty for a lag that runs
longer for higher-level managers.

How long a requisition stays open for workload purposes is estimated before
the funnel runs: from its approved date to the posting's close plus the job
function's average days to hire. Staff hired after the start date have no
``worker_id`` yet; the monthly workforce simulation creates their HRIS records.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd

from generator.config import GeneratorConfig
from generator.turnover import exit_chance_between

IntArray = npt.NDArray[np.int64]
ObjectArray = npt.NDArray[np.object_]

ROLE_RECRUITER = "Recruiter"
ROLE_RECRUITING_MANAGER = "Recruiting manager"
END_LEFT = "Left the company"
END_LET_GO = "Let go"
ASSIGNED = "Assigned"
REASSIGNED = "Reassigned"
DESK_EXEMPT = "Exempt"
DESK_NON_EXEMPT = "Non-exempt"
# New recruiters (growth) start within this many days of January 1.
YEAR_START_SPREAD_DAYS = 60
# The first year is sized on its months from here on (the data starts with nothing open).
FIRST_YEAR_SIZING_FROM_MONTH = 7
# Concentration of the beta draw for recruiting manager vacancies (higher = tighter).
VACANCY_BETA_CONCENTRATION = 4.0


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
    """Per unit and year: open requisitions (count and weighted), desks and recruiters needed."""
    desks: pd.DataFrame = field(default_factory=pd.DataFrame)
    """One row per recruiter per desk stint: recruiter, desk, start and end dates."""


def _days(dates: pd.Series) -> IntArray:
    return dates.to_numpy(dtype="datetime64[D]").astype(np.int64)


def _day(text: str) -> int:
    return int(np.datetime64(text, "D").astype(np.int64))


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


def workload_weights(
    requisitions: pd.DataFrame, config: GeneratorConfig
) -> npt.NDArray[np.float64]:
    """Each requisition's workload weight, from its level."""
    weights = requisitions["level_code"].map(config.recruiters.level_weights)
    result: npt.NDArray[np.float64] = weights.to_numpy(dtype=np.float64).astype(np.float64)
    return result


def _monthly_open(
    start: IntArray, end: IntArray, weight: npt.NDArray[np.float64], month_days: IntArray
) -> npt.NDArray[np.float64]:
    """Weighted count of requisitions open on each of the given days (e.g. month starts)."""
    order_start, order_end = np.argsort(start), np.argsort(end)
    opened = np.r_[0.0, np.cumsum(weight[order_start])]
    closed = np.r_[0.0, np.cumsum(weight[order_end])]
    started = np.searchsorted(start[order_start], month_days, side="right")
    ended = np.searchsorted(end[order_end], month_days, side="right")
    result = np.asarray(opened[started] - closed[ended], dtype=np.float64)
    return result


def recruiters_needed(requisitions: pd.DataFrame, config: GeneratorConfig) -> pd.DataFrame:
    """Per unit and year: average open requisitions and the recruiters on each desk.

    The team is sized on the unit's average open requisitions (count) so recruiters
    average the workload target. The non-exempt desk's share of that team is its share of
    the weighted workload (senior, exempt work weighs more, so exempt recruiters carry
    fewer requisitions); the desk exists only when that share comes to at least the
    configured minimum number of recruiters. ``max_open_requisitions`` is a soft ceiling
    (assignment avoids it; backfills and surges can exceed it), so it does not size teams.

    The data starts empty (no requisitions open before the window), so the first year is
    sized on its months from ``FIRST_YEAR_SIZING_FROM_MONTH`` on, once volume has built up.
    """
    settings = config.recruiters
    target = settings.open_requisitions_per_recruiter
    start, end = expected_open_days(requisitions, config)
    weight = workload_weights(requisitions, config)
    exempt = requisitions["is_exempt"].to_numpy(dtype=bool)
    months = pd.date_range(config.window.start, config.window.end, freq="MS")
    month_days = months.to_numpy(dtype="datetime64[D]").astype(np.int64)
    first_year = config.window.start.year
    counted = (months.year != first_year) | (months.month >= FIRST_YEAR_SIZING_FROM_MONTH)
    ones = np.ones(len(requisitions))
    units = requisitions["business_unit_code"].to_numpy()
    years = range(first_year, config.window.end.year + 1)
    rows = []
    for unit in sorted(set(units)):
        groups = {"all": units == unit, "non_exempt": (units == unit) & ~exempt}
        monthly = pd.DataFrame(
            {
                **{
                    f"{name}_count": _monthly_open(
                        start[rows_], end[rows_], ones[rows_], month_days
                    )
                    for name, rows_ in groups.items()
                },
                **{
                    f"{name}_weighted": _monthly_open(
                        start[rows_], end[rows_], weight[rows_], month_days
                    )
                    for name, rows_ in groups.items()
                },
            },
            index=months.year,
        )
        busiest = monthly["all_count"].groupby(level=0).max().reindex(years, fill_value=0.0)
        means = (
            monthly[counted].groupby(level=0).mean().reindex(years, fill_value=0.0).astype(float)
        )
        mean_of = {column: means[column].to_dict() for column in means.columns}
        busiest_of = busiest.astype(float).to_dict()
        for year in years:
            count = float(mean_of["all_count"][year])
            weighted = float(mean_of["all_weighted"][year])
            share = float(mean_of["non_exempt_weighted"][year]) / weighted if weighted else 0.0
            team = count / target
            has_desk = team * share >= settings.non_exempt_desk_minimum_recruiters
            if has_desk:
                needed_non_exempt = max(1, round(team * share))
                needed_exempt = max(1, round(team * (1 - share)))
            else:
                needed_non_exempt = 0
                needed_exempt = max(1, round(team))
            rows.append(
                {
                    "business_unit_code": unit,
                    "year": year,
                    "average_open_requisitions": count,
                    "average_weighted_open_requisitions": weighted,
                    "busiest_month_open_requisitions": float(busiest_of[year]),
                    "has_non_exempt_desk": has_desk,
                    "recruiters_needed_exempt": needed_exempt,
                    "recruiters_needed_non_exempt": needed_non_exempt,
                    "recruiters_needed": needed_exempt + needed_non_exempt,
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
    level_code: str | None = None
    capacity: float = 0.0
    desks: list[tuple[int, str]] = field(default_factory=list)  # (from day, desk), in order
    open_items: list[tuple[int, float]] = field(default_factory=list)  # heap of (end day, weight)
    weighted_load: float = 0.0
    groups: set[str] = field(default_factory=set)

    def active_on(self, day: int) -> bool:
        return self.start <= day and (self.end is None or self.end > day)

    def desk_on(self, day: int) -> str:
        current = self.desks[0][1] if self.desks else DESK_EXEMPT
        for since, desk in self.desks:
            if since <= day:
                current = desk
        return current

    def set_desk(self, day: int, desk: str) -> None:
        if self.desks and self.desks[-1][0] == day:
            self.desks.pop()  # replaced on the same day: keep one stint
        if not self.desks or self.desks[-1][1] != desk:
            self.desks.append((day, desk))

    def add(self, end_day: int, weight: float) -> None:
        heapq.heappush(self.open_items, (end_day, weight))
        self.weighted_load += weight

    def load_on(self, day: int) -> tuple[int, float]:
        """(open requisitions, weighted load) on ``day``."""
        while self.open_items and self.open_items[0][0] <= day:
            _, weight = heapq.heappop(self.open_items)
            self.weighted_load -= weight
        return len(self.open_items), self.weighted_load


def _staff_unit(
    rng: np.random.Generator,
    unit: str,
    needs: pd.DataFrame,
    pe7_count: int,
    config: GeneratorConfig,
    numbers: list[int],
) -> list[_Recruiter]:
    """Recruiters for one unit across the window (dates as day numbers), with desks."""
    settings = config.recruiters
    window_start = _day(config.window.start.isoformat())
    window_end = _day(config.window.end.isoformat())
    annual_rate = config.exits.annual_rate
    lag_low, lag_high = settings.recruiter_replacement_lag_days
    total_needed = dict(
        zip(needs["year"].astype(int), needs["recruiters_needed"].astype(int), strict=True)
    )
    non_exempt_needed = dict(
        zip(
            needs["year"].astype(int),
            needs["recruiters_needed_non_exempt"].astype(int),
            strict=True,
        )
    )

    def new_recruiter(start: int, desk: str, is_pe7: bool = False) -> _Recruiter:
        numbers[0] += 1
        low, high = settings.capacity_range
        recruiter = _Recruiter(
            numbers[0], unit, ROLE_RECRUITER, start, is_pe7=is_pe7, capacity=rng.uniform(low, high)
        )
        recruiter.set_desk(start, desk)
        return recruiter

    first_year = config.window.start.year
    team = [
        new_recruiter(window_start, DESK_EXEMPT, is_pe7=index < pe7_count)
        for index in range(max(total_needed[first_year], pe7_count))
    ]
    for year in sorted(total_needed):
        year_start = max(_day(f"{year}-01-01"), window_start)
        year_end = min(_day(f"{year}-12-31"), window_end)
        target = max(total_needed[year], pe7_count)
        if year != first_year:
            current = [r for r in team if r.end is None]
            for _ in range(target - len(current)):
                offset = int(rng.integers(0, YEAR_START_SPREAD_DAYS + 1))
                team.append(new_recruiter(year_start + offset, DESK_EXEMPT))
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
        _set_desks(rng, team, non_exempt_needed[year], year_start)
        # Departures during the year, each replaced after a lag on the same desk.
        for recruiter in [r for r in team if r.end is None and not r.is_pe7]:
            earliest = max(recruiter.start + 1, year_start)
            if earliest >= year_end:
                continue
            if rng.random() < exit_chance_between(annual_rate, earliest, year_end):
                leave_day = int(rng.integers(earliest, year_end + 1))
                recruiter.end = leave_day
                recruiter.end_reason = END_LEFT
                lag = int(rng.integers(lag_low, lag_high + 1))
                if leave_day + lag <= window_end:
                    team.append(new_recruiter(leave_day + lag, recruiter.desk_on(leave_day)))
    return team


def _set_desks(
    rng: np.random.Generator, team: list[_Recruiter], non_exempt_needed: int, year_start: int
) -> None:
    """Put ``non_exempt_needed`` of the team on the non-exempt desk for the year.

    Recruiters already on it stay first; PE7's recruiters stay on the exempt desk (they
    hold evergreen roles). Everyone else works the exempt desk.
    """
    staying = [r for r in team if r.end is None]  # not leaving or let go this year
    eligible = [r for r in staying if not r.is_pe7]
    current = [r for r in eligible if r.desk_on(year_start) == DESK_NON_EXEMPT]
    others = [r for r in eligible if r.desk_on(year_start) != DESK_NON_EXEMPT]
    order = list(rng.permutation(len(others)))
    chosen = (current + [others[int(i)] for i in order])[:non_exempt_needed]
    chosen_ids = {r.number for r in chosen}
    for recruiter in staying:
        desk = DESK_NON_EXEMPT if recruiter.number in chosen_ids else DESK_EXEMPT
        recruiter.set_desk(max(year_start, recruiter.start), desk)


def _staff_managers(
    rng: np.random.Generator,
    first: _Recruiter,
    config: GeneratorConfig,
    numbers: list[int],
) -> list[_Recruiter]:
    """The unit's recruiting manager seat over time: departures, vacancies, successors.

    The vacancy is a beta draw within ``recruiting_manager_vacancy_days`` whose mean
    depends on the seat's level (successors keep the seat's level).
    """
    settings = config.recruiters
    window_end = _day(config.window.end.isoformat())
    low, high = settings.recruiting_manager_vacancy_days
    mean = settings.vacancy_mean_days(first.level_code)
    fraction = (mean - low) / (high - low)
    seat = [first]
    manager = first
    while True:
        leave_day = None
        for year in range(config.window.start.year, config.window.end.year + 1):
            year_start, year_end = _day(f"{year}-01-01"), min(_day(f"{year}-12-31"), window_end)
            earliest = max(manager.start + 1, year_start)
            if earliest > year_end:
                continue
            chance = exit_chance_between(
                settings.recruiting_manager_annual_exit_rate, earliest, year_end
            )
            if rng.random() < chance:
                leave_day = int(rng.integers(earliest, year_end + 1))
                break
        if leave_day is None:
            return seat
        manager.end, manager.end_reason = leave_day, END_LEFT
        vacancy = low + (high - low) * rng.beta(
            VACANCY_BETA_CONCENTRATION * fraction, VACANCY_BETA_CONCENTRATION * (1 - fraction)
        )
        start = leave_day + round(float(vacancy))
        if start > window_end:
            return seat
        numbers[0] += 1
        manager = _Recruiter(
            numbers[0], first.unit, ROLE_RECRUITING_MANAGER, start, level_code=first.level_code
        )
        seat.append(manager)


def plan_recruiters(
    rng: np.random.Generator,
    requisitions: pd.DataFrame,
    config: GeneratorConfig,
    workers: pd.DataFrame | None = None,
) -> RecruiterPlan:
    """Staff each unit's recruiting team and assign every requisition.

    ``requisitions`` needs ``evergreen_role_id`` (null for ordinary postings),
    ``level_code`` and ``is_exempt``. ``workers`` (the starting workforce) supplies
    worker IDs and levels for the staff on the team at the start: People-function
    employees of the unit.
    """
    team_size = recruiters_needed(requisitions, config)
    numbers = [0]
    window_start = _day(config.window.start.isoformat())
    staff: list[_Recruiter] = []
    first_managers: list[_Recruiter] = []
    for unit, needs in team_size.groupby("business_unit_code"):
        pe7_count = config.planted_effects.pe7_recruiters_by_unit.get(str(unit), 0)
        numbers[0] += 1
        manager = _Recruiter(numbers[0], str(unit), ROLE_RECRUITING_MANAGER, window_start)
        first_managers.append(manager)
        staff.append(manager)
        staff.extend(_staff_unit(rng, str(unit), needs, pe7_count, config, numbers))
    if workers is not None:
        floors = recruiting_manager_level_floors(requisitions, config)
        _link_starting_staff(rng, staff, workers, window_start, floors)
    for manager in first_managers:
        staff.extend(_staff_managers(rng, manager, config, numbers)[1:])

    assignments = _assign(rng, requisitions, staff, team_size, config)
    recruiters = pd.DataFrame(
        {
            "recruiter_id": [recruiter_id(r.number) for r in staff],
            "business_unit_code": [r.unit for r in staff],
            "role": [r.role for r in staff],
            "worker_id": pd.array([r.worker_id for r in staff], dtype="string"),
            "level_code": pd.array([r.level_code for r in staff], dtype="string"),
            "start_date": _to_dates([r.start for r in staff]),
            "end_date": _to_dates([r.end for r in staff]),
            "end_reason": [r.end_reason for r in staff],
            "is_pe7": [r.is_pe7 for r in staff],
            "capacity": [r.capacity if r.role == ROLE_RECRUITER else np.nan for r in staff],
        }
    ).sort_values("recruiter_id", ignore_index=True)
    return RecruiterPlan(
        recruiters=recruiters,
        assignments=assignments,
        team_size=team_size,
        desks=_desk_history(staff),
    )


def _desk_history(staff: list[_Recruiter]) -> pd.DataFrame:
    rows = []
    for recruiter in staff:
        if recruiter.role != ROLE_RECRUITER:
            continue
        stints = recruiter.desks
        for index, (since, desk) in enumerate(stints):
            until = stints[index + 1][0] if index + 1 < len(stints) else recruiter.end
            rows.append((recruiter_id(recruiter.number), desk, since, until))
    return pd.DataFrame(
        {
            "recruiter_id": [row[0] for row in rows],
            "desk": [row[1] for row in rows],
            "start_date": _to_dates([row[2] for row in rows]),
            "end_date": _to_dates([row[3] for row in rows]),
        }
    )


def _to_dates(days: list[int | None]) -> pd.Series:
    values = np.array([np.iinfo(np.int64).min if d is None else d for d in days], dtype=np.int64)
    dates = values.astype("datetime64[D]").astype("datetime64[ns]")
    return pd.Series(np.where(values == np.iinfo(np.int64).min, np.datetime64("NaT", "ns"), dates))


def _level_number(level_code: str) -> int:
    return int(level_code[1:])


def recruiting_manager_level_floors(
    requisitions: pd.DataFrame, config: GeneratorConfig
) -> dict[str, int]:
    """Lowest recruiting manager level per unit: a percentile of its openings' levels."""
    percentile = config.recruiters.recruiting_manager_level_floor_percentile
    levels = requisitions.assign(number=requisitions["level_code"].str[1:].astype(int))
    return {
        str(unit): int(np.percentile(group["number"], percentile, method="inverted_cdf"))
        for unit, group in levels.groupby("business_unit_code")
    }


def _link_starting_staff(
    rng: np.random.Generator,
    staff: list[_Recruiter],
    workers: pd.DataFrame,
    window_start: int,
    level_floors: dict[str, int],
) -> None:
    """Give the team on the start date worker IDs and levels from the unit's People staff.

    Recruiting managers come from the unit's People-function managers at or above the
    unit's level floor. A unit with none gets no worker record, and a level drawn from
    the People-function managers company-wide at or above its floor (the highest level
    there is, if none reach it).
    """
    people = workers[workers["job_function"].eq("People")]
    managers = people[people["is_people_manager"]]
    company_levels = managers["level_code"].dropna().astype(str).to_numpy(dtype=object)
    for unit in sorted({r.unit for r in staff}):
        floor = level_floors[unit]
        in_unit = people[people["business_unit_code"].eq(unit)]
        unit_managers = in_unit[in_unit["is_people_manager"]]
        eligible = unit_managers[
            unit_managers["level_code"].map(_level_number, na_action="ignore") >= floor
        ]
        for role, pool in (
            (ROLE_RECRUITING_MANAGER, eligible),
            (ROLE_RECRUITER, in_unit[~in_unit["is_people_manager"]]),
        ):
            starting = [
                r for r in staff if r.unit == unit and r.role == role and r.start == window_start
            ]
            order = rng.permutation(len(pool))
            chosen = pool.iloc[order[: len(starting)]]
            for recruiter, (_, worker) in zip(starting, chosen.iterrows(), strict=False):
                recruiter.worker_id = str(worker["worker_id"])
                recruiter.level_code = str(worker["level_code"])
            if role == ROLE_RECRUITING_MANAGER:
                for recruiter in starting[len(chosen) :]:
                    recruiter.level_code = _draw_company_level(rng, company_levels, floor)


def _draw_company_level(rng: np.random.Generator, levels: ObjectArray, floor: int) -> str | None:
    """A level from the company's People-function managers at or above ``floor``."""
    if not len(levels):
        return None
    numbers = np.array([_level_number(level) for level in levels])
    at_or_above = levels[numbers >= floor]
    if not len(at_or_above):
        at_or_above = levels[numbers == numbers.max()]
    return str(at_or_above[int(rng.integers(len(at_or_above)))])


def _pe7_evergreen_roles(
    rng: np.random.Generator,
    frame: pd.DataFrame,
    recruiters: list[_Recruiter],
    config: GeneratorConfig,
) -> dict[str, _Recruiter]:
    """Evergreen roles steered to each PE7 recruiter: a draw in the configured range,
    capped by the evergreen roles their unit has (shared among the unit's PE7 recruiters)."""
    low, high = config.planted_effects.pe7_evergreen_roles_per_recruiter
    evergreen = frame[frame["is_evergreen"]].drop_duplicates("group")
    steered: dict[str, _Recruiter] = {}
    for unit in sorted({r.unit for r in recruiters if r.is_pe7}):
        roles = list(evergreen.loc[evergreen["unit"].eq(unit), "group"])
        available = [roles[int(i)] for i in rng.permutation(len(roles))]
        for recruiter in [r for r in recruiters if r.is_pe7 and r.unit == unit]:
            wanted = int(rng.integers(low, high + 1))
            taken, available = available[:wanted], available[wanted:]
            for group in taken:
                steered[str(group)] = recruiter
    return steered


def _assign(
    rng: np.random.Generator,
    requisitions: pd.DataFrame,
    staff: list[_Recruiter],
    team_size: pd.DataFrame,
    config: GeneratorConfig,
) -> pd.DataFrame:
    """Assign requisitions by group (posting or evergreen role); reassign on departures."""
    ceiling = config.recruiters.max_open_requisitions
    start, end = expected_open_days(requisitions, config)
    group_of = (
        requisitions["evergreen_role_id"]
        .fillna(requisitions["usajobs_control_number"].astype(str))
        .to_numpy(dtype=object)
    )
    frame = pd.DataFrame(
        {
            "group": group_of,
            "is_evergreen": requisitions["evergreen_role_id"].notna().to_numpy(),
            "unit": requisitions["business_unit_code"].to_numpy(),
            "requisition_id": requisitions["requisition_id"].to_numpy(),
            "is_exempt": requisitions["is_exempt"].to_numpy(dtype=bool),
            "weight": workload_weights(requisitions, config),
            "start": start,
            "end": end,
        }
    ).sort_values(["start", "requisition_id"])
    members = {
        str(group): rows[["requisition_id", "start", "end", "weight"]].to_numpy(dtype=object)
        for group, rows in frame.groupby("group", sort=False)
    }
    by_group = frame.groupby("group", sort=False)
    group_start = by_group["start"].min()
    group_unit = by_group["unit"].first()
    group_exempt = by_group["is_exempt"].first()
    has_desk = team_size.set_index(["business_unit_code", "year"])["has_non_exempt_desk"]
    recruiters = [r for r in staff if r.role == ROLE_RECRUITER]
    by_unit: dict[str, list[_Recruiter]] = {}
    for recruiter in recruiters:
        by_unit.setdefault(recruiter.unit, []).append(recruiter)
    steered = _pe7_evergreen_roles(rng, frame, recruiters, config)

    # Events: departures (kind 0) before group arrivals (kind 1) on the same day.
    events: list[tuple[int, int, str]] = [
        (int(r.end), 0, recruiter_id(r.number)) for r in recruiters if r.end is not None
    ]
    events += [(int(day), 1, str(group)) for group, day in group_start.items()]
    events.sort()
    lookup = {recruiter_id(r.number): r for r in recruiters}
    rows: list[tuple[str, str, int, str]] = []

    def desk_for(group: str, day: int) -> str:
        year = int(np.datetime64(day, "D").astype("datetime64[Y]").astype(int)) + 1970
        unit = str(group_unit[group])
        split = bool(has_desk.get((unit, year), False))
        return DESK_NON_EXEMPT if split and not bool(group_exempt[group]) else DESK_EXEMPT

    def pick(
        unit: str, day: int, desk: str, size: int, excluding: _Recruiter | None = None
    ) -> _Recruiter:
        active = [r for r in by_unit[unit] if r.active_on(day) and r is not excluding]
        if not active:  # gap between a departure and a replacement: next to start
            later = [r for r in by_unit[unit] if r.start > day and r is not excluding]
            active = [min(later, key=lambda r: r.start)] if later else by_unit[unit][:1]
        on_desk = [r for r in active if r.desk_on(day) == desk] or active
        loads = [r.load_on(day) for r in on_desk]
        room = [i for i, (count, _) in enumerate(loads) if count + size <= ceiling]
        if not room:  # nobody has room for the whole group: whoever is furthest below the ceiling
            room = [i for i, (count, _) in enumerate(loads) if count == min(c for c, _ in loads)]
        ratios = np.array([loads[i][1] / on_desk[i].capacity for i in room])
        lightest = np.flatnonzero(np.isclose(ratios, ratios.min()))
        return on_desk[room[int(lightest[int(rng.integers(len(lightest)))])]]

    for day, kind, key in events:
        if kind == 1:
            group_members = members[key]
            recruiter = steered.get(key) or pick(
                str(group_unit[key]), day, desk_for(key, day), len(group_members)
            )
            recruiter.groups.add(key)
            for requisition, req_start, req_end, weight in group_members:
                recruiter.add(int(req_end), float(weight))
                rows.append(
                    (str(requisition), recruiter_id(recruiter.number), int(req_start), ASSIGNED)
                )
            continue
        leaving = lookup[key]
        for group in sorted(leaving.groups):
            still_open = [m for m in members[group] if int(m[2]) > day]
            if not still_open:
                continue
            successor = pick(
                leaving.unit, day, desk_for(group, day), len(still_open), excluding=leaving
            )
            successor.groups.add(group)
            for requisition, req_start, req_end, weight in still_open:
                successor.add(int(req_end), float(weight))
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


def recruiter_on_date(
    plan: RecruiterPlan, requisition_ids: pd.Series, dates: pd.Series
) -> pd.Series:
    """The recruiter holding each requisition on each date (latest assignment on or before it)."""
    query = pd.DataFrame(
        {"requisition_id": requisition_ids.to_numpy(), "date": dates.to_numpy()}
    ).reset_index(names="row")
    history = plan.assignments.rename(columns={"assigned_date": "date"})
    matched = pd.merge_asof(
        query.sort_values("date"),
        history.sort_values("date"),
        on="date",
        by="requisition_id",
        direction="backward",
    )
    # Moves before the first assignment date (rare: approval later than a move) use the first.
    first = plan.assignments.drop_duplicates("requisition_id").set_index("requisition_id")
    fallback = matched["requisition_id"].map(first["recruiter_id"])
    recruiter = matched["recruiter_id"].fillna(fallback)
    return pd.Series(recruiter.to_numpy(), index=matched["row"].to_numpy()).sort_index()
