"""Tests for recruiting teams, assignments and badly recorded moves."""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from generator.config import BAD_MOVE_TYPES, GeneratorConfig, load_config
from generator.recruiters import (
    ASSIGNED,
    DESK_NON_EXEMPT,
    REASSIGNED,
    ROLE_RECRUITER,
    ROLE_RECRUITING_MANAGER,
    RecruiterPlan,
    _Recruiter,
    _staff_managers,
    expected_open_days,
    plan_recruiters,
    recruiters_needed,
    recruiting_manager_level_floors,
)
from generator.simulate_recruiting import flag_badly_recorded_moves

UNITS = ("SHIP", "INFO", "RSCH", "STRAT")


@pytest.fixture(scope="module")
def config() -> GeneratorConfig:
    return load_config()


def _requisitions(
    count_by_unit: dict[str, int],
    year_count: int = 10,
    evergreen_every: int = 0,
    non_exempt_every: int = 0,
) -> pd.DataFrame:
    """Requisitions spread evenly over the window; every n-th posting joins an evergreen role
    (or is non-exempt). Levels cycle L3-L9 so workload weights vary."""
    rows = []
    rng = np.random.default_rng(1)
    control = 1
    for unit, per_year in count_by_unit.items():
        for year in range(2017, 2017 + year_count):
            for _ in range(per_year):
                opened = pd.Timestamp(f"{year}-01-01") + pd.Timedelta(
                    days=int(rng.integers(0, 330))
                )
                role = (
                    f"EG-{unit}-{(control // evergreen_every) % 10}"  # ten roles per unit
                    if evergreen_every and control % evergreen_every == 0
                    else None
                )
                rows.append(
                    {
                        "usajobs_control_number": control,
                        "requisition_id": f"{control}-01",
                        "business_unit_code": unit,
                        "job_function": "Engineering",
                        "level_code": f"L{3 + control % 7}",
                        "is_exempt": not (non_exempt_every and control % non_exempt_every == 0),
                        "approved_date": opened,
                        "position_close_date": opened + pd.Timedelta(days=14),
                        "evergreen_role_id": role,
                    }
                )
                control += 1
    return pd.DataFrame(rows)


def test_team_size_follows_volume_at_the_workload_target(config: GeneratorConfig) -> None:
    # Each requisition is open ~14 + 53 days; 1,000 a year keeps ~180 open (13 recruiters).
    requisitions = _requisitions({"SHIP": 1000, "INFO": 20, "RSCH": 200, "STRAT": 50})
    needed = recruiters_needed(requisitions, config).set_index(["business_unit_code", "year"])
    middle = needed.xs(2020, level="year")
    settings = config.recruiters
    averages = middle["average_open_requisitions"].astype(float).to_dict()
    teams = middle["recruiters_needed"].astype(int).to_dict()
    for unit in UNITS:
        expected = averages[unit] / settings.open_requisitions_per_recruiter
        assert abs(teams[unit] - max(1.0, expected)) <= 1.0  # desks round separately
    assert teams["INFO"] == 1  # never below one recruiter
    assert teams["SHIP"] == pytest.approx(
        averages["SHIP"] / settings.open_requisitions_per_recruiter, abs=1.5
    )  # steady volume: sized on the average


def test_non_exempt_desk_only_where_volume_supports_one(config: GeneratorConfig) -> None:
    # A fifth of requisitions non-exempt: SHIP's share needs several recruiters, INFO's none.
    requisitions = _requisitions(
        {"SHIP": 1500, "INFO": 60, "RSCH": 60, "STRAT": 60}, year_count=3, non_exempt_every=5
    )
    plan = plan_recruiters(np.random.default_rng(11), requisitions, config)
    team = plan.team_size.set_index(["business_unit_code", "year"])
    assert team.loc[("SHIP", 2018), "has_non_exempt_desk"]
    assert not team.loc[("INFO", 2018), "has_non_exempt_desk"]
    assert int(team["recruiters_needed_non_exempt"].astype(int)[("SHIP", 2018)]) >= 1
    # Non-exempt requisitions in SHIP go to recruiters on the non-exempt desk.
    first = plan.assignments[plan.assignments["reason"].eq(ASSIGNED)].merge(
        requisitions, on="requisition_id"
    )
    ship = first[first["business_unit_code"].eq("SHIP")]
    desks = plan.desks
    on_desk = ship.merge(desks, on="recruiter_id")
    on_desk = on_desk[
        (on_desk["start_date"] <= on_desk["assigned_date"])
        & (on_desk["end_date"].isna() | (on_desk["end_date"] > on_desk["assigned_date"]))
    ]
    in_2018 = on_desk["assigned_date"].dt.year.eq(2018)
    assert (on_desk.loc[in_2018 & ~on_desk["is_exempt"], "desk"] == DESK_NON_EXEMPT).mean() > 0.95
    assert (on_desk.loc[in_2018 & on_desk["is_exempt"], "desk"] != DESK_NON_EXEMPT).all()
    # PE7 recruiters stay on the exempt desk.
    pe7 = plan.recruiters.loc[plan.recruiters["is_pe7"], "recruiter_id"]
    assert not desks.loc[desks["recruiter_id"].isin(pe7), "desk"].eq(DESK_NON_EXEMPT).any()


def _share_of_days_above(plan: RecruiterPlan, requisitions: pd.DataFrame, limit: int) -> float:
    start, end = expected_open_days(requisitions, load_config())
    spans = pd.DataFrame({"requisition_id": requisitions["requisition_id"], "s": start, "e": end})
    held = plan.assignments.merge(spans, on="requisition_id")
    held["day"] = held["assigned_date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
    held = held.sort_values(["requisition_id", "day"])
    held["until"] = held.groupby("requisition_id")["day"].shift(-1).fillna(held["e"])
    days = np.arange(int(held["day"].min()), int(held["until"].max()))
    above = observed = 0
    for _, rows in held.groupby("recruiter_id"):
        open_count = np.searchsorted(np.sort(rows["day"]), days, side="right") - np.searchsorted(
            np.sort(rows["until"]), days, side="right"
        )
        above += int((open_count > limit).sum())
        observed += int((open_count > 0).sum())
    return above / observed


def test_soft_ceiling_reduces_time_above_it(config: GeneratorConfig) -> None:
    requisitions = _requisitions(
        {"SHIP": 600, "INFO": 200, "RSCH": 100, "STRAT": 100}, year_count=3
    )
    ceiling = config.recruiters.max_open_requisitions
    no_ceiling = replace(
        config, recruiters=replace(config.recruiters, max_open_requisitions=10_000)
    )
    with_ceiling = _share_of_days_above(
        plan_recruiters(np.random.default_rng(12), requisitions, config), requisitions, ceiling
    )
    without = _share_of_days_above(
        plan_recruiters(np.random.default_rng(12), requisitions, no_ceiling), requisitions, ceiling
    )
    assert with_ceiling < without
    plan = plan_recruiters(np.random.default_rng(12), requisitions, config)
    capacities = plan.recruiters.loc[plan.recruiters["role"].eq(ROLE_RECRUITER), "capacity"]
    low, high = config.recruiters.capacity_range
    assert capacities.between(low, high).all() and capacities.std() > 0.5


def test_volume_drop_shrinks_the_team(config: GeneratorConfig) -> None:
    busy = _requisitions({"SHIP": 1500, "INFO": 10, "RSCH": 10, "STRAT": 10}, year_count=5)
    quiet = _requisitions({"SHIP": 200, "INFO": 10, "RSCH": 10, "STRAT": 10}, year_count=5)
    quiet["usajobs_control_number"] += 100_000
    quiet["requisition_id"] = quiet["usajobs_control_number"].astype(str) + "-01"
    quiet["approved_date"] += pd.DateOffset(years=5)
    quiet["position_close_date"] += pd.DateOffset(years=5)
    plan = plan_recruiters(np.random.default_rng(2), pd.concat([busy, quiet]), config)
    staff = plan.recruiters[plan.recruiters["role"].eq(ROLE_RECRUITER)]
    ship = staff[staff["business_unit_code"].eq("SHIP")]

    def active(day: str) -> int:
        when = pd.Timestamp(day)
        return int(
            (
                (ship["start_date"] <= when) & (ship["end_date"].isna() | (ship["end_date"] > when))
            ).sum()
        )

    assert active("2019-07-01") > 2 * active("2024-07-01")
    assert ship["end_reason"].eq("Let go").any()


def _plan(config: GeneratorConfig) -> tuple[pd.DataFrame, RecruiterPlan]:
    requisitions = _requisitions(
        {"SHIP": 400, "INFO": 150, "RSCH": 60, "STRAT": 40}, evergreen_every=25
    )
    return requisitions, plan_recruiters(np.random.default_rng(3), requisitions, config)


def test_pe7_recruiters_by_unit_stay_the_whole_window(config: GeneratorConfig) -> None:
    _, plan = _plan(config)
    pe7 = plan.recruiters[plan.recruiters["is_pe7"]]
    assert pe7.groupby("business_unit_code").size().to_dict() == (
        config.planted_effects.pe7_recruiters_by_unit
    )
    assert pe7["end_date"].isna().all()
    assert (pe7["start_date"] == pd.Timestamp(config.window.start)).all()


def test_every_requisition_has_one_first_recruiter_per_posting_and_role(
    config: GeneratorConfig,
) -> None:
    requisitions, plan = _plan(config)
    first = plan.assignments[plan.assignments["reason"].eq(ASSIGNED)]
    assert first["requisition_id"].is_unique
    assert set(first["requisition_id"]) == set(requisitions["requisition_id"])
    with_role = first.merge(requisitions, on="requisition_id")
    evergreen = with_role[with_role["evergreen_role_id"].notna()]
    assert len(evergreen) > 0
    assert (evergreen.groupby("evergreen_role_id")["recruiter_id"].nunique() == 1).all()
    # Recruiters only work their own unit's requisitions.
    unit_of = plan.recruiters.set_index("recruiter_id")["business_unit_code"]
    assert (with_role["recruiter_id"].map(unit_of) == with_role["business_unit_code"]).all()


def test_reassignment_follows_a_departure_to_an_active_colleague(config: GeneratorConfig) -> None:
    requisitions, plan = _plan(config)
    history = plan.assignments.merge(
        requisitions[["requisition_id", "business_unit_code"]], on="requisition_id"
    )
    recruiters = plan.recruiters.set_index("recruiter_id")
    reassigned = history[history["reason"].eq(REASSIGNED)]
    assert len(reassigned) > 0
    previous = history.groupby("requisition_id")["recruiter_id"].shift()
    left_on = recruiters.loc[previous[reassigned.index], "end_date"].to_numpy()
    assert (reassigned["assigned_date"].to_numpy() >= left_on).all()
    successor = recruiters.loc[reassigned["recruiter_id"]]
    assert (
        successor["business_unit_code"].to_numpy() == reassigned["business_unit_code"].to_numpy()
    ).all()


def test_bad_moves_hit_the_rates_split_and_pe7_concentration(config: GeneratorConfig) -> None:
    recruiters = pd.DataFrame(
        {
            "recruiter_id": [f"U{n:04d}" for n in range(1, 21)],
            "is_pe7": [n <= 2 for n in range(1, 21)],
        }
    )
    count = 60_000
    rng = np.random.default_rng(4)
    owner = rng.integers(1, 21, count)
    assignments = pd.DataFrame(
        {
            "requisition_id": [f"R{n}" for n in range(count)],
            "recruiter_id": [f"U{n:04d}" for n in owner],
            "reason": ASSIGNED,
            "assigned_date": pd.Timestamp("2018-01-01"),
        }
    )
    plan = RecruiterPlan(recruiters=recruiters, assignments=assignments, team_size=pd.DataFrame())
    moves = pd.DataFrame(
        {
            "application_id": [f"A{n}" for n in range(count)],
            "from_requisition_id": assignments["requisition_id"],
            "to_requisition_id": "next",
            "move_date": pd.Timestamp("2019-01-01"),
            "reason": "Requisition filled",
            "is_evergreen_role": np.arange(count) % 2 == 0,
        }
    )
    flagged = flag_badly_recorded_moves(np.random.default_rng(6), moves, plan, config)
    issues = config.injected_issues
    bad = flagged["bad_move_type"].notna()
    evergreen = flagged["is_evergreen_role"]
    assert bad[evergreen].mean() == pytest.approx(issues.badly_recorded_moves_evergreen, abs=0.01)
    assert bad[~evergreen].mean() == pytest.approx(
        issues.badly_recorded_moves_within_posting, abs=0.005
    )
    assert flagged.loc[bad, "is_pe7_recruiter"].mean() == pytest.approx(
        config.planted_effects.pe7_share_of_badly_recorded_moves, abs=0.03
    )
    shares = flagged.loc[bad, "bad_move_type"].value_counts(normalize=True)
    for move_type in BAD_MOVE_TYPES:
        assert shares[move_type] == pytest.approx(
            issues.badly_recorded_move_split[move_type], abs=0.03
        )


def test_pe7_recruiters_get_steered_evergreen_roles(config: GeneratorConfig) -> None:
    requisitions, plan = _plan(config)
    first = plan.assignments[plan.assignments["reason"].eq(ASSIGNED)].merge(
        requisitions, on="requisition_id"
    )
    held = (
        first.dropna(subset=["evergreen_role_id"])
        .groupby("recruiter_id")["evergreen_role_id"]
        .nunique()
    )
    low, _ = config.planted_effects.pe7_evergreen_roles_per_recruiter
    pe7 = plan.recruiters[plan.recruiters["is_pe7"]]
    assert len(pe7) == sum(config.planted_effects.pe7_recruiters_by_unit.values())
    for _, recruiter in pe7.iterrows():  # ten roles per unit: enough for everyone's minimum
        assert held.get(recruiter["recruiter_id"], 0) >= low


def test_recruiting_managers_turn_over_with_level_based_vacancies(
    config: GeneratorConfig,
) -> None:
    settings = config.recruiters
    window_start = int(np.datetime64(config.window.start, "D").astype(np.int64))
    gaps: dict[str, list[int]] = {"L6": [], "L8": []}
    exits = 0
    manager_years = 0.0
    rng = np.random.default_rng(13)
    for _ in range(800):
        for level, level_gaps in gaps.items():
            first = _Recruiter(1, "SHIP", ROLE_RECRUITING_MANAGER, window_start, level_code=level)
            seat = _staff_managers(rng, first, config, [1])
            for previous, successor in pairwise(seat):
                assert previous.end is not None
                level_gaps.append(successor.start - previous.end)
            exits += sum(m.end is not None for m in seat)
            end = int(np.datetime64(config.window.end, "D").astype(np.int64))
            manager_years += sum(((m.end or end) - m.start) / 365.25 for m in seat)
    assert exits / manager_years == pytest.approx(
        settings.recruiting_manager_annual_exit_rate, abs=0.01
    )
    low, high = settings.recruiting_manager_vacancy_days
    for level, values in gaps.items():
        assert min(values) >= low and max(values) <= high
        assert np.mean(values) == pytest.approx(settings.vacancy_mean_days(level), abs=2.0)


def test_starting_team_takes_worker_ids_from_the_units_people_function(
    config: GeneratorConfig,
) -> None:
    requisitions = _requisitions({"SHIP": 400, "INFO": 50, "RSCH": 50, "STRAT": 50}, year_count=2)
    floors = recruiting_manager_level_floors(requisitions, config)
    assert set(floors.values()) == {8}  # levels run L3-L9 evenly: the 75th percentile is L8
    # People managers: SHIP has some at or above its floor, INFO only one below it, RSCH
    # one at it, STRAT none. Every unit has People staff to be recruiters.
    manager_levels = {"SHIP": ["L6", "L8", "L9"], "INFO": ["L6"], "RSCH": ["L8"], "STRAT": []}
    rows = []
    for unit in UNITS:
        rows += [(unit, "People", True, level) for level in manager_levels[unit]]
        rows += [(unit, "People", False, "L4")] * 40 + [(unit, "Finance", True, "L9")] * 3
    workers = pd.DataFrame(
        rows, columns=["business_unit_code", "job_function", "is_people_manager", "level_code"]
    ).assign(worker_id=lambda frame: [f"W{n:06d}" for n in range(1, len(frame) + 1)])
    plan = plan_recruiters(np.random.default_rng(7), requisitions, config, workers)
    staff = plan.recruiters
    starting = staff[staff["start_date"].eq(pd.Timestamp(config.window.start))]
    linked = starting.merge(workers, on="worker_id", suffixes=("", "_worker"))
    assert (linked["business_unit_code"] == linked["business_unit_code_worker"]).all()
    assert linked["job_function"].eq("People").all()
    assert (linked["level_code"] == linked["level_code_worker"]).all()
    managers = linked["role"].eq("Recruiting manager")
    assert linked.loc[managers, "is_people_manager"].all()
    assert not linked.loc[~managers, "is_people_manager"].any()
    assert starting.loc[starting["role"].eq("Recruiter"), "worker_id"].notna().all()

    # Recruiting managers: at or above the unit's floor, from the unit when it has one.
    first = starting[starting["role"].eq("Recruiting manager")].set_index("business_unit_code")
    level = first["level_code"].str[1:].astype(int)
    assert all(level[unit] >= floors[unit] for unit in UNITS)
    assert first.loc[["SHIP", "RSCH"], "worker_id"].notna().all()
    # None in the unit at or above the floor: no worker record, a company-wide level.
    assert first.loc[["INFO", "STRAT"], "worker_id"].isna().all()
    company = {"L8", "L9"}  # People managers company-wide at or above the floor
    assert set(first.loc[["INFO", "STRAT"], "level_code"]) <= company
    later = staff[staff["start_date"] > pd.Timestamp(config.window.start)]
    assert later["worker_id"].isna().all()  # the monthly simulation creates their records
    # Successors keep the seat's level.
    seats = staff[staff["role"].eq("Recruiting manager")].groupby("business_unit_code")
    assert (seats["level_code"].nunique() == 1).all()


def test_pe7_share_holds_when_they_have_no_evergreen_moves(config: GeneratorConfig) -> None:
    recruiters = pd.DataFrame(
        {"recruiter_id": ["U0001", "U0002", "U0003"], "is_pe7": [True, False, False]}
    )
    count = 60_000
    row = np.arange(count)
    evergreen = row % 20 == 0  # few evergreen moves, as in the real data
    # PE7 (U0001) holds only within-posting moves: a fifth of them.
    owner = np.where(row % 2 == 0, "U0002", "U0003").astype(object)
    owner[~evergreen & (row % 5 == 1)] = "U0001"
    assignments = pd.DataFrame(
        {
            "requisition_id": [f"R{n}" for n in range(count)],
            "recruiter_id": owner,
            "reason": ASSIGNED,
            "assigned_date": pd.Timestamp("2018-01-01"),
        }
    )
    plan = RecruiterPlan(recruiters=recruiters, assignments=assignments, team_size=pd.DataFrame())
    moves = pd.DataFrame(
        {
            "application_id": [f"A{n}" for n in range(count)],
            "from_requisition_id": assignments["requisition_id"],
            "to_requisition_id": "next",
            "move_date": pd.Timestamp("2019-01-01"),
            "reason": "Requisition filled",
            "is_evergreen_role": evergreen,
        }
    )
    flagged = flag_badly_recorded_moves(np.random.default_rng(8), moves, plan, config)
    bad = flagged["bad_move_type"].notna()
    assert flagged.loc[bad, "is_pe7_recruiter"].mean() == pytest.approx(
        config.planted_effects.pe7_share_of_badly_recorded_moves, abs=0.03
    )
    issues = config.injected_issues
    assert bad[evergreen].mean() == pytest.approx(issues.badly_recorded_moves_evergreen, abs=0.01)
    assert bad[~evergreen].mean() == pytest.approx(
        issues.badly_recorded_moves_within_posting, abs=0.005
    )
