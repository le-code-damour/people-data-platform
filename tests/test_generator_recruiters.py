"""Tests for recruiting teams, assignments and badly recorded moves."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from generator.config import BAD_MOVE_TYPES, GeneratorConfig, load_config
from generator.recruiters import (
    ASSIGNED,
    REASSIGNED,
    ROLE_RECRUITER,
    RecruiterPlan,
    plan_recruiters,
    recruiters_needed,
)
from generator.simulate_recruiting import flag_badly_recorded_moves

UNITS = ("SHIP", "INFO", "RSCH", "STRAT")


@pytest.fixture(scope="module")
def config() -> GeneratorConfig:
    return load_config()


def _requisitions(
    count_by_unit: dict[str, int], year_count: int = 10, evergreen_every: int = 0
) -> pd.DataFrame:
    """Requisitions spread evenly over the window; every n-th posting joins an evergreen role."""
    rows = []
    rng = np.random.default_rng(1)
    control = 1
    for unit, per_year in count_by_unit.items():
        for year in range(2017, 2017 + year_count):
            for _ in range(per_year):
                opened = pd.Timestamp(f"{year}-01-01") + pd.Timedelta(
                    days=int(rng.integers(0, 330))
                )
                role = f"EG-{unit}" if evergreen_every and control % evergreen_every == 0 else None
                rows.append(
                    {
                        "usajobs_control_number": control,
                        "requisition_id": f"{control}-01",
                        "business_unit_code": unit,
                        "job_function": "Engineering",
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
    target = config.recruiters.open_requisitions_per_recruiter
    for unit in UNITS:
        average = float(middle["average_open_requisitions"].astype(float)[unit])
        assert middle.loc[unit, "recruiters_needed"] == max(1, round(average / target))
    assert middle.loc["INFO", "recruiters_needed"] == 1  # never below one recruiter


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


def test_starting_team_takes_worker_ids_from_the_units_people_function(
    config: GeneratorConfig,
) -> None:
    requisitions = _requisitions({"SHIP": 400, "INFO": 50, "RSCH": 50, "STRAT": 50}, year_count=2)
    workers = pd.DataFrame(
        {
            "worker_id": [f"W{n:06d}" for n in range(1, 201)],
            "business_unit_code": [UNITS[n % 4] for n in range(200)],
            "job_function": ["People" if (n // 4) % 2 == 0 else "Finance" for n in range(200)],
            "is_people_manager": [(n // 4) % 10 == 0 for n in range(200)],
        }
    )
    plan = plan_recruiters(np.random.default_rng(7), requisitions, config, workers)
    staff = plan.recruiters
    starting = staff[staff["start_date"].eq(pd.Timestamp(config.window.start))]
    linked = starting.merge(workers, on="worker_id", suffixes=("", "_worker"))
    assert len(linked) == len(starting)
    assert (linked["business_unit_code"] == linked["business_unit_code_worker"]).all()
    assert linked["job_function"].eq("People").all()
    managers = linked["role"].eq("Recruiting manager")
    assert linked.loc[managers, "is_people_manager"].all()
    assert not linked.loc[~managers, "is_people_manager"].any()
    later = staff[staff["start_date"] > pd.Timestamp(config.window.start)]
    assert later["worker_id"].isna().all()  # the monthly simulation creates their records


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
