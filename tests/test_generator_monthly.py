"""Tests for the monthly workforce simulation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from generator.config import GeneratorConfig, load_config
from generator.inputs import prepare_requisitions
from generator.monthly import (
    ACTION_HIRE,
    ACTION_PAY,
    ACTION_PROMOTION,
    ACTION_REHIRE,
    ACTION_START,
    ACTION_TERMINATION,
    ACTION_TRANSFER,
    EXIT_VOLUNTARY,
    HM_ASSIGNED,
    LAYOFF_REASONS,
    REASON_DISMISSAL,
    REASON_RIF,
    ROLE_INDIVIDUAL,
    ROLE_MANAGER,
    ROLE_TEAM_LEAD,
    WorkforceHistory,
    simulate_workforce,
)
from generator.pay import build_pay_bands
from generator.simulate_recruiting import RecruitingResult, simulate_recruiting
from generator.workforce import StartingWorkforce, build_starting_workforce
from tests.generator_fixtures import company_requisitions, primary_locations, recruiting_postings


@pytest.fixture(scope="module")
def config() -> GeneratorConfig:
    base = load_config()
    return replace(base, company=replace(base.company, starting_headcount=600))


@pytest.fixture(scope="module")
def simulated(
    config: GeneratorConfig,
) -> tuple[StartingWorkforce, RecruitingResult, WorkforceHistory]:
    postings = prepare_requisitions(recruiting_postings(), config)
    bands = build_pay_bands(prepare_requisitions(company_requisitions(), config))
    locations = primary_locations(postings)
    rng = np.random.default_rng(23)
    starting = build_starting_workforce(rng, config, postings, locations, bands)
    recruiting = simulate_recruiting(rng, postings, config, starting.workers, bands)
    history = simulate_workforce(rng, starting, recruiting, postings, locations, bands, config)
    return starting, recruiting, history


@pytest.fixture(scope="module")
def history(
    simulated: tuple[StartingWorkforce, RecruitingResult, WorkforceHistory],
) -> WorkforceHistory:
    return simulated[2]


def test_monthly_headcount_reconciles_and_ends_at_the_active_workers(
    history: WorkforceHistory,
) -> None:
    counts = history.monthly_headcount
    flows = (
        counts["start"]
        + counts["hires"]
        - counts["exits"]
        + counts["transfers_in"]
        - counts["transfers_out"]
    )
    assert (flows == counts["end"]).all()
    last = counts[counts["month"].eq(counts["month"].max())].set_index("business_unit_code")["end"]
    workers = history.workers
    active = workers[workers["is_active"]].groupby("business_unit_code").size()
    assert last.sort_index().to_dict() == active.sort_index().to_dict()


def test_history_starts_with_the_start_or_a_hire_and_nothing_follows_an_exit(
    simulated: tuple[StartingWorkforce, RecruitingResult, WorkforceHistory],
) -> None:
    starting, _, history = simulated
    events = history.job_history
    first = events.groupby("worker_id").head(1).set_index("worker_id")
    starters = set(starting.workers["worker_id"])
    assert first.loc[list(starters), "action"].eq(ACTION_START).all()
    others = first[~first.index.isin(starters)]
    assert others["action"].isin([ACTION_HIRE, ACTION_REHIRE]).all()
    # Within each stint (hire to exit) nothing is dated after the exit.
    stint = events.groupby("worker_id")["action"].transform(
        lambda actions: actions.isin([ACTION_HIRE, ACTION_REHIRE, ACTION_START]).cumsum()
    )
    exits = events[events["action"].eq(ACTION_TERMINATION)].assign(stint=stint)
    exit_day = exits.set_index(["worker_id", "stint"])["effective_date"]
    keyed = events.assign(stint=stint).set_index(["worker_id", "stint"])
    has_exit = keyed.index.isin(exit_day.index)
    later = keyed[has_exit]["effective_date"] > exit_day.reindex(keyed[has_exit].index)
    assert not later.any()
    # The final state agrees with the history.
    last = events.groupby("worker_id").tail(1).set_index("worker_id")
    workers = history.workers.set_index("worker_id")
    assert (last["action"].ne(ACTION_TERMINATION) == workers.loc[last.index, "is_active"]).all()


def test_reporting_lines_point_at_active_people_managers(history: WorkforceHistory) -> None:
    workers = history.workers
    active = workers[workers["is_active"]].set_index("worker_id")
    managers = active["manager_worker_id"].dropna()
    assert managers.isin(active.index).all()
    assert active.loc[managers.unique(), "role_type"].eq(ROLE_MANAGER).all()
    assert active["manager_worker_id"].isna().sum() == 1  # the company head
    assert set(active["role_type"]) <= {ROLE_INDIVIDUAL, ROLE_MANAGER, ROLE_TEAM_LEAD}
    leads = active[active["role_type"].eq(ROLE_TEAM_LEAD)]
    assert leads["was_supervisory_hire"].all()


def test_exit_rate_and_split_follow_the_configured_targets(
    history: WorkforceHistory, config: GeneratorConfig
) -> None:
    counts = history.monthly_headcount
    person_years = counts["end"].sum() / 12
    terminations = history.terminations[~history.terminations["reason"].eq(REASON_RIF)]
    rate = len(terminations) / person_years
    assert rate == pytest.approx(config.exits.annual_rate, abs=0.02)
    shares = terminations["termination_type"].value_counts(normalize=True)
    for kind, share in config.exits.split.items():
        assert shares[kind.capitalize()] == pytest.approx(share, abs=0.05)


def test_merit_goes_to_those_hired_by_the_prior_year_end_each_april(
    history: WorkforceHistory,
) -> None:
    events = history.job_history
    merit = events[events["action"].eq(ACTION_PAY)]
    assert (
        merit["effective_date"].dt.month.eq(4).all() and merit["effective_date"].dt.day.eq(1).all()
    )
    hires = events[events["action"].isin([ACTION_HIRE, ACTION_REHIRE])]
    merged = merit.merge(
        hires[["worker_id", "effective_date"]], on="worker_id", suffixes=("", "_hire")
    )
    merged = merged[merged["effective_date_hire"] < merged["effective_date"]]
    latest = merged.groupby(["worker_id", "effective_date"])["effective_date_hire"].max()
    years = pd.DatetimeIndex(latest.index.get_level_values("effective_date")).year
    assert (latest.dt.year.to_numpy() < years.to_numpy()).all()


def test_promotions_raise_level_by_one_with_the_configured_raise(
    history: WorkforceHistory, config: GeneratorConfig
) -> None:
    events = history.job_history.copy()
    events["level"] = events["level_code"].str[1:].astype(int)
    events["previous_level"] = events.groupby("worker_id")["level"].shift()
    events["previous_salary"] = events.groupby("worker_id")["annual_salary"].shift()
    promotions = events[events["action"].eq(ACTION_PROMOTION)]
    assert len(promotions) > 20
    assert (promotions["level"] == promotions["previous_level"] + 1).all()
    increase = promotions["annual_salary"] / promotions["previous_salary"] - 1
    assert (increase >= config.promotions.pay_increase[0] - 0.01).all()


def test_rehires_come_from_eligible_exits_in_the_same_function(
    history: WorkforceHistory, config: GeneratorConfig
) -> None:
    events = history.job_history
    rehires = events[events["action"].eq(ACTION_REHIRE)]
    links = history.ground_truth["rehires_with_new_id"]
    original_of = dict(zip(links["new_worker_id"], links["original_worker_id"], strict=True))
    rehires = rehires.assign(original_id=[original_of.get(w, w) for w in rehires["worker_id"]])
    assert len(rehires) > 0
    terminations = history.terminations
    low, high = config.rehires.voluntary_gap_months
    for original_id, rehired_on, job_function in zip(
        rehires["original_id"], rehires["effective_date"], rehires["job_function"], strict=True
    ):
        before = terminations[
            terminations["worker_id"].eq(str(original_id))
            & (terminations["termination_date"] < rehired_on)
        ].iloc[-1]
        assert before["reason"] != REASON_DISMISSAL
        months = (rehired_on - before["termination_date"]).days / (365.25 / 12)
        if before["termination_type"] == EXIT_VOLUNTARY:
            assert low - 0.01 <= months <= high + 0.01
        else:
            assert before["reason"] in LAYOFF_REASONS
        prior = events[
            events["worker_id"].eq(str(original_id)) & events["action"].eq(ACTION_TERMINATION)
        ]
        assert job_function in set(prior["job_function"])


def test_business_unit_transfers_keep_the_job_function(history: WorkforceHistory) -> None:
    events = history.job_history.copy()
    events["previous_unit"] = events.groupby("worker_id")["business_unit_code"].shift()
    events["previous_function"] = events.groupby("worker_id")["job_function"].shift()
    moves = events[events["action"].eq(ACTION_TRANSFER) & events["reason"].eq("New business unit")]
    assert (moves["business_unit_code"] != moves["previous_unit"]).all()
    assert (moves["job_function"] == moves["previous_function"]).all()


def test_reduction_in_force_hits_its_unit_in_its_month(
    history: WorkforceHistory, config: GeneratorConfig
) -> None:
    effects = config.planted_effects
    rif = history.terminations[history.terminations["reason"].eq(REASON_RIF)]
    assert set(rif["worker_id"]) == set(history.ground_truth["pe5_reduction_in_force"]["worker_id"])
    assert rif["termination_date"].dt.to_period("M").eq(pd.Period(effects.pe5_month, "M")).all()
    units = history.workers.set_index("worker_id").loc[rif["worker_id"], "business_unit_code"]
    assert units.eq(effects.pe5_business_unit).all()


def test_each_approved_requisition_gets_a_hiring_manager_employed_then(
    simulated: tuple[StartingWorkforce, RecruitingResult, WorkforceHistory],
) -> None:
    _, recruiting, history = simulated
    assigned = history.hiring_managers
    first = assigned[assigned["reason"].eq(HM_ASSIGNED)]
    assert set(first["requisition_id"]) == set(recruiting.requisitions["requisition_id"])
    exits = history.workers.set_index("worker_id")["termination_date"]
    left = assigned["worker_id"].map(exits)
    # Rehired managers aside, nobody is assigned after leaving for good.
    assert ((left.isna()) | (left >= assigned["assigned_date"])).mean() > 0.99
