"""Tests for reopening requisitions whose hire withdrew before starting."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from generator.config import GeneratorConfig, load_config
from generator.funnel import OUTCOME_DECLINED, OUTCOME_HIRED, OUTCOME_IN_PROCESS
from generator.inputs import prepare_requisitions
from generator.offers import STATUS_WITHDREW
from generator.pay import build_pay_bands
from generator.reopen import MOVE_REOPENED
from generator.simulate_recruiting import RecruitingResult, simulate_recruiting
from tests.generator_fixtures import company_requisitions, recruiting_postings


@pytest.fixture(scope="module")
def config() -> GeneratorConfig:
    # Every hire waiting for a full investigation withdraws, so the fixture has many reopens.
    base = load_config()
    return replace(base, clearance=replace(base.clearance, withdraw_during_full_investigation=1.0))


@pytest.fixture(scope="module")
def result(config: GeneratorConfig) -> RecruitingResult:
    postings = prepare_requisitions(recruiting_postings(), config)
    bands = build_pay_bands(prepare_requisitions(company_requisitions(), config))
    return simulate_recruiting(np.random.default_rng(11), postings, config, bands=bands)


def test_each_withdrawal_reopens_its_requisition_on_the_withdrawal_date(
    result: RecruitingResult,
) -> None:
    hires = result.offers.hires
    withdrawn = hires[hires["status"].eq(STATUS_WITHDREW)]
    assert len(withdrawn) >= 5
    requisitions = result.requisitions.set_index("requisition_id")
    assert (
        requisitions.loc[withdrawn["requisition_id"], "reopened_date"].to_numpy()
        == withdrawn["withdrawal_date"].to_numpy()
    ).all()
    reopened = result.requisitions[result.requisitions["reopened_from_requisition_id"].notna()]
    assert len(reopened) == len(withdrawn)
    assert set(reopened["reopened_from_requisition_id"]) == set(withdrawn["requisition_id"])
    source = requisitions.loc[reopened["reopened_from_requisition_id"]]
    assert (reopened["approved_date"].to_numpy() == source["reopened_date"].to_numpy()).all()
    assert (
        reopened["usajobs_control_number"].to_numpy() == source["usajobs_control_number"].to_numpy()
    ).all()
    assert reopened["recruiter_id"].notna().all()
    assignments = result.recruiters.assignments
    assert set(reopened["requisition_id"]) <= set(assignments["requisition_id"])


def test_reopened_requisitions_are_filled_after_they_open(result: RecruitingResult) -> None:
    requisitions = result.requisitions
    reopened = requisitions[requisitions["reopened_from_requisition_id"].notna()]
    filled = reopened[reopened["filled_date"].notna()]
    assert len(filled) > 0
    assert (filled["filled_date"] > filled["approved_date"]).all()
    applications = result.funnel.applications.set_index("application_id")
    fillers = applications.loc[filled["filling_application_id"]]
    assert fillers["outcome"].eq(OUTCOME_HIRED).all()
    assert (fillers["requisition_id"].to_numpy() == filled["requisition_id"].to_numpy()).all()
    # Every application on a reopened requisition arrived before it, or after it opened.
    on_reopened = result.funnel.applications[
        result.funnel.applications["requisition_id"].isin(reopened["requisition_id"])
    ]
    opened = on_reopened["requisition_id"].map(
        reopened.set_index("requisition_id")["approved_date"]
    )
    reposted = on_reopened["is_repost_application"]
    assert (on_reopened.loc[reposted, "application_date"] >= opened[reposted]).all()
    offers = on_reopened[on_reopened["offer_date"].notna()]
    assert (offers["offer_date"] > opened[offers.index]).all()


def test_runners_up_are_recent_interviewed_candidates_on_the_role(
    result: RecruitingResult, config: GeneratorConfig
) -> None:
    applications = result.funnel.applications
    reengaged = applications[applications["reengaged_date"].notna()]
    assert len(reengaged) > 0
    assert reengaged["was_offer_eligible"].all()
    assert reengaged["outcome"].isin([OUTCOME_HIRED, OUTCOME_DECLINED, OUTCOME_IN_PROCESS]).all()
    # Runners-up were turned away within the window before the reopening; candidates still
    # in process on the posting then (their earlier outcome came later) are re-engaged too.
    gap = (reengaged["reengaged_date"] - reengaged["reengaged_from_outcome_date"]).dt.days
    runners_up = reengaged[gap >= 0]
    assert (gap <= config.reopen.runner_up_window_days).all()
    assert runners_up["reengaged_from_outcome"].isin(["Position filled", "Not selected"]).all()
    assert reengaged["offer_date"].notna().all()
    assert (reengaged["offer_date"] > reengaged["reengaged_date"]).all()
    # Each re-engaged application moved to the reopened requisition and got an offer.
    moves = result.moves[result.moves["reason"].eq(MOVE_REOPENED)]
    assert set(moves["application_id"]) <= set(reengaged["application_id"])
    offers = result.offers.offers
    assert set(reengaged["application_id"]) <= set(offers["application_id"])
    assert offers["offer_id"].is_unique
    assert result.funnel.applications["application_id"].is_unique
    # Repost applications exist only where no earlier candidate filled the requisition.
    assert applications["is_repost_application"].any() or len(runners_up) == len(
        result.offers.hires[result.offers.hires["status"].eq(STATUS_WITHDREW)]
    )
