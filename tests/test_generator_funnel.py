"""Tests for the external applicant funnel, attachments and moves (via simulate_recruiting)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from generator.config import GeneratorConfig, load_config
from generator.funnel import (
    OUTCOME_HIRED,
    OUTCOME_IN_PROCESS,
    OUTCOME_POSITION_CLOSED,
    OUTCOMES,
    STAGE_NAMES,
    _draw_stage_days,
    mean_applicants_per_opening,
)
from generator.inputs import prepare_requisitions
from generator.simulate_recruiting import RecruitingResult, simulate_recruiting
from tests.generator_fixtures import recruiting_postings, requisition_row


@pytest.fixture(scope="module")
def config() -> GeneratorConfig:
    return load_config()


@pytest.fixture(scope="module")
def postings(config: GeneratorConfig) -> pd.DataFrame:
    return prepare_requisitions(recruiting_postings(), config)


@pytest.fixture(scope="module")
def result(postings: pd.DataFrame, config: GeneratorConfig) -> RecruitingResult:
    return simulate_recruiting(np.random.default_rng(5), postings, config)


def _prepared(config: GeneratorConfig, *rows: dict[str, object]) -> pd.DataFrame:
    """Prepared postings: the given rows first, plus one each in PE4's and PE5's units."""
    units = [
        requisition_row(8001, business_unit_code=config.planted_effects.pe4_business_unit),
        requisition_row(8002, business_unit_code=config.planted_effects.pe5_business_unit),
    ]
    return prepare_requisitions(pd.DataFrame([*rows, *units]), config)


def _role_of_requisition(result: RecruitingResult) -> pd.Series:
    requisitions = result.requisitions.set_index("requisition_id")
    return requisitions["evergreen_role_id"].fillna(
        requisitions["usajobs_control_number"].astype(str)
    )


def test_applicant_means_average_the_company_target(config: GeneratorConfig) -> None:
    postings = _prepared(
        config,
        requisition_row(1, job_function="Engineering", posting_audience="Open", openings_to_fill=2),
        requisition_row(2, job_function="Engineering", posting_audience="Restricted"),
        requisition_row(3, job_function="Business Operations", posting_audience="Restricted"),
    )
    means = mean_applicants_per_opening(postings, config)
    openings = postings["openings_to_fill"]
    assert (means * openings).sum() / openings.sum() == pytest.approx(70.0)
    by_id = means.set_axis(postings["usajobs_control_number"])
    assert by_id[1] / by_id[2] == pytest.approx(3.0)
    # Gem: Engineering 0.2% vs Operations 0.8% Application -> Hire, so 4x the applicants.
    assert by_id[2] / by_id[3] == pytest.approx(4.0)


def test_each_external_requisition_is_filled_once_and_after_approval(
    result: RecruitingResult,
) -> None:
    requisitions = result.requisitions
    external = int(requisitions["fill_type"].eq("external").sum())
    funnel = result.funnel
    assert funnel.external_hires + funnel.unfilled_external_openings == external
    assert funnel.unfilled_external_openings <= max(1, external // 50)

    fills = funnel.requisition_fills
    assert fills["requisition_id"].is_unique and fills["application_id"].is_unique
    filled = requisitions.set_index("requisition_id").loc[fills["requisition_id"]]
    assert filled["fill_type"].eq("external").all()
    assert (fills["filled_date"].to_numpy() >= filled["approved_date"].to_numpy()).all()

    applications = funnel.applications.set_index("application_id")
    # Every offer, accepted or not, waits for its requisition's approval.
    offers = applications[applications["offer_date"].notna()]
    approved = requisitions.set_index("requisition_id")["approved_date"]
    assert offers["offer_requisition_id"].notna().all()
    assert (
        offers["offer_date"].to_numpy() >= approved[offers["offer_requisition_id"]].to_numpy()
    ).all()
    assert applications.loc[applications["offer_date"].isna(), "offer_requisition_id"].isna().all()

    hires = applications[applications["outcome"].eq(OUTCOME_HIRED)]
    assert set(hires.index) == set(fills["application_id"])
    assert (
        hires.loc[fills["application_id"], "requisition_id"].to_numpy()
        == fills["requisition_id"].to_numpy()
    ).all()


def test_outcomes_and_stage_dates_are_consistent(
    result: RecruitingResult, config: GeneratorConfig
) -> None:
    applications = result.funnel.applications
    assert set(applications["outcome"]) <= set(OUTCOMES)
    window_end = pd.Timestamp(config.window.end)
    assert (applications["application_date"] <= window_end).all()
    in_process = applications["outcome"].eq(OUTCOME_IN_PROCESS)
    assert applications.loc[in_process, "outcome_date"].isna().all()
    decided = applications[~in_process]
    assert decided["outcome_date"].notna().all()
    assert (decided["outcome_date"] > decided["application_date"]).all()
    assert (decided["outcome_date"] <= window_end + pd.Timedelta(days=1)).all()

    # A stage date is shown exactly when the candidate reached that stage.
    rank = applications["furthest_stage"].map({name: i for i, name in enumerate(STAGE_NAMES)})
    columns = [
        "recruiter_screen_date",
        "hiring_manager_review_date",
        "interview_date",
        "offer_date",
    ]
    for stage, column in enumerate(columns, start=1):
        assert (applications[column].notna() == (rank >= stage)).all(), column
    offered = applications[applications["offer_date"].notna()]
    assert (offered["offer_date"] > offered["interview_date"]).all()


def test_still_open_postings_leave_candidates_in_process(result: RecruitingResult) -> None:
    on_open = result.funnel.applications[
        result.funnel.applications["usajobs_control_number"].eq(9007)
    ]
    assert len(on_open) > 0
    assert not on_open["outcome"].eq(OUTCOME_POSITION_CLOSED).any()
    assert on_open["outcome"].isin([OUTCOME_IN_PROCESS, "Rejected", "Withdrew"]).all()
    assert on_open["outcome"].eq(OUTCOME_IN_PROCESS).any()


def test_only_roles_without_a_hire_close_their_pipeline(result: RecruitingResult) -> None:
    applications = result.funnel.applications
    role = applications["evergreen_role_id"].fillna(
        applications["usajobs_control_number"].astype(str)
    )
    hiring_roles = set(
        _role_of_requisition(result)[
            result.requisitions.set_index("requisition_id")["fill_type"].notna()
        ]
    )
    closed = applications["outcome"].eq(OUTCOME_POSITION_CLOSED)
    assert closed.any()
    assert not role[closed].isin(hiring_roles).any()


def test_applications_average_the_target_including_top_ups(
    result: RecruitingResult, config: GeneratorConfig
) -> None:
    per_requisition = len(result.funnel.applications) / len(result.requisitions)
    # A loose bound on this small fixture (a third of its drawn applicants cannot apply, so
    # the one-step correction is noisy); the self-check holds the real data to +/- 3.
    assert per_requisition == pytest.approx(config.applicants.mean_per_opening_company, rel=0.3)
    # Some drawn applicants could not apply (no approved requisition open), and the pool
    # was drawn larger to keep the target.
    assert result.funnel.dropped_no_open_requisition > 0


def test_candidates_move_only_within_their_role(result: RecruitingResult) -> None:
    moves = result.moves
    assert len(moves) > 0
    role = _role_of_requisition(result)
    assert (
        role[moves["from_requisition_id"]].to_numpy() == role[moves["to_requisition_id"]].to_numpy()
    ).all()
    posting = result.requisitions.set_index("requisition_id")["usajobs_control_number"]
    across = (
        posting[moves["from_requisition_id"]].to_numpy()
        != posting[moves["to_requisition_id"]].to_numpy()
    )
    assert moves.loc[across, "is_evergreen_role"].all()
    assert across.any()  # the fixture's evergreen role passes candidates to its next posting
    # Same application, two postings: only for evergreen roles.
    applications = result.funnel.applications
    ends_elsewhere = (
        applications["usajobs_control_number"].to_numpy()
        != posting[applications["requisition_id"]].to_numpy()
    )
    assert applications.loc[ends_elsewhere, "evergreen_role_id"].notna().all()


def test_move_history_is_continuous(result: RecruitingResult) -> None:
    moves = result.moves.merge(
        result.funnel.applications[
            ["application_id", "requisition_id", "application_date", "outcome_date"]
        ],
        on="application_id",
    ).sort_values(["application_id", "move_date"])
    assert (moves["move_date"] > moves["application_date"]).all()
    decided = moves["outcome_date"].notna()
    assert (moves.loc[decided, "move_date"] <= moves.loc[decided, "outcome_date"]).all()
    chained = moves.groupby("application_id")
    # Each move starts where the previous one ended, and the last ends on the current requisition.
    previous_to = chained["to_requisition_id"].shift()
    has_previous = previous_to.notna()
    assert (moves.loc[has_previous, "from_requisition_id"] == previous_to[has_previous]).all()
    last = chained.tail(1)
    assert (last["to_requisition_id"] == last["requisition_id"]).all()


def test_pe7_track_early_slack_in_the_middle_and_reject_slowly(config: GeneratorConfig) -> None:
    postings = _prepared(config, requisition_row(1), requisition_row(2))
    count = 40_000
    posting_of = np.repeat(np.array([0, 1], dtype=np.int64), count)
    days = _draw_stage_days(
        np.random.default_rng(9),
        posting_of,
        np.zeros(2 * count, dtype=bool),
        np.zeros(len(postings), dtype=bool),
        np.array([True, False, False, False]),
        postings,
        config,
    )
    effects = config.planted_effects
    multipliers = effects.pe7_stage_multipliers

    def ratio(later: str, earlier: str) -> float:
        span = days[later] - days[earlier]
        return float(span[:count].mean() / span[count:].mean())

    assert ratio("screen", "applied") == pytest.approx(
        multipliers["application_to_recruiter_screen"], rel=0.05
    )
    assert ratio("review", "screen") == pytest.approx(
        multipliers["recruiter_screen_to_hiring_manager_review"], rel=0.05
    )
    assert ratio("interview", "review") == pytest.approx(1.0, abs=0.05)  # the hiring manager's
    assert ratio("interviews_done", "interview") == pytest.approx(
        multipliers["interview_scheduling"], rel=0.05
    )
    assert ratio("offer", "interviews_done") == pytest.approx(
        multipliers["interviews_to_offer"], rel=0.05
    )
    # A rejection takes rejection_multiplier x the normal time of the step it ends.
    rejected_at_screen = days["rejected_at_recruiter_screen"] - days["screen"]
    normal = days["review"] - days["screen"]
    assert rejected_at_screen[:count].mean() / normal[count:].mean() == pytest.approx(
        effects.pe7_rejection_multiplier, rel=0.05
    )
    assert (days["rejected_at_recruiter_screen"][count:] == days["review"][count:]).all()


def test_candidates_apply_only_while_an_approved_requisition_is_open(
    result: RecruitingResult,
) -> None:
    requisitions = result.requisitions.assign(role=_role_of_requisition(result).to_numpy())
    hiring = requisitions.groupby("role")["fill_type"].transform(lambda t: t.eq("external").any())
    candidates = requisitions[~hiring | requisitions["fill_type"].eq("external")]
    applications = result.funnel.applications
    applications = applications.assign(
        role=applications["evergreen_role_id"].fillna(
            applications["usajobs_control_number"].astype(str)
        )
    )
    pairs = applications.merge(candidates[["role", "approved_date", "filled_date"]], on="role")
    open_then = (pairs["approved_date"] <= pairs["application_date"]) & (
        pairs["filled_date"].isna() | (pairs["filled_date"] > pairs["application_date"])
    )
    assert open_then.groupby(pairs["application_id"]).any().all()
    assert set(pairs["application_id"]) == set(applications["application_id"])
    # Every application's first requisition was already approved when they applied.
    # Moves are listed in order along each application's chain (same-day moves tie on date).
    first = result.moves.drop_duplicates("application_id").set_index("application_id")[
        "from_requisition_id"
    ]
    attached = applications.set_index("application_id")
    start = (
        pd.Series(attached.index, index=attached.index)
        .map(first.to_dict())
        .fillna(attached["requisition_id"])
    )
    approved = requisitions.set_index("requisition_id")["approved_date"]
    assert (approved[start].to_numpy() <= attached["application_date"].to_numpy()).all()


def test_candidates_wait_on_hold_until_the_next_requisition_is_approved(
    result: RecruitingResult,
) -> None:
    moves = result.moves
    approved = result.requisitions.set_index("requisition_id")["approved_date"]
    # Nobody moves onto a requisition before it is approved.
    assert (moves["move_date"].to_numpy() >= approved[moves["to_requisition_id"]].to_numpy()).all()
    filled = result.funnel.requisition_fills.set_index("requisition_id")["filled_date"]
    moves = moves.assign(from_filled=moves["from_requisition_id"].map(filled))
    assert (moves["move_date"] >= moves["from_filled"]).all()
    held = moves[moves["move_date"] > moves["from_filled"]]
    assert len(held) > 0  # the fixture's evergreen role fills before its next approval
    # On hold the stage clock is paused: no stage or outcome falls inside the hold.
    stages = held.merge(result.funnel.applications, on="application_id")
    for column in (
        "recruiter_screen_date",
        "hiring_manager_review_date",
        "interview_date",
        "offer_date",
        "outcome_date",
    ):
        inside = (stages[column] > stages["from_filled"]) & (stages[column] < stages["move_date"])
        assert not inside.any(), column
