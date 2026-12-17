"""Tests for openings and the external applicant funnel."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from generator.config import GeneratorConfig, load_config
from generator.funnel import (
    OUTCOME_HIRED,
    assign_fill_types,
    mean_applicants_per_opening,
    run_external_funnel,
)
from generator.inputs import prepare_requisitions
from generator.recruiting import build_openings
from tests.generator_fixtures import company_requisitions, requisition_row


@pytest.fixture(scope="module")
def config() -> GeneratorConfig:
    return load_config()


def _requisitions(config: GeneratorConfig, *rows: dict[str, object]) -> pd.DataFrame:
    units = [
        requisition_row(9001, business_unit_code="RSCH"),
        requisition_row(9002, business_unit_code="STRAT"),
    ]
    return prepare_requisitions(pd.DataFrame([*rows, *units]), config)


def test_one_row_per_opening_with_stable_ids(config: GeneratorConfig) -> None:
    requisitions = _requisitions(config, requisition_row(1, openings_to_fill=3))
    openings = build_openings(np.random.default_rng(1), requisitions, config)
    first = openings[openings["usajobs_control_number"] == 1]
    assert first["opening_id"].tolist() == ["1-01", "1-02", "1-03"]
    assert len(openings) == 5


def test_fill_decisions_follow_real_status(config: GeneratorConfig) -> None:
    unknown = {"is_outcome_known": False, "is_filled": None}
    requisitions = _requisitions(
        config,
        requisition_row(1, requisition_status="Filled", openings_to_fill=2),
        requisition_row(2, requisition_status="Cancelled", is_filled=False),
        requisition_row(3, requisition_status="Open", is_outcome_known=False, is_filled=None),
        requisition_row(
            4,
            requisition_status="Under review - outcome unknown",
            openings_to_fill=4000,
            **unknown,
        ),
        requisition_row(
            5,
            requisition_status="Closed - outcome unknown",
            position_open_date="2026-10-01",
            position_close_date="2026-10-15",
            **unknown,
        ),
    )
    openings = build_openings(np.random.default_rng(2), requisitions, config).set_index(
        "opening_id"
    )
    by_requisition = openings.groupby("usajobs_control_number")["will_fill"]
    assert by_requisition.all()[1]
    assert not by_requisition.any()[2] and not by_requisition.any()[3]
    assert by_requisition.mean()[4] == pytest.approx(0.5, abs=0.03)
    assert not openings.loc["5-01", "will_fill"]
    assert openings.loc["5-01", "is_in_process_at_end"]


def test_long_open_postings_approve_openings_in_stages(config: GeneratorConfig) -> None:
    requisitions = _requisitions(
        config,
        requisition_row(
            1,
            openings_to_fill=5,
            position_open_date="2020-01-01",
            position_close_date="2020-09-01",
            days_open=244,
        ),
        requisition_row(2, openings_to_fill=2),
    )
    openings = build_openings(np.random.default_rng(3), requisitions, config)
    staged = openings[openings["usajobs_control_number"] == 1].sort_values("opening_sequence")
    assert staged["is_staged_approval"].all()
    assert staged["approved_date"].iloc[0] == pd.Timestamp("2020-01-01")
    assert staged["approved_date"].is_monotonic_increasing
    assert (staged["approved_date"] <= pd.Timestamp("2020-09-01")).all()
    ordinary = openings[openings["usajobs_control_number"] == 2]
    lead = (ordinary["position_open_date"] - ordinary["approved_date"]).dt.days
    assert (~ordinary["is_staged_approval"]).all() and lead.between(0, 14).all()


def test_applicant_means_average_the_company_target(config: GeneratorConfig) -> None:
    requisitions = _requisitions(
        config,
        requisition_row(1, job_function="Engineering", posting_audience="Open", openings_to_fill=2),
        requisition_row(2, job_function="Engineering", posting_audience="Restricted"),
        requisition_row(3, job_function="Business Operations", posting_audience="Restricted"),
    )
    means = mean_applicants_per_opening(requisitions, config)
    openings = requisitions["openings_to_fill"]
    assert (means * openings).sum() / openings.sum() == pytest.approx(70.0)
    by_id = means.set_axis(requisitions["usajobs_control_number"])
    assert by_id[1] / by_id[2] == pytest.approx(3.0)
    # Gem: Engineering 0.2% vs Operations 0.8% Application -> Hire, so 4x the applicants.
    assert by_id[2] / by_id[3] == pytest.approx(4.0)


def test_external_funnel_fills_external_openings(config: GeneratorConfig) -> None:
    rng = np.random.default_rng(5)
    requisitions = prepare_requisitions(company_requisitions(), config)
    openings = build_openings(rng, requisitions, config)
    openings["fill_type"] = assign_fill_types(rng, openings, config)
    result = run_external_funnel(rng, requisitions, openings, config)
    applications = result.applications

    external = int(openings["fill_type"].eq("external").sum())
    hires = int(applications["outcome"].eq(OUTCOME_HIRED).sum())
    assert hires + result.unfilled_external_openings == external
    assert result.unfilled_external_openings <= max(1, external // 50)

    hires_by_requisition = (
        applications[applications["outcome"].eq(OUTCOME_HIRED)]
        .groupby("usajobs_control_number")
        .size()
    )
    needed = openings[openings["fill_type"].eq("external")].groupby("usajobs_control_number").size()
    assert (hires_by_requisition.reindex(needed.index, fill_value=0) <= needed).all()

    offered = applications[applications["offer_date"].notna()]
    assert (offered["offer_date"] > offered["interview_date"]).all()
    assert (offered["interview_date"] > offered["hiring_manager_review_date"]).all()
    assert (applications["outcome_date"] > applications["application_date"]).all()
    closes = applications["usajobs_control_number"].map(
        requisitions.set_index("usajobs_control_number")["position_close_date"]
    )
    assert (applications["application_date"] <= closes).all()
