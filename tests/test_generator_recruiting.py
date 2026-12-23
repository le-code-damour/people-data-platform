"""Tests for requisitions and evergreen roles."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from generator.config import GeneratorConfig, load_config
from generator.inputs import prepare_requisitions
from generator.recruiting import assign_evergreen_roles, build_requisitions, is_exempt
from tests.generator_fixtures import recruiting_postings, requisition_row


@pytest.fixture(scope="module")
def config() -> GeneratorConfig:
    return load_config()


def _requisitions(config: GeneratorConfig, *rows: dict[str, object]) -> pd.DataFrame:
    units = [
        requisition_row(9001, business_unit_code="RSCH"),
        requisition_row(9002, business_unit_code="STRAT"),
    ]
    return prepare_requisitions(pd.DataFrame([*rows, *units]), config)


def test_one_requisition_per_opening_with_stable_ids(config: GeneratorConfig) -> None:
    requisitions = _requisitions(config, requisition_row(1, openings_to_fill=3))
    built = build_requisitions(np.random.default_rng(1), requisitions, config)
    first = built[built["usajobs_control_number"] == 1]
    assert first["requisition_id"].tolist() == ["1-01", "1-02", "1-03"]
    assert len(built) == 5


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
    built = build_requisitions(np.random.default_rng(2), requisitions, config).set_index(
        "requisition_id"
    )
    by_requisition = built.groupby("usajobs_control_number")["will_fill"]
    assert by_requisition.all()[1]
    assert not by_requisition.any()[2] and not by_requisition.any()[3]
    in_process = built.groupby("usajobs_control_number")["is_in_process_at_end"]
    assert in_process.all()[3] and not in_process.any()[2]
    assert by_requisition.mean()[4] == pytest.approx(0.5, abs=0.03)
    assert not built.loc["5-01", "will_fill"]
    assert built.loc["5-01", "is_in_process_at_end"]


def test_long_open_postings_approve_requisitions_in_stages(config: GeneratorConfig) -> None:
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
    built = build_requisitions(np.random.default_rng(3), requisitions, config)
    staged = built[built["usajobs_control_number"] == 1].sort_values("requisition_sequence")
    assert staged["is_staged_approval"].all()
    assert staged["approved_date"].iloc[0] == pd.Timestamp("2020-01-01")
    assert staged["approved_date"].is_monotonic_increasing
    assert (staged["approved_date"] <= pd.Timestamp("2020-09-01")).all()
    ordinary = built[built["usajobs_control_number"] == 2]
    lead = (ordinary["position_open_date"] - ordinary["approved_date"]).dt.days
    assert (~ordinary["is_staged_approval"]).all() and lead.between(0, 14).all()


def test_evergreen_role_needs_same_title_and_repost_within_window(config: GeneratorConfig) -> None:
    postings = prepare_requisitions(recruiting_postings(), config)
    roles = assign_evergreen_roles(postings, config).set_axis(postings["usajobs_control_number"])
    assert roles[9001] == roles[9002] == roles[9003] == "EG-9001"
    assert roles[9004] == "EG-9004"  # different title: a different role
    assert roles[9005] == "EG-9005"  # reposted more than 6 months later: a new role
    assert roles[[9006, 9007, 9008]].isna().all()  # not long-open
    assert roles[roles.index < 9000].isna().all()


def test_exempt_status_follows_pay_level_and_technician_or_clerical_work(
    config: GeneratorConfig,
) -> None:
    rows = [
        requisition_row(1, job_series_code="0801", level_code="L4", level_number=4),  # exempt
        requisition_row(2, job_series_code="0801", level_code="L2", level_number=2),  # entry
        requisition_row(3, salary_type="Per Hour", job_series_code="3414"),  # hourly trade
        requisition_row(4, job_series_code="0856", level_code="L5", level_number=5),  # technician
        requisition_row(5, job_series_code="0856", level_code="L6", level_number=6),  # senior tech
        requisition_row(6, job_series_code="1599", level_code="L3", level_number=3),  # trainee
        requisition_row(7, job_series_code="0318", level_code="L4", level_number=4),  # secretary
    ]
    exempt = is_exempt(pd.DataFrame(rows), config).to_numpy()
    assert exempt.tolist() == [True, False, False, False, True, False, False]
    units = [
        requisition_row(8001, business_unit_code=config.planted_effects.pe4_business_unit),
        requisition_row(8002, business_unit_code=config.planted_effects.pe5_business_unit),
    ]
    postings = prepare_requisitions(pd.DataFrame([*rows, *units]), config)
    requisitions = build_requisitions(np.random.default_rng(1), postings, config)
    by_posting = requisitions.groupby("usajobs_control_number")["is_exempt"].first()
    assert by_posting.loc[list(range(1, 8))].tolist() == exempt.tolist()
