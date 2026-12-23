"""Tests for loading and validating generator/config.yaml."""

from __future__ import annotations

import copy
import math
from datetime import date
from typing import Any

import pytest
import yaml

from generator.config import (
    DEFAULT_CONFIG_PATH,
    JOB_FUNCTIONS,
    ConfigError,
    load_config,
    parse_config,
)


@pytest.fixture
def raw_config() -> dict[str, Any]:
    with DEFAULT_CONFIG_PATH.open(encoding="utf-8") as config_file:
        loaded: dict[str, Any] = yaml.safe_load(config_file)
    return copy.deepcopy(loaded)


def _parse(raw: dict[str, Any]) -> None:
    parse_config(raw, DEFAULT_CONFIG_PATH.parent)


def test_committed_config_loads() -> None:
    config = load_config()
    assert config.company.starting_headcount == 20000
    assert config.window.start == date(2017, 1, 1)
    assert config.planted_effects.pe5_month == date(2023, 6, 1)
    assert config.exits.voluntary_shape_series.is_file()


def test_source_shares_are_renormalized() -> None:
    shares = load_config().applicants.source_shares
    assert math.isclose(sum(shares.values()), 1.0)
    assert shares["job_board"] > shares["company_marketing"] > shares["referral"]


def test_every_job_function_has_volume_and_stage_days() -> None:
    config = load_config()
    assert set(config.applicants.relative_volume_by_job_function()) == set(JOB_FUNCTIONS)
    assert set(config.stage_days.total_by_job_function) == set(JOB_FUNCTIONS)
    assert set(config.demographics.occupation_group_by_job_function) == set(JOB_FUNCTIONS)


def test_lookups_fall_back_to_defaults() -> None:
    config = load_config()
    assert config.funnel_external.offer_accept("Engineering") == 0.76
    assert (
        config.funnel_external.offer_accept("People") == config.funnel_external.offer_accept_default
    )
    assert config.offers.compa_ratio("Engineering").mean == 1.04
    assert config.offers.compa_ratio("Legal").mean == 1.00
    assert config.work_arrangement.shares("Facilities & Trades")["onsite"] == 0.95


def test_ts_sci_follows_top_secret_and_none_needs_no_clearance() -> None:
    process = load_config().clearance.process_by_clearance
    assert process["TS/SCI"] == "Top Secret"
    assert process["None"] is None


def test_shares_that_do_not_sum_to_one_are_rejected(raw_config: dict[str, Any]) -> None:
    raw_config["exits"]["split"]["voluntary"] = 0.8
    with pytest.raises(ConfigError, match=r"exits\.split: shares must add up to 1"):
        _parse(raw_config)


def test_probability_out_of_range_is_rejected(raw_config: dict[str, Any]) -> None:
    raw_config["internal_candidates"]["pass_rates"]["offer_accept"] = 1.2
    with pytest.raises(ConfigError, match="offer_accept: must be between 0 and 1"):
        _parse(raw_config)


def test_missing_job_function_is_rejected(raw_config: dict[str, Any]) -> None:
    del raw_config["stage_days"]["total_by_job_function"]["values"]["Legal"]
    with pytest.raises(ConfigError, match=r"missing \['Legal'\]"):
        _parse(raw_config)


def test_unknown_job_function_is_rejected(raw_config: dict[str, Any]) -> None:
    raw_config["funnel_external"]["offer_accept_by_job_function"]["Marketing"] = 0.88
    with pytest.raises(ConfigError, match=r"unknown keys \['Marketing'\]"):
        _parse(raw_config)


def test_pe4_and_pe5_must_use_different_units(raw_config: dict[str, Any]) -> None:
    raw_config["planted_effects"]["PE5"]["business_unit"] = raw_config["planted_effects"]["PE4"][
        "business_unit"
    ]
    with pytest.raises(ConfigError, match="different business units"):
        _parse(raw_config)


def test_unknown_clearance_process_is_rejected(raw_config: dict[str, Any]) -> None:
    raw_config["clearance"]["process_by_clearance"]["Confidential"] = "Q clearance"
    with pytest.raises(ConfigError, match="process_by_clearance.Confidential"):
        _parse(raw_config)


def test_text_where_number_expected_is_rejected(raw_config: dict[str, Any]) -> None:
    raw_config["transfers"]["annual_rate"] = "five percent"
    with pytest.raises(ConfigError, match="transfers.annual_rate: expected a number"):
        _parse(raw_config)


def test_hiring_manager_review_pass_completes_gems_screen_to_interview() -> None:
    funnel = load_config().funnel_external
    assert funnel.recruiter_screen_pass * funnel.hiring_manager_review_pass == pytest.approx(
        funnel.screen_to_interview
    )


def test_withdrawal_shares_need_every_exit_stage(raw_config: dict[str, Any]) -> None:
    del raw_config["funnel_external"]["withdrawal_share_by_exit_stage"]["interview"]
    with pytest.raises(ConfigError, match="withdrawal_share_by_exit_stage: needs exactly"):
        _parse(raw_config)


def test_bad_move_split_must_add_up(raw_config: dict[str, Any]) -> None:
    raw_config["injected_issues"]["badly_recorded_moves"]["type_split"]["left_behind"] = 0.5
    with pytest.raises(ConfigError, match="type_split: shares must add up to 1"):
        _parse(raw_config)
