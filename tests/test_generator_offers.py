"""Tests for offers (level, pay, response) and hires' clearance waits and start dates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from generator.config import GeneratorConfig, load_config
from generator.funnel import OUTCOME_DECLINED, OUTCOME_HIRED
from generator.inputs import prepare_requisitions
from generator.offers import (
    PATH_ALREADY_CLEARED,
    PATH_FULL,
    PATH_INTERIM,
    PATH_NONE,
    STATUS_PENDING,
    STATUS_STARTED,
    STATUS_WITHDREW,
    _offer_pay,
    _start_hires,
)
from generator.pay import PayBands, build_pay_bands
from generator.simulate_recruiting import RecruitingResult, simulate_recruiting
from tests.generator_fixtures import company_requisitions, recruiting_postings, requisition_row


@pytest.fixture(scope="module")
def config() -> GeneratorConfig:
    return load_config()


@pytest.fixture(scope="module")
def postings(config: GeneratorConfig) -> pd.DataFrame:
    return prepare_requisitions(recruiting_postings(), config)


@pytest.fixture(scope="module")
def bands(config: GeneratorConfig) -> PayBands:
    return build_pay_bands(prepare_requisitions(company_requisitions(), config))


@pytest.fixture(scope="module")
def result(postings: pd.DataFrame, config: GeneratorConfig, bands: PayBands) -> RecruitingResult:
    return simulate_recruiting(np.random.default_rng(5), postings, config, bands=bands)


def test_one_offer_per_offered_application_with_its_response(result: RecruitingResult) -> None:
    applications = result.funnel.applications
    offers = result.offers.offers
    offered = applications[applications["offer_date"].notna()].set_index("application_id")
    assert offers["application_id"].is_unique and offers["offer_id"].is_unique
    assert set(offers["application_id"]) == set(offered.index)
    joined = offers.join(
        offered[["outcome", "outcome_date", "offer_requisition_id"]], on="application_id"
    )
    assert (joined["requisition_id"] == joined["offer_requisition_id"]).all()
    assert (joined["response"].eq("Accepted") == joined["outcome"].eq(OUTCOME_HIRED)).all()
    assert (joined["response"].eq("Declined") == joined["outcome"].eq(OUTCOME_DECLINED)).all()
    responded = joined["response"].notna()
    assert (joined.loc[responded, "response_date"] == joined.loc[responded, "outcome_date"]).all()
    assert joined.loc[~responded, "response_date"].isna().all()
    assert (joined.loc[responded, "response_date"] > joined.loc[responded, "offer_date"]).all()


def test_offer_level_and_pay_stay_within_the_posting(
    result: RecruitingResult, postings: pd.DataFrame
) -> None:
    offers = result.offers.offers.join(
        postings.set_index("usajobs_control_number"), on="usajobs_control_number"
    )
    level = offers["offered_level_code"].str[1:].astype(int)
    assert level.between(offers["level_number"], offers["level_max_number"]).all()
    posted = offers["has_salary_range"]
    salary = offers["offered_annual_salary"]
    assert (
        salary[posted]
        .between(
            offers.loc[posted, "annual_minimum_salary"], offers.loc[posted, "annual_maximum_salary"]
        )
        .all()
    )
    assert (salary % 100 == 0).all()
    hourly = offers["pay_basis"].eq("Per Hour")
    assert hourly.eq(offers["salary_type"].eq("Per Hour")).all()
    assert offers.loc[~hourly, "offered_hourly_rate"].isna().all()


def _one_posting(config: GeneratorConfig, **overrides: object) -> pd.DataFrame:
    """One prepared posting (with rows in PE4's and PE5's units for validation, then dropped)."""
    effects = config.planted_effects
    rows = [
        requisition_row(1, **overrides),
        requisition_row(8001, business_unit_code=effects.pe4_business_unit),
        requisition_row(8002, business_unit_code=effects.pe5_business_unit),
    ]
    return prepare_requisitions(pd.DataFrame(rows), config).iloc[[0]].reset_index(drop=True)


def _offers_frame(count: int, source: str, job_function: str) -> pd.DataFrame:
    return pd.DataFrame({"source": [source] * count, "job_function": [job_function] * count})


def test_pay_follows_the_offered_levels_band_and_source(
    config: GeneratorConfig, bands: PayBands
) -> None:
    count = 40_000
    # A wide posted range (two levels): each offer sits in its own level's band.
    posting = _one_posting(
        config,
        level_number=5,
        level_code="L5",
        level_max_code="L6",
        annual_minimum_salary=40_000.0,
        annual_maximum_salary=400_000.0,
    )
    posting = posting.loc[posting.index.repeat(count)].reset_index(drop=True)
    level = pd.Series(np.where(np.arange(count) % 2 == 0, 5, 6))
    band = bands.ranges(pd.Series(2022, index=level.index), level, posting["job_function"])

    def draw(source: str) -> np.ndarray:
        offered = _offers_frame(count, source, "Engineering")
        salary, ratio, posting_only = _offer_pay(
            np.random.default_rng(3), offered, posting, level, bands, config
        )
        assert not posting_only.any()
        # Within the level's band (allowing for rounding to $100).
        assert (salary >= band["band_minimum"].to_numpy() - 50).all()
        assert (salary <= band["band_maximum"].to_numpy() + 50).all()
        assert np.allclose(salary / band["band_midpoint"].to_numpy(), ratio)
        return ratio

    job_board, sourced = draw("job_board"), draw("sourced")
    higher_level = band["band_midpoint"].to_numpy()[1] > band["band_midpoint"].to_numpy()[0]
    assert higher_level  # L6's band sits above L5's
    # The configured compa ratios are the realized means after truncation to the band.
    shift = config.offers.source_adjustment["sourced"]
    assert sourced.mean() - job_board.mean() == pytest.approx(shift, abs=0.004)
    assert job_board.mean() == pytest.approx(config.offers.premium.mean, abs=0.003)


def test_a_posted_range_that_misses_the_band_bounds_the_offer(
    config: GeneratorConfig, bands: PayBands
) -> None:
    posting = _one_posting(config, annual_minimum_salary=500_000.0, annual_maximum_salary=520_000.0)
    salary, _, posting_only = _offer_pay(
        np.random.default_rng(1),
        _offers_frame(1, "job_board", "Engineering"),
        posting,
        pd.Series([5]),
        bands,
        config,
    )
    assert posting_only.all()
    assert 500_000 <= salary[0] <= 520_000


def _hires_inputs(
    count: int, clearance: list[str | None], cleared: np.ndarray, accepted: str = "2020-03-02"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    offers = pd.DataFrame(
        {
            "application_id": [f"A{n}" for n in range(count)],
            "offer_id": [f"O{n}" for n in range(count)],
            "requisition_id": [f"R{n}" for n in range(count)],
            "response_date": pd.Timestamp(accepted),
            "offered_level_code": "L5",
            "offered_annual_salary": 90_000.0,
        }
    )
    offered = pd.DataFrame({"is_cleared": cleared})
    posting = pd.DataFrame({"clearance_process": pd.Series(clearance, dtype=object)})
    return offers, offered, posting


def test_clearance_path_follows_the_cleared_flag_and_sets_the_wait(config: GeneratorConfig) -> None:
    count = 60_000
    process: list[str | None] = ["Secret", "Top Secret", None] * (count // 3)
    cleared = (np.arange(count) // 3) % 2 == 0
    hires = _start_hires(np.random.default_rng(4), *_hires_inputs(count, process, cleared), config)
    path = hires["clearance_path"]
    needs = hires["clearance_process"].notna()
    assert path[~needs].eq(PATH_NONE).all()
    assert path[needs & cleared].eq(PATH_ALREADY_CLEARED).all()
    assert path[needs & ~cleared].isin([PATH_INTERIM, PATH_FULL]).all()
    assert (
        hires.loc[path.isin([PATH_NONE, PATH_ALREADY_CLEARED]), "clearance_wait_days"].eq(0).all()
    )
    assert (
        hires.loc[path.isin([PATH_NONE, PATH_ALREADY_CLEARED]), "clearance_granted_date"]
        .isna()
        .all()
    )

    settings = config.clearance
    for name, shares in settings.external_hire_path.items():
        waiting = hires[hires["clearance_process"].eq(name) & ~cleared]
        expected = shares["interim"] / (shares["interim"] + shares["full_investigation"])
        assert waiting["clearance_path"].eq(PATH_INTERIM).mean() == pytest.approx(
            expected, abs=0.02
        )
        full = waiting[waiting["clearance_path"].eq(PATH_FULL)]["clearance_wait_days"]
        assert full.mean() == pytest.approx(settings.full_investigation_mean_days[name], rel=0.04)
    interim = hires.loc[path.eq(PATH_INTERIM), "clearance_wait_days"]
    low, high = settings.interim_wait_days
    assert interim.between(low, high).all()


def test_start_dates_and_status(config: GeneratorConfig) -> None:
    count = 30_000
    cleared = np.arange(count) % 2 == 0
    offers, offered, posting = _hires_inputs(count, ["Top Secret"] * count, cleared, "2026-09-01")
    hires = _start_hires(np.random.default_rng(6), offers, offered, posting, config)
    planned = hires["planned_start_date"]
    assert planned.dt.day_of_week.eq(config.offers.start_weekday).all()
    earliest = hires["accepted_date"] + pd.to_timedelta(
        hires["clearance_wait_days"] + hires["notice_days"], unit="D"
    )
    assert ((planned - earliest).dt.days.between(0, 6)).all()
    low, high = config.stage_days.external_notice_days
    assert hires["notice_days"].between(low, high).all()

    window_end = pd.Timestamp(config.window.end)
    withdrew = hires["status"].eq(STATUS_WITHDREW)
    assert hires.loc[withdrew, "clearance_path"].eq(PATH_FULL).all()
    assert (hires.loc[withdrew, "withdrawal_date"] <= window_end).all()
    full = hires["clearance_path"].eq(PATH_FULL)
    share = hires.loc[full, "withdrawal_date"].notna().mean()
    assert share == pytest.approx(config.clearance.withdraw_during_full_investigation, abs=0.015)
    started = hires["status"].eq(STATUS_STARTED)
    assert (hires.loc[started, "start_date"] == planned[started]).all()
    assert (planned[started] <= window_end).all()
    pending = hires["status"].eq(STATUS_PENDING)
    assert hires.loc[~started, "start_date"].isna().all()
    assert pending.any() and started.any()  # accepted in Sep 2026: some start after the data ends
    assert (
        (planned[pending] > window_end) | (hires.loc[pending, "withdrawal_date"] > window_end)
    ).all()
