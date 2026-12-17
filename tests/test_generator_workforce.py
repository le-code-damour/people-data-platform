"""Tests for pay bands, hire levels, the reporting hierarchy and the starting workforce."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from generator.config import GeneratorConfig, load_config
from generator.inputs import prepare_requisitions
from generator.pay import PayBands, build_pay_bands, flag_pay_level_mismatches
from generator.workforce import assign_managers, build_starting_workforce, draw_levels_in_span
from tests.generator_fixtures import company_requisitions, primary_locations, requisition_row


@pytest.fixture(scope="module")
def config() -> GeneratorConfig:
    return load_config()


@pytest.fixture(scope="module")
def requisitions(config: GeneratorConfig) -> pd.DataFrame:
    return prepare_requisitions(company_requisitions(), config)


@pytest.fixture(scope="module")
def bands(requisitions: pd.DataFrame) -> PayBands:
    return build_pay_bands(requisitions)


def test_pay_bands_recover_level_and_year_steps(bands: PayBands) -> None:
    assert math.exp(bands.level_effects[2] - bands.level_effects[1]) == pytest.approx(1.15, rel=0.01)
    assert math.exp(bands.year_effects[2019]) == pytest.approx(1.03**2, rel=0.01)
    ranges = bands.ranges(pd.Series([2018]), pd.Series([5]), pd.Series(["Engineering"]))
    first = ranges.iloc[0]
    assert first["band_minimum"] < first["band_midpoint"] < first["band_maximum"]


def test_pay_bands_ignore_mismatched_grades(config: GeneratorConfig) -> None:
    frame = company_requisitions()
    # A "level 2" posting paid like level 9 (a mis-entered grade).
    frame.loc[len(frame)] = requisition_row(
        9999,
        level_code="L2",
        level_number=2,
        level_max_code="L2",
        annual_minimum_salary=120000.0,
        annual_maximum_salary=170000.0,
        position_open_date="2018-05-01",
        position_close_date="2018-05-20",
    )
    prepared = prepare_requisitions(frame, config)
    bands = build_pay_bands(prepared)
    assert math.exp(bands.level_effects[2] - bands.level_effects[1]) == pytest.approx(1.15, rel=0.02)
    flags = flag_pay_level_mismatches(prepared, bands)
    assert flags.sum() == 1 and bool(flags.iloc[-1])


def test_levels_in_span_follow_the_grade_span_rule(config: GeneratorConfig) -> None:
    rng = np.random.default_rng(1)
    count = 60_000
    entry = pd.Series([4] * count)
    one_step = draw_levels_in_span(rng, entry, pd.Series([1] * count), config.grade_spans)
    assert one_step.eq(4).mean() == pytest.approx(0.70, abs=0.01)
    assert one_step.isin([4, 5]).all()
    wider = draw_levels_in_span(rng, entry, pd.Series([3] * count), config.grade_spans)
    assert wider.eq(4).mean() == pytest.approx(0.50, abs=0.01)
    for level in (5, 6, 7):
        assert wider.eq(level).mean() == pytest.approx(0.50 / 3, abs=0.01)
    single = draw_levels_in_span(rng, entry, pd.Series([0] * count), config.grade_spans)
    assert single.eq(4).all()


def test_managers_form_balanced_trees_per_unit(config: GeneratorConfig) -> None:
    rng = np.random.default_rng(2)
    size = 900
    workers = pd.DataFrame(
        {
            "worker_id": [f"W{number:06d}" for number in range(size)],
            "business_unit_code": ["SHIP"] * 600 + ["RSCH"] * 300,
            "job_function": ["Engineering", "Technology", "Finance"] * 300,
            "level_number": rng.integers(1, 11, size),
            "posted_as_manager": rng.random(size) < 0.1,
        }
    )
    assigned = assign_managers(rng, workers, config.managers)
    combined = workers.join(assigned)
    heads = combined[combined["manager_worker_id"].isna()]
    assert sorted(heads["business_unit_code"]) == ["RSCH", "SHIP"]
    spans = combined["manager_worker_id"].value_counts()
    assert spans.between(config.managers.span_min, config.managers.span_max).all()
    unit_by_worker = combined.set_index("worker_id")["business_unit_code"]
    has_manager = combined["manager_worker_id"].notna()
    same_unit = combined.loc[has_manager, "manager_worker_id"].map(unit_by_worker)
    assert (same_unit == combined.loc[has_manager, "business_unit_code"]).all()
    assert set(spans.index) == set(combined.loc[combined["is_people_manager"], "worker_id"])


def test_starting_workforce(config: GeneratorConfig, requisitions: pd.DataFrame, bands: PayBands) -> None:
    small = replace(config, company=replace(config.company, starting_headcount=600))
    result = build_starting_workforce(
        np.random.default_rng(3), small, requisitions, primary_locations(requisitions), bands
    )
    workers = result.workers
    start = pd.Timestamp(config.window.start)
    assert 521 <= len(workers) <= 681 and result.next_worker_number == len(workers) + 1
    assert workers["worker_id"].is_unique and workers["work_email"].is_unique
    assert (workers["hire_date"] <= start).all()
    age_at_hire = (workers["hire_date"] - workers["birth_date"]).dt.days / 365.25
    assert (age_at_hire >= 19.9).all()
    minimum_age = workers["level_code"].map(config.demographics.minimum_age_by_level)
    age_at_start = (start - workers["birth_date"]).dt.days / 365.25
    assert (age_at_start >= minimum_age).all()
    band = bands.ranges(
        pd.Series(2017, index=workers.index), workers["level_number"], workers["job_function"]
    )
    assert (workers["annual_salary"] >= band["band_minimum"] - 100).all()
    assert (workers["annual_salary"] <= band["band_maximum"] + 100).all()
    ceo = workers[workers["is_company_head"]]
    assert len(ceo) == 1 and ceo["level_code"].iloc[0] == "L10"
    assert workers["manager_worker_id"].isna().sum() == 1
    unit_heads = workers[workers["manager_worker_id"].eq(ceo["worker_id"].iloc[0])]
    assert len(unit_heads) == workers["business_unit_code"].nunique()
