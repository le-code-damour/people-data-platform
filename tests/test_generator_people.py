"""Tests for synthetic people: IDs, names, emails and demographics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from generator.config import GeneratorConfig, OccupationGroup, load_config
from generator.people import (
    ETHNICITIES,
    ETHNICITY_DECLINED,
    ETHNICITY_HISPANIC,
    ETHNICITY_OTHER,
    ETHNICITY_WHITE,
    GENDER_FEMALE,
    candidate_id,
    candidate_ids,
    draw_ages,
    draw_gender_and_ethnicity,
    draw_names,
    ethnicity_shares,
    gender_shares,
    personal_emails,
    work_emails,
    worker_id,
    worker_ids,
)


@pytest.fixture(scope="module")
def config() -> GeneratorConfig:
    return load_config()


def test_ids_have_fixed_widths_and_never_repeat() -> None:
    assert worker_id(4817) == "W004817"
    assert candidate_id(12345) == "C0012345"
    sequence = worker_ids()
    first, second = sequence.take(2), sequence.take(1)
    assert first == ["W000001", "W000002"] and second == ["W000003"]
    assert candidate_ids().take(1) == ["C0000001"]


def test_ethnicity_conversion_puts_hispanic_first() -> None:
    group = OccupationGroup(
        women=50.0, white=80.0, black=10.0, asian=7.0, hispanic=20.0, age_counts=(1.0,)
    )
    shares = ethnicity_shares(group, declined_to_state=0.0)
    assert math.isclose(shares[ETHNICITY_HISPANIC], 0.20)
    assert math.isclose(shares[ETHNICITY_WHITE], 0.80 * 0.80)
    assert math.isclose(shares[ETHNICITY_OTHER], 0.80 * 0.03)
    assert math.isclose(sum(shares.values()), 1.0)


def test_declined_to_state_comes_from_every_category() -> None:
    group = OccupationGroup(
        women=50.0, white=80.0, black=10.0, asian=7.0, hispanic=20.0, age_counts=(1.0,)
    )
    shares = ethnicity_shares(group, declined_to_state=0.03)
    assert math.isclose(shares[ETHNICITY_DECLINED], 0.03)
    assert math.isclose(shares[ETHNICITY_HISPANIC], 0.20 * 0.97)
    assert math.isclose(sum(shares.values()), 1.0)
    assert math.isclose(sum(gender_shares(group, 0.02).values()), 1.0)


def test_drawn_demographics_match_cps_shares(config: GeneratorConfig) -> None:
    rng = np.random.default_rng(7)
    functions = pd.Series(["Engineering"] * 40_000 + ["People"] * 40_000)
    drawn = draw_gender_and_ethnicity(rng, functions, config.demographics)
    assert set(drawn["ethnicity"]) <= set(ETHNICITIES)
    women = drawn["gender"].eq(GENDER_FEMALE).groupby(functions).mean()
    # CPS: architecture and engineering 19.3% women, human resources 78.3%; 2% not disclosed.
    assert women["Engineering"] == pytest.approx(0.193 * 0.98, abs=0.01)
    assert women["People"] == pytest.approx(0.783 * 0.98, abs=0.01)


def test_ages_follow_bands_and_respect_minimums(config: GeneratorConfig) -> None:
    rng = np.random.default_rng(11)
    functions = pd.Series(["Technology"] * 5_000)
    ages = draw_ages(rng, functions, config.demographics)
    assert ages.between(20, 70).all()
    minimums = pd.Series([35] * 5_000)
    older = draw_ages(rng, functions, config.demographics, minimum_ages=minimums)
    assert (older >= 35).all()


def test_names_and_emails() -> None:
    rng = np.random.default_rng(3)
    names = draw_names(rng, 1_000)
    assert names.notna().all().all()
    emails = work_emails(["Ann", "Ann", "Mary-Jo"], ["Lee", "Lee", "O'Neil"])
    assert emails == [
        "ann.lee@company.example",
        "ann.lee2@company.example",
        "maryjo.oneil@company.example",
    ]
    personal = personal_emails(rng, ["Ann"], ["Lee"])
    assert personal[0].startswith("ann.lee") and personal[0].endswith(".example")
