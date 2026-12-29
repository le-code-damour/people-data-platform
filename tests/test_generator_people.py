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
    GENDER_MALE,
    GENDER_NOT_DISCLOSED,
    candidate_id,
    candidate_ids,
    draw_ages,
    draw_gender_and_ethnicity,
    draw_names,
    draw_starting_tenure_years,
    ethnicity_shares,
    female_first_name_pool,
    gender_shares,
    male_first_name_pool,
    minimum_ages_for_levels,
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
    names = draw_names(rng, pd.Series([GENDER_FEMALE] * 1_000), 0.01)
    assert names.notna().all().all()
    emails = work_emails(["Ann", "Ann", "Mary-Jo"], ["Lee", "Lee", "O'Neil"])
    assert emails == [
        "ann.lee@company.example",
        "ann.lee2@company.example",
        "maryjo.oneil@company.example",
    ]
    personal = personal_emails(rng, ["Ann"], ["Lee"])
    assert personal[0].startswith("ann.lee") and personal[0].endswith(".example")


def test_first_names_follow_gender_with_a_small_switched_share() -> None:
    rng = np.random.default_rng(5)
    genders = pd.Series([GENDER_FEMALE] * 50_000 + [GENDER_MALE] * 50_000)
    names = draw_names(rng, genders, name_from_other_gender_list=0.01)
    female_only = set(female_first_name_pool().names) - set(male_first_name_pool().names)
    male_only = set(male_first_name_pool().names) - set(female_first_name_pool().names)
    women = names["first_name"][genders == GENDER_FEMALE]
    men = names["first_name"][genders == GENDER_MALE]
    assert women.isin(male_only).mean() == pytest.approx(0.01, abs=0.004)
    assert men.isin(female_only).mean() == pytest.approx(0.01, abs=0.004)
    undisclosed = draw_names(rng, pd.Series([GENDER_NOT_DISCLOSED] * 5_000), 0.0)
    assert undisclosed["first_name"].isin(female_only).any()
    assert undisclosed["first_name"].isin(male_only).any()


def test_switched_names_work_when_everyone_in_the_batch_is_male() -> None:
    # A batch of only men stores "Male" in 4-character strings; switching must not cut "Female".
    names = draw_names(np.random.default_rng(1), pd.Series([GENDER_MALE] * 3), 1.0)
    female_only = set(female_first_name_pool().names) - set(male_first_name_pool().names)
    assert names["first_name"].isin(female_only).any()


def test_senior_levels_are_never_young(config: GeneratorConfig) -> None:
    rng = np.random.default_rng(13)
    levels = pd.Series(["L1"] * 3_000 + ["L10"] * 3_000)
    functions = pd.Series(["Engineering"] * 6_000)
    minimums = minimum_ages_for_levels(levels, config.demographics)
    ages = draw_ages(rng, functions, config.demographics, minimum_ages=minimums)
    assert ages[levels == "L10"].min() >= 38
    assert ages[levels == "L1"].min() >= 20


def test_starting_tenure_follows_bls_medians_and_start_age(config: GeneratorConfig) -> None:
    rng = np.random.default_rng(17)
    ages = pd.Series([30] * 20_000 + [50] * 20_000 + [22] * 20_000)
    tenure = draw_starting_tenure_years(rng, ages, config.company, config.demographics)
    # BLS January 2016 medians: 25-34 = 2.8 years, 45-54 = 7.9 years.
    assert tenure[ages == 30].median() == pytest.approx(2.8, rel=0.06)
    assert tenure[ages == 50].median() == pytest.approx(7.9, rel=0.06)
    assert (tenure[ages == 22] <= 2).all()
    assert (tenure >= 0).all()
