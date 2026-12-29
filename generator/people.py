"""Synthetic people: IDs, names, emails and demographics.

Names come from Faker's U.S. name lists (weighted by frequency). First names
follow the recorded gender, except for a small configured share drawn from the
other list (people whose name doesn't match the gender they identify as);
"Not disclosed" draws from both lists. Names are never tied to ethnicity. Email domains use the reserved ``.example`` top-level
domain (RFC 2606), which no real organization can own.

Demographics follow BLS Current Population Survey 2025 shares for the
occupation group mapped to each job function, converted to EEO-1-style
categories: Hispanic or Latino first, then the remaining share split by the
CPS race shares (White, Black, Asian, and the remainder as "Two or more races
or other"), with "Declined to state" taken from every category.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np
import numpy.typing as npt
import pandas as pd
from faker.providers.person.en_US import Provider as UsPersonProvider

from generator.config import Company, Demographics, OccupationGroup

WORK_EMAIL_DOMAIN = "company.example"
PERSONAL_EMAIL_DOMAINS: tuple[str, ...] = ("mail.example", "inbox.example", "post.example")

GENDER_FEMALE = "Female"
GENDER_MALE = "Male"
GENDER_NOT_DISCLOSED = "Not disclosed"
GENDERS: tuple[str, ...] = (GENDER_FEMALE, GENDER_MALE, GENDER_NOT_DISCLOSED)

ETHNICITY_HISPANIC = "Hispanic or Latino"
ETHNICITY_WHITE = "White"
ETHNICITY_BLACK = "Black or African American"
ETHNICITY_ASIAN = "Asian"
ETHNICITY_OTHER = "Two or more races or other"
ETHNICITY_DECLINED = "Declined to state"
ETHNICITIES: tuple[str, ...] = (
    ETHNICITY_HISPANIC,
    ETHNICITY_WHITE,
    ETHNICITY_BLACK,
    ETHNICITY_ASIAN,
    ETHNICITY_OTHER,
    ETHNICITY_DECLINED,
)

StringArray = npt.NDArray[np.str_]


# --- IDs ----------------------------------------------------------------------


def worker_id(sequence_number: int) -> str:
    """HRIS worker key, e.g. W004817. Stable for a person across rehires."""
    return f"W{sequence_number:06d}"


def candidate_id(sequence_number: int) -> str:
    """ATS candidate profile key, e.g. C0012345."""
    return f"C{sequence_number:07d}"


@dataclass
class IdSequence:
    """Hands out consecutive IDs in blocks; never reuses a number."""

    prefix: str
    width: int
    next_number: int = 1

    def take(self, count: int) -> list[str]:
        start = self.next_number
        self.next_number += count
        return [f"{self.prefix}{number:0{self.width}d}" for number in range(start, start + count)]


def worker_ids() -> IdSequence:
    return IdSequence(prefix="W", width=6)


def candidate_ids() -> IdSequence:
    return IdSequence(prefix="C", width=7)


# --- names and emails -----------------------------------------------------------


@dataclass(frozen=True)
class NamePool:
    names: tuple[str, ...]
    probabilities: npt.NDArray[np.float64]

    def draw(self, rng: np.random.Generator, count: int) -> StringArray:
        indexes = rng.choice(len(self.names), size=count, p=self.probabilities)
        return np.asarray(self.names, dtype=np.str_)[indexes]


def _pool(weights: Mapping[str, float]) -> NamePool:
    names = tuple(weights)
    values = np.array([weights[name] for name in names], dtype=np.float64)
    return NamePool(names=names, probabilities=values / values.sum())


@cache
def female_first_name_pool() -> NamePool:
    return _pool({name: float(weight) for name, weight in UsPersonProvider.first_names_female.items()})


@cache
def male_first_name_pool() -> NamePool:
    return _pool({name: float(weight) for name, weight in UsPersonProvider.first_names_male.items()})


@cache
def first_name_pool() -> NamePool:
    """Female and male lists combined, for people who don't disclose gender."""
    combined: dict[str, float] = {}
    for source in (UsPersonProvider.first_names_female, UsPersonProvider.first_names_male):
        for name, weight in source.items():
            combined[name] = combined.get(name, 0.0) + float(weight)
    return _pool(combined)


@cache
def last_name_pool() -> NamePool:
    return _pool({name: float(weight) for name, weight in UsPersonProvider.last_names.items()})


def draw_names(
    rng: np.random.Generator, genders: pd.Series, name_from_other_gender_list: float
) -> pd.DataFrame:
    """First and last names for each person (same index as ``genders``)."""
    gender_values = genders.to_numpy(dtype=np.str_)
    switched = rng.random(len(gender_values)) < name_from_other_gender_list
    list_gender = gender_values.astype(object)  # a fixed-width copy would cut "Female" to "Fema"
    list_gender[switched & (gender_values == GENDER_FEMALE)] = GENDER_MALE
    list_gender[switched & (gender_values == GENDER_MALE)] = GENDER_FEMALE

    first_names = np.empty(len(gender_values), dtype=object)
    pools = {
        GENDER_FEMALE: female_first_name_pool(),
        GENDER_MALE: male_first_name_pool(),
        GENDER_NOT_DISCLOSED: first_name_pool(),
    }
    unknown = sorted(set(list_gender) - set(pools))
    if unknown:
        raise ValueError(f"unknown genders {unknown}")
    for gender, pool in pools.items():
        selected = np.flatnonzero(list_gender == gender)
        first_names[selected] = pool.draw(rng, len(selected))
    return pd.DataFrame(
        {
            "first_name": first_names.astype(str),
            "last_name": last_name_pool().draw(rng, len(gender_values)),
        },
        index=genders.index,
    )


def _email_local_part(first_name: str, last_name: str) -> str:
    def clean(text: str) -> str:
        return "".join(character for character in text.lower() if character.isalnum())

    return f"{clean(first_name)}.{clean(last_name)}"


def work_emails(first_names: Sequence[str], last_names: Sequence[str]) -> list[str]:
    """first.last@company.example, with 2, 3, ... appended when the address is taken."""
    taken: dict[str, int] = {}
    emails: list[str] = []
    for first_name, last_name in zip(first_names, last_names, strict=True):
        local_part = _email_local_part(first_name, last_name)
        count = taken.get(local_part, 0) + 1
        taken[local_part] = count
        suffix = "" if count == 1 else str(count)
        emails.append(f"{local_part}{suffix}@{WORK_EMAIL_DOMAIN}")
    return emails


def personal_emails(
    rng: np.random.Generator, first_names: Sequence[str], last_names: Sequence[str]
) -> list[str]:
    """Candidate emails: first.last plus a two-digit number at a reserved domain."""
    numbers = rng.integers(10, 100, size=len(first_names))
    domains = rng.choice(len(PERSONAL_EMAIL_DOMAINS), size=len(first_names))
    return [
        f"{_email_local_part(first, last)}{number}@{PERSONAL_EMAIL_DOMAINS[domain]}"
        for first, last, number, domain in zip(first_names, last_names, numbers, domains, strict=True)
    ]


# --- demographics -----------------------------------------------------------------


def gender_shares(group: OccupationGroup, not_disclosed: float) -> dict[str, float]:
    women = group.women / 100.0
    return {
        GENDER_FEMALE: women * (1.0 - not_disclosed),
        GENDER_MALE: (1.0 - women) * (1.0 - not_disclosed),
        GENDER_NOT_DISCLOSED: not_disclosed,
    }


def ethnicity_shares(group: OccupationGroup, declined_to_state: float) -> dict[str, float]:
    """EEO-1-style shares from CPS percentages (see the module docstring)."""
    hispanic = group.hispanic / 100.0
    race_total = group.white + group.black + group.asian
    other_races = max(0.0, 100.0 - race_total)
    race_scale = (1.0 - hispanic) / (race_total + other_races)
    stated = {
        ETHNICITY_HISPANIC: hispanic,
        ETHNICITY_WHITE: group.white * race_scale,
        ETHNICITY_BLACK: group.black * race_scale,
        ETHNICITY_ASIAN: group.asian * race_scale,
        ETHNICITY_OTHER: other_races * race_scale,
    }
    shares = {category: share * (1.0 - declined_to_state) for category, share in stated.items()}
    shares[ETHNICITY_DECLINED] = declined_to_state
    return shares


def _draw_categories(
    rng: np.random.Generator, shares: Mapping[str, float], count: int
) -> StringArray:
    categories = list(shares)
    probabilities = np.array([shares[category] for category in categories], dtype=np.float64)
    indexes = rng.choice(len(categories), size=count, p=probabilities / probabilities.sum())
    return np.asarray(categories, dtype=np.str_)[indexes]


def draw_gender_and_ethnicity(
    rng: np.random.Generator, job_functions: pd.Series, demographics: Demographics
) -> pd.DataFrame:
    """Gender and ethnicity for each person, by their job function's CPS occupation group."""
    result = pd.DataFrame(
        {"gender": pd.Series(dtype="str"), "ethnicity": pd.Series(dtype="str")},
        index=job_functions.index,
    )
    for job_function, positions in job_functions.groupby(job_functions).groups.items():
        group_name = demographics.occupation_group_by_job_function[str(job_function)]
        group = demographics.occupation_groups[group_name]
        count = len(positions)
        result.loc[positions, "gender"] = _draw_categories(
            rng, gender_shares(group, demographics.gender_non_disclosed), count
        )
        result.loc[positions, "ethnicity"] = _draw_categories(
            rng, ethnicity_shares(group, demographics.declined_to_state), count
        )
    return result


def draw_ages(
    rng: np.random.Generator,
    job_functions: pd.Series,
    demographics: Demographics,
    minimum_ages: pd.Series | None = None,
) -> pd.Series:
    """Whole-year ages from the CPS age bands of each job function's occupation group.

    ``minimum_ages`` (same index) drops the bands that end below each person's
    minimum and keeps ages at or above it; it is the hook for level-based limits.
    """
    ages = pd.Series(np.zeros(len(job_functions), dtype=np.int64), index=job_functions.index)
    lows = np.array([band[0] for band in demographics.age_bands], dtype=np.int64)
    highs = np.array([band[1] for band in demographics.age_bands], dtype=np.int64)
    for job_function, positions in job_functions.groupby(job_functions).groups.items():
        group_name = demographics.occupation_group_by_job_function[str(job_function)]
        counts = np.array(demographics.occupation_groups[group_name].age_counts, dtype=np.float64)
        floors = (
            np.full(len(positions), lows[0], dtype=np.int64)
            if minimum_ages is None
            else minimum_ages.loc[positions].to_numpy(dtype=np.int64)
        )
        drawn = np.empty(len(positions), dtype=np.int64)
        for floor in np.unique(floors):
            selected = np.flatnonzero(floors == floor)
            eligible = counts * (highs >= floor)
            if eligible.sum() == 0:
                raise ValueError(f"no CPS age band reaches minimum age {floor}")
            bands = rng.choice(len(counts), size=len(selected), p=eligible / eligible.sum())
            band_lows = np.maximum(lows[bands], floor)
            drawn[selected] = rng.integers(band_lows, highs[bands] + 1)
        ages.loc[positions] = drawn
    return ages


def minimum_ages_for_levels(level_codes: pd.Series, demographics: Demographics) -> pd.Series:
    """Each person's minimum age from their level (for ``draw_ages``)."""
    return level_codes.map(demographics.minimum_age_by_level).astype("int64")


def draw_starting_tenure_years(
    rng: np.random.Generator, ages: pd.Series, company: Company, demographics: Demographics
) -> pd.Series:
    """Years with the company on the start date for the starting workforce.

    ``ages`` are exact (fractional) ages on the start date. Exponential draws
    around the BLS median tenure for each person's age band, capped so nobody
    started before ``earliest_start_age``.
    """
    medians = np.array(company.starting_tenure.median_years_by_age_band, dtype=np.float64)
    band_highs = np.array([band[1] for band in demographics.age_bands], dtype=np.int64)
    age_values = ages.to_numpy(dtype=np.float64)
    whole_years = np.floor(age_values).astype(np.int64)
    band_indexes = np.minimum(np.searchsorted(band_highs, whole_years), len(band_highs) - 1)
    scales = medians[band_indexes] / np.log(2.0)
    tenure = rng.exponential(scales)
    longest_possible = np.maximum(age_values - company.starting_tenure.earliest_start_age, 0.0)
    return pd.Series(np.minimum(tenure, longest_possible), index=ages.index)
