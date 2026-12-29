"""Pay bands by year, level and job function, derived from posted salary ranges.

The band structure moves with the real postings (the yearly "structure
adjustment" comes from the data). A log-linear model fits each single-level
posting's range midpoint as level + job function + year effects, so sparse
cells borrow strength from the rest of the data. Band width (max / min) is the
median posted width for each level.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from generator.config import JOB_FUNCTIONS

FloatArray = npt.NDArray[np.float64]
MIN_POSTINGS_PER_LEVEL = 5
# Postings whose midpoint is more than ~40% off the fitted band are left out of the fit.
OUTLIER_LOG_DISTANCE = 0.35


@dataclass(frozen=True)
class PayBands:
    level_effects: dict[int, float]
    function_effects: dict[str, float]
    year_effects: dict[int, float]
    width_by_level: dict[int, float]
    """Band maximum / band minimum for each level."""

    def midpoints(self, years: pd.Series, levels: pd.Series, job_functions: pd.Series) -> pd.Series:
        log_midpoint = (
            levels.map(self.level_effects).to_numpy(dtype=np.float64)
            + job_functions.map(self.function_effects).to_numpy(dtype=np.float64)
            + years.map(self._year_effect).to_numpy(dtype=np.float64)
        )
        if np.isnan(log_midpoint).any():
            raise ValueError("pay band lookup: unknown level or job function")
        return pd.Series(np.exp(log_midpoint), index=levels.index)

    def ranges(self, years: pd.Series, levels: pd.Series, job_functions: pd.Series) -> pd.DataFrame:
        """Band minimum, midpoint and maximum for each row."""
        midpoint = self.midpoints(years, levels, job_functions)
        width = levels.map(self.width_by_level).to_numpy(dtype=np.float64)
        band_minimum = midpoint * 2.0 / (1.0 + width)
        return pd.DataFrame(
            {
                "band_minimum": band_minimum,
                "band_midpoint": midpoint,
                "band_maximum": band_minimum * width,
            },
            index=levels.index,
        )

    def _year_effect(self, year: int) -> float:
        """Years outside the data reuse the nearest year with postings."""
        known_years = sorted(self.year_effects)
        nearest = min(known_years, key=lambda known: abs(known - year))
        return self.year_effects[nearest]


def build_pay_bands(requisitions: pd.DataFrame) -> PayBands:
    """Fit pay bands from single-level postings with an annual salary range."""
    usable = requisitions[
        requisitions["has_salary_range"]
        & requisitions["level_span"].eq(0)
        & requisitions["annual_minimum_salary"].gt(0)
    ]
    levels = usable["level_number"].astype("int64")
    level_counts = levels.value_counts()
    sparse_levels = sorted(
        set(range(1, 11)) - set(level_counts[level_counts >= MIN_POSTINGS_PER_LEVEL].index)
    )
    if sparse_levels:
        raise ValueError(f"pay bands: too few single-level postings for levels {sparse_levels}")

    years = usable["position_open_date"].dt.year.astype("int64")
    midpoint = (usable["annual_minimum_salary"] + usable["annual_maximum_salary"]) / 2.0

    level_values = sorted(levels.unique())
    function_values = [
        function for function in JOB_FUNCTIONS if function in set(usable["job_function"])
    ]
    year_values = sorted(years.unique())
    # Reference categories: the first level, function and year carry no dummy column.
    design_columns: list[FloatArray] = [np.ones(len(usable))]
    design_columns += [
        (levels.to_numpy() == level).astype(np.float64) for level in level_values[1:]
    ]
    design_columns += [
        (usable["job_function"].to_numpy() == function).astype(np.float64)
        for function in function_values[1:]
    ]
    design_columns += [(years.to_numpy() == year).astype(np.float64) for year in year_values[1:]]
    design = np.column_stack(design_columns)
    log_midpoint = np.log(midpoint.to_numpy(dtype=np.float64))
    # Robust fit: some postings carry a grade that doesn't match their pay (e.g., "GS-4"
    # with a GS-14 salary). Refit without postings far from the first fit.
    coefficients, *_ = np.linalg.lstsq(design, log_midpoint, rcond=None)
    for _ in range(3):
        keep = np.abs(log_midpoint - design @ coefficients) <= OUTLIER_LOG_DISTANCE
        coefficients, *_ = np.linalg.lstsq(design[keep], log_midpoint[keep], rcond=None)

    position = 1
    intercept = float(coefficients[0])
    level_effects = {level_values[0]: intercept}
    for level in level_values[1:]:
        level_effects[int(level)] = intercept + float(coefficients[position])
        position += 1
    function_effects = {function_values[0]: 0.0}
    for function in function_values[1:]:
        function_effects[function] = float(coefficients[position])
        position += 1
    missing_functions = set(JOB_FUNCTIONS) - set(function_effects)
    for function in missing_functions:
        function_effects[function] = 0.0
    year_effects = {int(year_values[0]): 0.0}
    for year in year_values[1:]:
        year_effects[int(year)] = float(coefficients[position])
        position += 1

    width = (usable["annual_maximum_salary"] / usable["annual_minimum_salary"])[keep]
    levels = levels[keep]
    median_width = width.groupby(levels).median()
    width_by_level = {
        int(level): float(median_width.loc[level])
        for level in median_width.index.to_numpy(dtype=np.int64)
    }
    return PayBands(
        level_effects={int(level): value for level, value in level_effects.items()},
        function_effects=function_effects,
        year_effects=year_effects,
        width_by_level=width_by_level,
    )


def draw_offer_positions(
    rng: np.random.Generator,
    means: FloatArray,
    standard_deviations: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> FloatArray:
    """Truncated normal draws on [lower, upper] whose expected value is ``means``.

    ``means`` are the positions the offers should average after truncation (Chris,
    Dec 29: the configured compa ratios are the realized ones), so each draw's normal
    location is solved for its bounds. A target too close to a bound for its range is
    moved inside by ``TARGET_MARGIN`` of the range's width. Draws use the exact inverse
    of the truncated distribution, so narrow ranges don't pile up at a bound.
    """
    width = upper - lower
    targets = np.clip(means, lower + TARGET_MARGIN * width, upper - TARGET_MARGIN * width)
    location = _location_for_mean(targets, standard_deviations, lower, upper)
    a = (lower - location) / standard_deviations
    b = (upper - location) / standard_deviations
    share = rng.random(len(means)) * _probability_between(a, b)
    # Bisection on z in [a, b] for P(a < Z < z) = share.
    low, high = a.copy(), b.copy()
    for _ in range(BISECTION_ROUNDS):
        middle = (low + high) / 2.0
        below = _probability_between(a, middle) < share
        low = np.where(below, middle, low)
        high = np.where(below, high, middle)
    values: FloatArray = location + standard_deviations * (low + high) / 2.0
    return np.clip(values, lower, upper)


TARGET_MARGIN = 0.1
BISECTION_ROUNDS = 60
_erfc = np.vectorize(math.erfc, otypes=[np.float64])


def _probability_between(a: FloatArray, b: FloatArray) -> FloatArray:
    """P(a < Z < b) for a standard normal Z, accurate in both tails."""
    upper_tail = 0.5 * (_erfc(a / math.sqrt(2.0)) - _erfc(b / math.sqrt(2.0)))
    lower_tail = 0.5 * (_erfc(-b / math.sqrt(2.0)) - _erfc(-a / math.sqrt(2.0)))
    probability: FloatArray = np.where(a > 0, upper_tail, lower_tail)
    return probability


def _normal_pdf(x: FloatArray) -> FloatArray:
    pdf: FloatArray = np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    return pdf


def truncated_normal_mean(
    location: FloatArray, sd: FloatArray, lower: FloatArray, upper: FloatArray
) -> FloatArray:
    """Mean of a normal(location, sd) truncated to [lower, upper]."""
    a, b = (lower - location) / sd, (upper - location) / sd
    mass = _probability_between(a, b)
    mean = location + sd * (_normal_pdf(a) - _normal_pdf(b)) / np.maximum(mass, 1e-300)
    # Far in a tail the formula loses precision: the mass sits at the near bound.
    fallback = np.where(location > upper, upper, np.where(location < lower, lower, location))
    result: FloatArray = np.clip(np.where(mass > 1e-12, mean, fallback), lower, upper)
    return result


def _location_for_mean(
    targets: FloatArray, sd: FloatArray, lower: FloatArray, upper: FloatArray
) -> FloatArray:
    """The normal location whose truncation to [lower, upper] has mean ``targets`` (bisection)."""
    low = lower - 6.0 * sd
    high = upper + 6.0 * sd
    for _ in range(BISECTION_ROUNDS):
        middle = (low + high) / 2.0
        too_low = truncated_normal_mean(middle, sd, lower, upper) < targets
        low = np.where(too_low, middle, low)
        high = np.where(too_low, high, middle)
    location: FloatArray = (low + high) / 2.0
    return location


def flag_pay_level_mismatches(requisitions: pd.DataFrame, bands: PayBands) -> pd.Series:
    """True where a posting's range midpoint is far from the band for its entry level.

    Uses the band midpoint across the posting's level span, so broadband postings
    are compared with the middle of the levels they cover.
    """
    priced = requisitions["has_salary_range"]
    years = requisitions["position_open_date"].dt.year.astype("int64")
    functions = requisitions["job_function"]
    low = bands.midpoints(years, requisitions["level_number"].astype("int64"), functions)
    high = bands.midpoints(years, requisitions["level_max_number"].astype("int64"), functions)
    expected = np.sqrt(low * high)
    posted = (requisitions["annual_minimum_salary"] + requisitions["annual_maximum_salary"]) / 2.0
    distance = np.abs(np.log((posted / expected).to_numpy(dtype=np.float64)))
    mismatched = priced.to_numpy(dtype=bool) & (distance > OUTLIER_LOG_DISTANCE * 2)
    return pd.Series(mismatched, index=requisitions.index)
