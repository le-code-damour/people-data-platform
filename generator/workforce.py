"""The starting workforce (on the window's start date) and the reporting hierarchy.

The starting mix of business unit, job series, level, location and clearance
follows the 2017-2019 postings, weighted by openings. Employees get CPS
demographics, ages at or above their level's minimum, and BLS-based tenure,
so hire dates before the window look realistic.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from generator.config import GeneratorConfig, GradeSpans, Managers
from generator.pay import PayBands, draw_offer_positions
from generator.people import (
    draw_ages,
    draw_gender_and_ethnicity,
    draw_names,
    draw_starting_tenure_years,
    minimum_ages_for_levels,
    work_emails,
    worker_id,
    worker_ids,
)

STARTING_MIX_YEARS = (2017, 2019)
DAYS_PER_YEAR = 365.25


# --- levels -------------------------------------------------------------------


def draw_levels_in_span(
    rng: np.random.Generator,
    entry_levels: pd.Series,
    level_spans: pd.Series,
    grade_spans: GradeSpans,
) -> pd.Series:
    """Hire level for each posting draw, from its entry level and level span.

    One-step spans: entry level with ``one_step_lower_share``, else one up.
    Wider spans: entry level with ``wider_lowest_share``, else evenly spread
    over the higher levels.
    """
    entry = entry_levels.to_numpy(dtype=np.int64)
    span = level_spans.to_numpy(dtype=np.int64)
    draws = rng.random(len(entry))
    steps = np.zeros(len(entry), dtype=np.int64)

    one_step = span == 1
    steps[one_step] = (draws[one_step] >= grade_spans.one_step_lower_share).astype(np.int64)

    wider = span >= 2
    goes_up = wider & (draws >= grade_spans.wider_lowest_share)
    steps[goes_up] = rng.integers(1, span[goes_up] + 1)
    return pd.Series(entry + steps, index=entry_levels.index)


# --- work arrangement -----------------------------------------------------------


def draw_work_arrangements(
    rng: np.random.Generator, job_functions: pd.Series, config: GeneratorConfig
) -> pd.Series:
    arrangements = pd.Series("", index=job_functions.index, dtype="str")
    for job_function, positions in job_functions.groupby(job_functions).groups.items():
        shares = config.work_arrangement.shares(str(job_function))
        names = list(shares)
        probabilities = np.array([shares[name] for name in names], dtype=np.float64)
        picks = rng.choice(len(names), size=len(positions), p=probabilities / probabilities.sum())
        arrangements.loc[positions] = np.asarray(names)[picks]
    return arrangements


# --- managers -------------------------------------------------------------------


def assign_managers(
    rng: np.random.Generator, workers: pd.DataFrame, managers: Managers
) -> pd.DataFrame:
    """Pick people managers and build one reporting tree per business unit.

    About one in ``target_span + 1`` employees manages; managers are chosen by
    level (and by whether their role was posted as supervisory). Each manager
    gets a preferred team size drawn from ``span_min``-``span_max``. Managers are
    placed one layer at a time: each layer reports to the layer above, filling
    each parent to its team size (same job function first), so the tree is as
    shallow as the spans allow. Everyone else reports to front-line managers
    (those without manager reports) above their level, then to more senior
    managers with room, staying within ``span_max`` where possible.
    Returns ``is_people_manager`` and ``manager_worker_id`` (the unit head has none).
    """
    result = pd.DataFrame(
        {"is_people_manager": False, "manager_worker_id": pd.Series(pd.NA, dtype="string")},
        index=workers.index,
    )
    for _, unit in workers.groupby("business_unit_code"):
        manager_count = max(1, round(len(unit) / (managers.target_span + 1)))
        score = (
            unit["level_number"].to_numpy(dtype=np.float64)
            + 2.0 * unit["posted_as_manager"].to_numpy(dtype=np.float64)
            + rng.random(len(unit))
        )
        order = np.argsort(-score, kind="stable")
        manager_index = unit.index[order[:manager_count]]
        result.loc[manager_index, "is_people_manager"] = True

        manager_frame = unit.loc[manager_index]
        manager_ids = manager_frame["worker_id"].to_numpy()
        manager_levels = manager_frame["level_number"].to_numpy(dtype=np.int64)
        manager_functions = manager_frame["job_function"].to_numpy()
        report_counts = np.zeros(manager_count, dtype=np.int64)
        manager_report_counts = np.zeros(manager_count, dtype=np.int64)
        # Each manager's preferred team size, so spans vary across the approved range.
        capacity = rng.integers(managers.span_min, managers.span_max + 1, size=manager_count)

        # Managers, layer by layer under the layer above (highest scores on top).
        layer = np.array([0])
        position = 1
        while position < manager_count:
            next_size = min(manager_count - position, int(capacity[layer].sum()))
            for child in range(position, position + next_size):
                with_room = layer[report_counts[layer] < capacity[layer]]
                same_function = with_room[manager_functions[with_room] == manager_functions[child]]
                pool = same_function if len(same_function) else with_room
                # Fill one parent before starting the next, so spans stay full.
                parent = int(pool[np.argmax(report_counts[pool])])
                report_counts[parent] += 1
                manager_report_counts[parent] += 1
                result.loc[manager_index[child], "manager_worker_id"] = manager_ids[parent]
            layer = np.arange(position, position + next_size)
            position += next_size

        # Everyone else, least-loaded first within the first tier that has a match.
        front_line = manager_report_counts == 0
        individual_index = unit.index[order[manager_count:]]
        individual_levels = unit.loc[individual_index, "level_number"].to_numpy(dtype=np.int64)
        individual_functions = unit.loc[individual_index, "job_function"].to_numpy()
        all_managers = np.arange(manager_count)
        individual_managers = np.empty(len(individual_index), dtype=np.int64)
        for position, (level, function) in enumerate(
            zip(individual_levels, individual_functions, strict=True)
        ):
            senior = manager_levels > level
            same_function = manager_functions == function
            under_target = report_counts < capacity
            under_max = report_counts < managers.span_max
            preferences = (
                front_line & senior & same_function & under_target,
                front_line & senior & under_target,
                senior & same_function & under_target,
                senior & under_target,
                senior & under_max,
                (manager_levels >= level) & under_max,
                under_max,
            )
            pool = next(
                (all_managers[mask] for mask in preferences if mask.any()), all_managers
            )
            chosen = int(pool[np.argmin(report_counts[pool])])
            report_counts[chosen] += 1
            individual_managers[position] = chosen

        # Rebalance: managers below span_min take people below their level from
        # the most-loaded managers that can spare them.
        for manager in np.flatnonzero(report_counts < managers.span_min):
            while report_counts[manager] < managers.span_min:
                movable = np.flatnonzero(
                    (individual_levels < manager_levels[manager])
                    & (report_counts[individual_managers] > managers.span_min)
                    & (individual_managers != manager)
                )
                if len(movable) == 0:
                    break
                moved = int(movable[np.argmax(report_counts[individual_managers[movable]])])
                report_counts[individual_managers[moved]] -= 1
                individual_managers[moved] = manager
                report_counts[manager] += 1
        result.loc[individual_index, "manager_worker_id"] = manager_ids[individual_managers]
    return result


# --- starting workforce -----------------------------------------------------------


@dataclass(frozen=True)
class StartingWorkforce:
    workers: pd.DataFrame
    """One row per employee on the start date, with attributes and pay."""
    next_worker_number: int


def _sample_postings(
    rng: np.random.Generator, requisitions: pd.DataFrame, count: int
) -> pd.DataFrame:
    years = requisitions["position_open_date"].dt.year
    pool = requisitions[years.between(*STARTING_MIX_YEARS)]
    weights = pool["openings_to_fill"].to_numpy(dtype=np.float64)
    picks = rng.choice(len(pool), size=count, p=weights / weights.sum())
    sampled: pd.DataFrame = pool.iloc[picks].reset_index(drop=True)
    return sampled


def _pick_locations(
    rng: np.random.Generator, control_numbers: pd.Series, locations: pd.DataFrame
) -> pd.DataFrame:
    """One duty location per row, uniformly among the posting's locations."""
    grouped = locations.groupby("usajobs_control_number")
    starts = grouped.indices
    picked_rows = np.empty(len(control_numbers), dtype=np.int64)
    for position, control_number in enumerate(control_numbers.to_numpy()):
        rows = starts[control_number]
        picked_rows[position] = int(rows[int(rng.integers(len(rows)))])
    picked = locations.iloc[picked_rows][["location_key", "state", "region"]].reset_index(drop=True)
    picked.index = control_numbers.index
    return picked


def build_starting_workforce(
    rng: np.random.Generator,
    config: GeneratorConfig,
    requisitions: pd.DataFrame,
    locations: pd.DataFrame,
    bands: PayBands,
) -> StartingWorkforce:
    start: date = config.window.start
    # Approximately the configured headcount: a Poisson draw (about +/-140 at 20,000),
    # so neither the total nor any unit lands on a round number by construction.
    count = int(rng.poisson(config.company.starting_headcount))
    postings = _sample_postings(rng, requisitions, count)

    workers = pd.DataFrame(index=postings.index)
    workers["worker_id"] = worker_ids().take(count)
    workers["source_control_number"] = postings["usajobs_control_number"].astype("int64")
    for column in ("business_unit_code", "job_series_code", "job_function", "job_family"):
        workers[column] = postings[column]
    workers["level_number"] = draw_levels_in_span(
        rng, postings["level_number"], postings["level_span"], config.grade_spans
    )
    workers["level_code"] = "L" + workers["level_number"].astype("str")
    workers["posted_as_manager"] = postings["is_people_manager"].astype("bool")
    workers["clearance_level_name"] = postings["clearance_level_name"]
    workers = workers.join(
        _pick_locations(rng, postings["usajobs_control_number"], locations)
    )
    workers["work_arrangement"] = draw_work_arrangements(rng, workers["job_function"], config)

    demographics = draw_gender_and_ethnicity(rng, workers["job_function"], config.demographics)
    workers = workers.join(demographics)
    names = draw_names(rng, workers["gender"], config.demographics.name_from_other_gender_list)
    workers = workers.join(names)
    workers["work_email"] = work_emails(
        workers["first_name"].tolist(), workers["last_name"].tolist()
    )

    ages = draw_ages(
        rng,
        workers["job_function"],
        config.demographics,
        minimum_ages=minimum_ages_for_levels(workers["level_code"], config.demographics),
    )
    start_timestamp = pd.Timestamp(start)
    exact_ages = ages + rng.uniform(0.0, 0.999, len(ages))
    workers["birth_date"] = (
        start_timestamp - pd.to_timedelta(exact_ages * DAYS_PER_YEAR, unit="D")
    ).dt.normalize()
    tenure_years = draw_starting_tenure_years(rng, exact_ages, config.company, config.demographics)
    workers["hire_date"] = (
        start_timestamp - pd.to_timedelta(tenure_years * DAYS_PER_YEAR, unit="D")
    ).dt.ceil("D")

    band = bands.ranges(
        pd.Series(start.year, index=workers.index), workers["level_number"], workers["job_function"]
    )
    ratio_settings = [config.offers.compa_ratio(str(function)) for function in workers["job_function"]]
    means = np.array([setting.mean for setting in ratio_settings], dtype=np.float64)
    deviations = np.array([setting.sd for setting in ratio_settings], dtype=np.float64)
    lower = (band["band_minimum"] / band["band_midpoint"]).to_numpy(dtype=np.float64)
    upper = (band["band_maximum"] / band["band_midpoint"]).to_numpy(dtype=np.float64)
    position_in_band = draw_offer_positions(rng, means, deviations, lower, upper)
    workers["annual_salary"] = np.round(band["band_midpoint"].to_numpy() * position_in_band, -2)

    workers = workers.join(assign_managers(rng, workers, config.managers))
    workers = workers.drop(columns=["posted_as_manager"])
    workers = add_company_head(rng, workers, config, bands, worker_number=count + 1)
    return StartingWorkforce(workers=workers, next_worker_number=count + 2)


def add_company_head(
    rng: np.random.Generator,
    workers: pd.DataFrame,
    config: GeneratorConfig,
    bands: PayBands,
    worker_number: int,
) -> pd.DataFrame:
    """Add the CEO, to whom every business unit head reports.

    There is no corporate business unit, so the CEO sits in the largest unit
    and takes that unit head's job, location and clearance, at L10 and the top
    of the L10 band. ``is_company_head`` marks the CEO.
    """
    heads = workers["manager_worker_id"].isna()
    largest_unit = str(workers["business_unit_code"].value_counts().idxmax())
    template = workers[heads & workers["business_unit_code"].eq(largest_unit)].iloc[[0]].copy()
    template.index = pd.Index([workers.index.max() + 1])

    ceo = template
    ceo["worker_id"] = worker_id(worker_number)
    ceo["source_control_number"] = pd.NA
    ceo["level_number"] = 10
    ceo["level_code"] = "L10"
    ceo["is_people_manager"] = True
    ceo["manager_worker_id"] = pd.NA
    ceo["work_arrangement"] = "onsite"
    demographics = draw_gender_and_ethnicity(rng, ceo["job_function"], config.demographics)
    ceo["gender"] = demographics["gender"]
    ceo["ethnicity"] = demographics["ethnicity"]
    names = draw_names(rng, ceo["gender"], config.demographics.name_from_other_gender_list)
    ceo["first_name"] = names["first_name"]
    ceo["last_name"] = names["last_name"]

    start_timestamp = pd.Timestamp(config.window.start)
    age = draw_ages(
        rng,
        ceo["job_function"],
        config.demographics,
        minimum_ages=minimum_ages_for_levels(ceo["level_code"], config.demographics),
    ) + rng.uniform(0.0, 0.999, 1)
    ceo["birth_date"] = (start_timestamp - pd.to_timedelta(age * DAYS_PER_YEAR, unit="D")).dt.normalize()
    tenure = draw_starting_tenure_years(rng, age, config.company, config.demographics)
    ceo["hire_date"] = (start_timestamp - pd.to_timedelta(tenure * DAYS_PER_YEAR, unit="D")).dt.ceil("D")
    band = bands.ranges(
        pd.Series(config.window.start.year, index=ceo.index), ceo["level_number"], ceo["job_function"]
    )
    ceo["annual_salary"] = np.round(band["band_maximum"].to_numpy(), -2)

    combined = pd.concat([workers.assign(is_company_head=False), ceo.assign(is_company_head=True)])
    combined.loc[heads[heads].index, "manager_worker_id"] = ceo["worker_id"].iloc[0]
    combined["work_email"] = work_emails(
        combined["first_name"].tolist(), combined["last_name"].tolist()
    )
    return combined
