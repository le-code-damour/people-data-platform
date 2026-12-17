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
    level (and by whether their role was posted as supervisory). Managers report
    to higher-ranked managers breadth-first, so the tree stays balanced; everyone
    else reports to the least-loaded manager above their level, in their job
    function when possible. Returns ``is_people_manager`` and
    ``manager_worker_id`` for each worker (the unit head has no manager).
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
        manager_positions = order[:manager_count]
        manager_index = unit.index[manager_positions]
        result.loc[manager_index, "is_people_manager"] = True

        manager_frame = unit.loc[manager_index]
        manager_ids = manager_frame["worker_id"].to_numpy()
        manager_levels = manager_frame["level_number"].to_numpy(dtype=np.int64)
        manager_functions = manager_frame["job_function"].to_numpy()
        report_counts = np.zeros(manager_count, dtype=np.int64)

        # Managers: breadth-first under earlier (higher-scored) managers.
        for position in range(1, manager_count):
            earlier = np.arange(position)
            open_slots = earlier[report_counts[earlier] < managers.target_span]
            if len(open_slots) == 0:
                open_slots = earlier[report_counts[earlier] < managers.span_max]
            if len(open_slots) == 0:
                open_slots = earlier
            same_function = open_slots[manager_functions[open_slots] == manager_functions[position]]
            parent = int((same_function if len(same_function) else open_slots)[0])
            report_counts[parent] += 1
            result.loc[manager_index[position], "manager_worker_id"] = manager_ids[parent]

        # Everyone else: the least-loaded manager with room, trying in order:
        # above their level in their function, above their level, at or above
        # their level, then anyone with room (and, failing that, anyone).
        individual_index = unit.index[order[manager_count:]]
        individual_levels = unit.loc[individual_index, "level_number"].to_numpy(dtype=np.int64)
        individual_functions = unit.loc[individual_index, "job_function"].to_numpy()
        all_managers = np.arange(manager_count)
        for row_index, level, function in zip(
            individual_index, individual_levels, individual_functions, strict=True
        ):
            same_function = manager_functions == function
            has_room = report_counts < managers.span_max
            preferences = (
                (manager_levels > level) & same_function & has_room,
                (manager_levels > level) & has_room,
                (manager_levels >= level) & has_room,
                has_room,
            )
            pool = next(
                (all_managers[mask] for mask in preferences if mask.any()), all_managers
            )
            chosen = int(pool[np.argmin(report_counts[pool])])
            report_counts[chosen] += 1
            result.loc[row_index, "manager_worker_id"] = manager_ids[chosen]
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
    count = config.company.starting_headcount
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
    return StartingWorkforce(workers=workers, next_worker_number=count + 1)
