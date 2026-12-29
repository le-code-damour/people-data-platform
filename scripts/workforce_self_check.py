"""Run the monthly workforce simulation on the real requisitions and check it against targets.

Usage (from the repo root; needs the cached snapshot or BigQuery access):
    uv run python -m scripts.workforce_self_check

Prints the yearly flows and structure, then one line per check: the measured value, the
target and PASS/CHECK. A CHECK is not necessarily a bug; it means the value is outside the
tolerance and needs a look. Planted-effect ratios compare groups at mid-year with their
exits over that year, so they are approximate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from generator.config import GeneratorConfig, load_config
from generator.inputs import load_inputs
from generator.monthly import (
    ACTION_HIRE,
    ACTION_PAY,
    ACTION_REHIRE,
    ACTION_TERMINATION,
    ACTION_TRANSFER,
    EXIT_VOLUNTARY,
    REASON_DISMISSAL,
    REASON_POSITION_ELIMINATED,
    REASON_RIF,
    ROLE_MANAGER,
    ROLE_TEAM_LEAD,
    WorkforceHistory,
    simulate_workforce,
)
from generator.pay import PayBands, build_pay_bands
from generator.simulate_recruiting import RecruitingResult, simulate_recruiting
from generator.workforce import StartingWorkforce, build_starting_workforce
from scripts.recruiting_self_check import Check

STINT_STARTS = ("Starting record", ACTION_HIRE, ACTION_REHIRE)


def snapshot(events: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Each employee's latest record on ``day`` (those employed then)."""
    latest = events[events["effective_date"] <= day].groupby("worker_id").tail(1)
    return latest[latest["action"].ne(ACTION_TERMINATION)].set_index("worker_id")


def _exits_within_year(
    terminations: pd.DataFrame, people: pd.Index, day: pd.Timestamp
) -> pd.Series:
    """Whether each person leaves (any reason but the planted layoff) within a year of ``day``."""
    window = terminations[
        (terminations["termination_date"] > day)
        & (terminations["termination_date"] <= day + pd.DateOffset(years=1))
        & terminations["reason"].ne(REASON_RIF)
    ]
    return pd.Series(people.isin(window["worker_id"]), index=people)


def _voluntary_within_year(
    terminations: pd.DataFrame, people: pd.Index, day: pd.Timestamp
) -> pd.Series:
    voluntary = terminations[terminations["termination_type"].eq(EXIT_VOLUNTARY)]
    return _exits_within_year(voluntary, people, day)


def _ratio(numerator: pd.Series, denominator: pd.Series) -> float:
    return float(numerator.mean() / denominator.mean())


def run_checks(
    history: WorkforceHistory,
    starting: StartingWorkforce,
    recruiting: RecruitingResult,
    bands: PayBands,
    config: GeneratorConfig,
) -> list[Check]:
    events = history.job_history
    terminations = history.terminations
    counts = history.monthly_headcount
    checks: list[Check] = []

    flows = (
        counts["start"]
        + counts["hires"]
        - counts["exits"]
        + counts["transfers_in"]
        - counts["transfers_out"]
    )
    checks.append(
        Check(
            "monthly headcount rows that don't reconcile",
            float((flows != counts["end"]).sum()),
            0,
            0,
        )
    )
    stint = events.groupby("worker_id")["action"].transform(
        lambda actions: actions.isin(STINT_STARTS).cumsum()
    )
    keyed = events.assign(stint=stint)
    exit_day = keyed[keyed["action"].eq(ACTION_TERMINATION)].set_index(["worker_id", "stint"])[
        "effective_date"
    ]
    after = keyed.set_index(["worker_id", "stint"])["effective_date"] > exit_day.reindex(
        keyed.set_index(["worker_id", "stint"]).index
    )
    checks.append(Check("events dated after the person's exit", float(after.sum()), 0, 0))

    person_years = counts["end"].sum() / 12
    base = terminations[terminations["reason"].ne(REASON_RIF)]
    checks.append(
        Check(
            "exits per average headcount, 10 years (without PE5)",
            len(base) / person_years,
            config.exits.annual_rate,
            0.005,
        )
    )
    shares = base["termination_type"].value_counts(normalize=True)
    tolerance = {"voluntary": 0.02, "involuntary": 0.02, "other": 0.01}
    for kind, share in config.exits.split.items():
        checks.append(
            Check(f"exit split: {kind}", float(shares[kind.capitalize()]), share, tolerance[kind])
        )
    involuntary = base["reason"].isin([REASON_POSITION_ELIMINATED, REASON_DISMISSAL])
    layoffs = base.loc[involuntary, "reason"].eq(REASON_POSITION_ELIMINATED).mean()
    checks.append(
        Check(
            "involuntary exits that are layoffs (incl. recruiter cuts)",
            float(layoffs),
            config.exits.involuntary_layoff_share,
            0.03,
        )
    )

    starts = events[events["action"].isin([ACTION_HIRE, ACTION_REHIRE])]
    checks.append(
        Check(
            "rehires among external hires",
            float(starts["action"].eq(ACTION_REHIRE).mean()),
            config.rehires.share_of_external_hires,
            0.01,
        )
    )

    transfers = events[events["action"].eq(ACTION_TRANSFER)]
    mid_years = [pd.Timestamp(f"{year}-07-01") for year in range(2017, 2027)]
    snapshots = {day: snapshot(events, day) for day in mid_years}
    eligible = np.mean([snap["role_type"].ne(ROLE_MANAGER).sum() for snap in snapshots.values()])
    checks.append(
        Check(
            "transfers per non-manager per year",
            len(transfers) / eligible / 10,
            config.transfer_annual_rate,
            0.006,
        )
    )
    reasons = transfers["reason"].value_counts(normalize=True)
    for kind, label in (
        ("manager", "New manager"),
        ("location", "New location"),
        ("business_unit", "New business unit"),
    ):
        checks.append(
            Check(
                f"transfer split: {kind}",
                float(reasons.get(label, 0.0)),
                config.transfer_split[kind],
                0.03,
            )
        )

    # Merit: eligible = employed on April 1 and hired by the prior year's end.
    no_increase, eligible_count = 0, 0
    for year in range(2018, 2027):
        april = pd.Timestamp(f"{year}-04-01")
        # Merit runs first on April 1, so everyone employed on March 31 is in scope.
        before = snapshot(events, april - pd.Timedelta(days=1))
        stint_start = starts[starts["effective_date"] < april].groupby("worker_id")[
            "effective_date"
        ]
        hired_on = stint_start.max().to_dict()
        start_of_year = pd.Timestamp(f"{year}-01-01")
        employed = [
            w for w in before.index if hired_on.get(w, pd.Timestamp("2000-01-01")) < start_of_year
        ]
        merit = set(
            events.loc[
                events["action"].eq(ACTION_PAY) & events["effective_date"].eq(april), "worker_id"
            ]
        )
        eligible_count += len(employed)
        no_increase += sum(worker not in merit for worker in employed)
    checks.append(
        Check(
            "eligible employees with no merit increase",
            no_increase / eligible_count,
            config.pay.merit_no_increase_share,
            0.01,
        )
    )

    effects = config.planted_effects
    rif = terminations[terminations["reason"].eq(REASON_RIF)]
    rif_day = rif["termination_date"].min()
    strat = snapshot(events, rif_day - pd.Timedelta(days=1))
    strat_count = strat["business_unit_code"].eq(effects.pe5_business_unit).sum()
    checks.append(
        Check("PE5 layoff share of its unit", len(rif) / strat_count, effects.pe5_share, 0.01)
    )

    pe1: list[float] = []
    pe1_other: list[float] = []
    pe2: list[float] = []
    pe3: list[float] = []
    pe6: list[float] = []
    for day, snap in snapshots.items():
        voluntary = _voluntary_within_year(terminations, snap.index, day)
        any_exit = _exits_within_year(terminations, snap.index, day)
        tech = snap["job_function"].eq(effects.pe1_job_function)
        low, high = effects.pe1_years
        (pe1 if low <= day.year <= high else pe1_other).append(
            _ratio(voluntary[tech], voluntary[~tech])
        )
        midpoint = bands.midpoints(
            pd.Series(day.year, index=snap.index),
            snap["level_code"].str[1:].astype("int64"),
            snap["job_function"],
        )
        below = snap["annual_salary"] < midpoint
        pe2.append(_ratio(voluntary[below], voluntary[~below]))
        pe6_team = snap["manager_worker_id"].isin(history.ground_truth["pe6_managers"]["worker_id"])
        if pe6_team.sum() > 20:
            pe6.append(_ratio(any_exit[pe6_team], any_exit[~pe6_team]))
    checks.append(
        Check(
            "PE1 Technology quits vs others, ratio in years / outside",
            float(np.mean(pe1) / np.mean(pe1_other)),
            effects.pe1_multiplier,
            0.25,
        )
    )
    checks.append(
        Check(
            "PE2 quits below vs at or above band midpoint",
            float(np.mean(pe2)),
            effects.pe2_multiplier,
            0.2,
        )
    )
    checks.append(
        Check(
            "PE6 managers' team exits vs others", float(np.mean(pe6)), effects.pe6_multiplier, 0.5
        )
    )
    hires = recruiting.offers.hires
    referral = (
        hires["application_id"]
        .map(recruiting.funnel.applications.set_index("application_id")["source"])
        .eq("referral")
    )
    first_hires = events[events["action"].eq(ACTION_HIRE)].drop_duplicates("worker_id")
    requisition_of = first_hires.set_index("worker_id")["requisition_id"]
    referral_requisitions = set(hires.loc[referral, "requisition_id"])
    first_year = terminations.merge(first_hires[["worker_id", "effective_date"]], on="worker_id")
    first_year = first_year[
        (first_year["termination_date"] - first_year["effective_date"]).dt.days < 365
    ]
    hired_early = first_hires[first_hires["effective_date"] < pd.Timestamp("2025-12-31")]
    is_referral = hired_early["worker_id"].map(requisition_of).isin(referral_requisitions)
    left = hired_early["worker_id"].isin(first_year["worker_id"])
    pe3.append(_ratio(left[is_referral.to_numpy()], left[~is_referral.to_numpy()]))
    checks.append(
        Check(
            "PE3 referral first-year exits vs other hires",
            float(pe3[0]),
            effects.pe3_first_year_attrition_multiplier,
            0.15,
        )
    )

    end = snapshot(events, pd.Timestamp(config.window.end))
    share = end["role_type"].eq(ROLE_MANAGER).mean()
    checks.append(
        Check(
            "people managers at the end (splits stop at the cap)",
            float(share),
            config.managers.split_max_manager_share,
            0.02,
        )
    )
    del starting
    return checks


def _print_summary(history: WorkforceHistory, config: GeneratorConfig) -> None:
    events = history.job_history
    counts = history.monthly_headcount
    terminations = history.terminations
    year = counts["month"].str[:4]
    average = counts.groupby(year)["end"].sum() / 12
    table = pd.DataFrame(
        {
            "jan_1": counts[counts["month"].str.endswith("-01")].groupby(year)["start"].sum(),
            "dec_31": counts[counts["month"].str.endswith("-12")].groupby(year)["end"].sum(),
            "hires": counts.groupby(year)["hires"].sum(),
            "exits": counts.groupby(year)["exits"].sum(),
        }
    )
    table["exit_rate"] = (table["exits"] / average).round(3)
    by_type = terminations.assign(year=terminations["termination_date"].dt.year.astype(str))
    table = table.join(
        by_type.pivot_table(
            index="year", columns="termination_type", values="worker_id", aggfunc="count"
        )
        .div(average, axis=0)
        .round(3)
    )
    actions = events.assign(year=events["effective_date"].dt.year.astype(str))
    rates = actions.pivot_table(index="year", columns="action", values="worker_id", aggfunc="count")
    for action in ("Promotion", "Transfer", "Manager change"):
        table[action.lower().replace(" ", "_")] = (rates[action] / average).round(3)
    structure = []
    for day in [pd.Timestamp(f"{y}-12-31") for y in range(2017, 2027)]:
        snap = snapshot(events, day)
        managers = snap[snap["role_type"].eq(ROLE_MANAGER)]
        spans = snap.groupby("manager_worker_id").size().reindex(managers.index, fill_value=0)
        structure.append(
            {
                "year": str(day.year),
                "manager_share": round(float(len(managers) / len(snap)), 3),
                "team_leads": int(snap["role_type"].eq(ROLE_TEAM_LEAD).sum()),
                "median_span": float(spans.median()),
                "spans_under_5": int((spans < config.managers.span_min).sum()),
                "spans_over_12": int((spans > config.managers.span_max).sum()),
            }
        )
    table = table.join(pd.DataFrame(structure).set_index("year"))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table)
    print("termination reasons:", terminations["reason"].value_counts().to_dict())
    workers = history.workers
    supervisory = workers[workers["was_supervisory_hire"]]
    hires = events[events["action"].isin([ACTION_HIRE, ACTION_REHIRE])]
    supervisory_hires = hires[hires["worker_id"].isin(supervisory["worker_id"])]
    seat_changes = (
        events[events["action"].eq("Role change")].groupby("worker_id")["effective_date"].min()
    )
    at_start = supervisory_hires["role_type"].eq(ROLE_MANAGER)
    waited = (
        seat_changes.reindex(supervisory_hires["worker_id"]).to_numpy()
        - supervisory_hires["effective_date"].to_numpy()
    )
    within_year = at_start.to_numpy() | (waited <= np.timedelta64(365, "D"))
    active = supervisory[supervisory["is_active"]]
    print(
        f"supervisory hires {len(supervisory_hires):,}: people manager at start {at_start.mean():.3f},"
        f" within a year {within_year.mean():.3f}; active at the end {len(active):,}, of whom team"
        f" leads {active['role_type'].eq(ROLE_TEAM_LEAD).mean():.3f}"
    )
    merit = events[events["action"].eq(ACTION_PAY)].copy()
    previous = events.groupby("worker_id")["annual_salary"].shift()
    increase = events["annual_salary"] / previous - 1
    print(
        f"merit increases: mean {increase[merit.index].mean():.4f},"
        f" median {increase[merit.index].median():.4f}"
    )
    print(
        "hiring manager records:",
        history.hiring_managers["reason"].value_counts().to_dict(),
        "| rehires with a new ID:",
        len(history.ground_truth["rehires_with_new_id"]),
    )


def main() -> None:
    config = load_config()
    inputs = load_inputs(config)
    postings = inputs.requisitions
    rng = np.random.default_rng(config.random_seed)
    bands = build_pay_bands(postings)
    starting = build_starting_workforce(rng, config, postings, inputs.locations, bands)
    recruiting = simulate_recruiting(rng, postings, config, starting.workers, bands)
    history = simulate_workforce(
        rng, starting, recruiting, postings, inputs.locations, bands, config
    )
    _print_summary(history, config)
    checks = run_checks(history, starting, recruiting, bands, config)
    for check in checks:
        print(check.line())
    failed = sum(not check.passed for check in checks)
    print(f"{len(checks) - failed} of {len(checks)} checks pass")


if __name__ == "__main__":
    main()
