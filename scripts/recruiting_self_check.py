"""Run the recruiting simulation on the real requisitions and check results against targets.

Usage (from the repo root; needs the cached snapshot or BigQuery access):
    uv run python -m scripts.recruiting_self_check

Prints one line per check: the measured value, the target and PASS/CHECK. A CHECK is
not necessarily a bug; it means the value is outside the tolerance and needs a look.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from generator.config import BAD_MOVE_TYPES, WITHDRAWAL_EXIT_STAGES, GeneratorConfig, load_config
from generator.funnel import (
    OUTCOME_HIRED,
    OUTCOME_POSITION_CLOSED,
    STAGE_NAMES,
)
from generator.inputs import load_inputs
from generator.pay import build_pay_bands
from generator.recruiters import (
    ROLE_RECRUITER,
    expected_open_days,
    recruiting_manager_level_floors,
)
from generator.simulate_recruiting import RecruitingResult, simulate_recruiting
from generator.workforce import build_starting_workforce


@dataclass(frozen=True)
class Check:
    name: str
    value: float
    target: float
    tolerance: float

    @property
    def passed(self) -> bool:
        return abs(self.value - self.target) <= self.tolerance

    def line(self) -> str:
        status = "PASS " if self.passed else "CHECK"
        return f"{status} {self.name:<58} {self.value:>10.3f}  target {self.target:.3f} ± {self.tolerance:.3f}"


def _stage_rank(applications: pd.DataFrame) -> pd.Series:
    return applications["furthest_stage"].map({name: i for i, name in enumerate(STAGE_NAMES)})


def run_checks(
    result: RecruitingResult, postings: pd.DataFrame, config: GeneratorConfig
) -> list[Check]:
    applications = result.funnel.applications
    requisitions = result.requisitions
    moves = result.moves
    checks = [
        Check(
            "applications per requisition",
            len(applications) / len(requisitions),
            config.applicants.mean_per_opening_company,
            3.0,
        ),
        Check(
            "external requisitions left unfilled (pool ran out)",
            result.funnel.unfilled_external_openings,
            0,
            0,
        ),
    ]

    offers = applications[applications["offer_date"].notna()].merge(
        requisitions[["requisition_id", "approved_date"]],
        left_on="offer_requisition_id",
        right_on="requisition_id",
        suffixes=("", "_offer"),
    )
    checks.append(
        Check(
            "offers made before their requisition was approved",
            int((offers["offer_date"] < offers["approved_date"]).sum()),
            0,
            0,
        )
    )
    hires = applications[applications["outcome"].eq(OUTCOME_HIRED)].merge(
        requisitions[["requisition_id", "approved_date"]], on="requisition_id"
    )
    approved = requisitions.set_index("requisition_id")["approved_date"]
    checks.append(
        Check(
            "moves onto a requisition before it was approved",
            int(
                (
                    moves["move_date"].to_numpy() < approved[moves["to_requisition_id"]].to_numpy()
                ).sum()
            ),
            0,
            0,
        )
    )
    checks.append(
        Check(
            "hires accepted before their requisition was approved",
            int((hires["outcome_date"] < hires["approved_date"]).sum()),
            0,
            0,
        )
    )

    status = applications["usajobs_control_number"].map(
        postings.set_index("usajobs_control_number")["requisition_status"]
    )
    on_open = applications[status.eq("Open")]
    checks.append(
        Check(
            "'Position closed' on still-open postings",
            int(on_open["outcome"].eq(OUTCOME_POSITION_CLOSED).sum()),
            0,
            0,
        )
    )

    posting_of = requisitions.set_index("requisition_id")["usajobs_control_number"]
    ends_elsewhere = (
        applications["usajobs_control_number"].to_numpy()
        != posting_of[applications["requisition_id"]].to_numpy()
    )
    checks.append(
        Check(
            "applications ending on another posting, not evergreen",
            int(applications.loc[ends_elsewhere, "evergreen_role_id"].isna().sum()),
            0,
            0,
        )
    )

    exits = applications[applications["outcome"].isin(["Rejected", "Withdrew"])]
    stage = _stage_rank(exits)
    for index, name in enumerate(WITHDRAWAL_EXIT_STAGES):
        at_stage = exits[stage.eq(index)]
        checks.append(
            Check(
                f"withdrawal share, leaving at {name}",
                float(at_stage["outcome"].eq("Withdrew").mean()),
                config.funnel_external.withdrawal_share_by_exit_stage[name],
                0.01,
            )
        )

    issues = config.injected_issues
    for evergreen, target in (
        (True, issues.badly_recorded_moves_evergreen),
        (False, issues.badly_recorded_moves_within_posting),
    ):
        kind = moves[moves["is_evergreen_role"].eq(evergreen)]
        label = "evergreen" if evergreen else "within-posting"
        checks.append(
            Check(
                f"badly recorded {label} moves",
                float(kind["bad_move_type"].notna().mean()),
                target,
                0.01,
            )
        )
    bad = moves[moves["bad_move_type"].notna()]
    checks.append(
        Check(
            "share of bad moves by PE7 recruiters",
            float(bad["is_pe7_recruiter"].mean()),
            config.planted_effects.pe7_share_of_badly_recorded_moves,
            0.05,
        )
    )
    for move_type in BAD_MOVE_TYPES:
        checks.append(
            Check(
                f"bad-move type share: {move_type}",
                float(bad["bad_move_type"].eq(move_type).mean()),
                issues.badly_recorded_move_split[move_type],
                0.03,
            )
        )

    # Workload: open requisitions (estimated) per active recruiter, mid-year.
    staff = result.recruiters.recruiters
    recruiters = staff[staff["role"].eq(ROLE_RECRUITER)]
    team = result.recruiters.team_size
    ratios = []
    for year in range(config.window.start.year, config.window.end.year + 1):
        mid = pd.Timestamp(f"{year}-07-01")
        active = (
            (recruiters["start_date"] <= mid)
            & (recruiters["end_date"].isna() | (recruiters["end_date"] > mid))
        ).sum()
        open_requisitions = team.loc[team["year"].eq(year), "average_open_requisitions"].sum()
        ratios.append(open_requisitions / active)
    checks.append(
        Check(
            "open requisitions per active recruiter (mean of years)",
            float(np.mean(ratios)),
            config.recruiters.open_requisitions_per_recruiter,
            2.0,
        )
    )
    pe7 = staff[staff["is_pe7"]]
    checks.append(
        Check(
            "PE7 recruiters who leave during the window", int(pe7["end_date"].notna().sum()), 0, 0
        )
    )

    # Ordinary postings only: evergreen roles' hires also wait for staged approvals, and PE7
    # hold a larger share of those roles.
    pe7_posting = requisitions.groupby("usajobs_control_number")["is_pe7_recruiter"].any()
    hired = applications[
        applications["outcome"].eq(OUTCOME_HIRED) & applications["evergreen_role_id"].isna()
    ]
    on_pe7 = hired["usajobs_control_number"].map(pe7_posting).astype(bool)
    days = (hired["outcome_date"] - hired["application_date"]).dt.days
    split = config.stage_days.external_split
    share = {
        "application_to_recruiter_screen": split["application_to_recruiter_screen"],
        "recruiter_screen_to_hiring_manager_review": split[
            "recruiter_screen_to_hiring_manager_review"
        ],
        "interview_scheduling": split["hiring_manager_review_to_interviews_done"]
        * (1 - config.funnel_external.hiring_manager_review_share),
        "interviews_to_offer": split["interviews_to_offer"],
    }
    multipliers = config.planted_effects.pe7_stage_multipliers
    expected = 1 + sum(share[key] * (multipliers[key] - 1) for key in share)
    checks.append(
        Check(
            "days to hire, PE7 ordinary postings / others",
            float(days[on_pe7].mean() / days[~on_pe7].mean()),
            expected,
            0.06,
        )
    )
    checks.extend(_approval_checks(result))
    checks.extend(_desk_and_workload_checks(result, config))
    checks.extend(_offer_checks(result, postings, config))
    return checks


def _role(requisitions: pd.DataFrame) -> pd.Series:
    return requisitions["evergreen_role_id"].fillna(
        requisitions["usajobs_control_number"].astype(str)
    )


def _approval_checks(result: RecruitingResult) -> list[Check]:
    """Every application arrived while its role had an approved requisition still open."""
    requisitions = result.requisitions.assign(role=_role(result.requisitions))
    hires_externally = requisitions.groupby("role")["fill_type"].transform(
        lambda types: types.eq("external").any()
    )
    candidates = requisitions[~hires_externally | requisitions["fill_type"].eq("external")]
    applications = result.funnel.applications[["application_id", "application_date"]].assign(
        role=result.funnel.applications["evergreen_role_id"].fillna(
            result.funnel.applications["usajobs_control_number"].astype(str)
        )
    )
    pairs = applications.merge(candidates[["role", "approved_date", "filled_date"]], on="role")
    open_then = (pairs["approved_date"] <= pairs["application_date"]) & (
        pairs["filled_date"].isna() | (pairs["filled_date"] > pairs["application_date"])
    )
    covered = open_then.groupby(pairs["application_id"]).any()
    return [
        Check(
            "applications arriving with no approved requisition open",
            int((~covered).sum()),
            0,
            0,
        )
    ]


def _desk_and_workload_checks(result: RecruitingResult, config: GeneratorConfig) -> list[Check]:
    plan = result.recruiters
    settings = config.recruiters
    team = plan.team_size
    checks = [
        Check(
            "Information Systems years with a non-exempt desk",
            int(team.loc[team["business_unit_code"].eq("INFO"), "has_non_exempt_desk"].sum()),
            0,
            0,
        ),
        Check(
            "Ship Systems years without a non-exempt desk",
            int((~team.loc[team["business_unit_code"].eq("SHIP"), "has_non_exempt_desk"]).sum()),
            0,
            0,
        ),
    ]
    # Steered evergreen roles: PE7 recruiters' evergreen roles within the configured range
    # (capped by what the unit has).
    first = result.requisitions.dropna(subset=["evergreen_role_id"])
    pe7_roles = (
        first[first["is_pe7_recruiter"]].groupby("recruiter_id")["evergreen_role_id"].nunique()
    )
    low, _ = config.planted_effects.pe7_evergreen_roles_per_recruiter
    pe7 = plan.recruiters[plan.recruiters["is_pe7"]]
    unit_roles = first.groupby("business_unit_code")["evergreen_role_id"].nunique()
    outside = 0
    for _, recruiter in pe7.iterrows():
        held = int(pe7_roles.get(recruiter["recruiter_id"], 0))
        available = int(unit_roles.get(recruiter["business_unit_code"], 0))
        if held < min(low, available):  # more is fine: they also get roles by workload
            outside += 1
    checks.append(Check("PE7 recruiters below their steered evergreen roles", outside, 0, 0))

    # Recruiters (PE7's stay by design) leave at the company rate per average headcount.
    staff = plan.recruiters[plan.recruiters["role"].eq("Recruiter") & ~plan.recruiters["is_pe7"]]
    staff_years = (
        (staff["end_date"].fillna(pd.Timestamp(config.window.end)) - staff["start_date"]).dt.days
        / 365.25
    ).sum()
    staff_rate = config.exits.annual_rate
    checks.append(
        Check(
            "recruiter exits per recruiter-year (2 SE)",
            float(staff["end_reason"].eq("Left the company").sum() / staff_years),
            staff_rate,
            2 * float(np.sqrt(staff_rate / staff_years)),
        )
    )

    managers = plan.recruiters[plan.recruiters["role"].eq("Recruiting manager")]
    floors = managers["business_unit_code"].map(
        recruiting_manager_level_floors(result.requisitions, config)
    )
    manager_level = managers["level_code"].str[1:].astype("Float64")
    checks.append(
        Check(
            "recruiting managers without a level or below their unit's floor",
            int((manager_level.isna() | (manager_level < floors)).sum()),
            0,
            0,
        )
    )
    left = managers["end_reason"].eq("Left the company")
    years = (
        (
            managers["end_date"].fillna(pd.Timestamp(config.window.end)) - managers["start_date"]
        ).dt.days
        / 365.25
    ).sum()
    rate = settings.recruiting_manager_annual_exit_rate
    checks.append(
        Check(
            "recruiting manager exits per manager-year (2 SE of this small sample)",
            float(left.sum() / years),
            rate,
            2 * float(np.sqrt(rate / years)),
        )
    )
    successors = managers.sort_values("start_date").groupby("business_unit_code")
    gaps = (
        successors["start_date"].shift(-1) - managers.sort_values("start_date")["end_date"]
    ).dt.days
    low_gap, high_gap = settings.recruiting_manager_vacancy_days
    checks.append(
        Check(
            "recruiting manager vacancies outside the range",
            int(((gaps.dropna() < low_gap) | (gaps.dropna() > high_gap)).sum()),
            0,
            0,
        )
    )
    return checks


def _offer_checks(
    result: RecruitingResult, postings: pd.DataFrame, config: GeneratorConfig
) -> list[Check]:
    offers = result.offers.offers.join(
        postings.set_index("usajobs_control_number"), on="usajobs_control_number"
    )
    hires = result.offers.hires
    offered = result.funnel.applications["offer_date"].notna()
    posted = offers["has_salary_range"]
    outside = ~offers.loc[posted, "offered_annual_salary"].between(
        offers.loc[posted, "annual_minimum_salary"], offers.loc[posted, "annual_maximum_salary"]
    )
    level = offers["offered_level_code"].str[1:].astype(int)
    checks = [
        Check("offers per offered application", len(offers) / int(offered.sum()), 1.0, 0.0),
        Check("offers outside the posted pay range", int(outside.sum()), 0, 0),
        Check(
            "offer levels outside the posting's grade span",
            int((~level.between(offers["level_number"], offers["level_max_number"])).sum()),
            0,
            0,
        ),
        Check(
            "start dates not on the start weekday",
            int((hires["planned_start_date"].dt.day_of_week != config.offers.start_weekday).sum()),
            0,
            0,
        ),
        Check(
            "hires starting before acceptance + wait + notice",
            int(
                (
                    hires["planned_start_date"]
                    < hires["accepted_date"]
                    + pd.to_timedelta(hires["clearance_wait_days"] + hires["notice_days"], unit="D")
                ).sum()
            ),
            0,
            0,
        ),
    ]
    clearance = config.clearance
    for name, shares in clearance.external_hire_path.items():
        waiting = hires[
            hires["clearance_process"].eq(name)
            & hires["clearance_path"].isin(["interim", "full_investigation"])
        ]
        expected = shares["interim"] / (shares["interim"] + shares["full_investigation"])
        checks.append(
            Check(
                f"{name} hires not cleared (no Secret held): interim share",
                float(waiting["clearance_path"].eq("interim").mean()),
                expected,
                0.02,
            )
        )
        full = waiting[waiting["clearance_path"].eq("full_investigation")]
        expected_days = [
            clearance.full_investigation_mean_days(name, int(year))
            for year in full["accepted_date"].dt.year
        ]
        checks.append(
            Check(
                f"{name} full investigation wait / that year's mean",
                float(full["clearance_wait_days"].mean() / np.mean(expected_days)),
                1.0,
                0.05,
            )
        )
    applications = result.funnel.applications
    top_secret = (
        applications["usajobs_control_number"]
        .map(postings.set_index("usajobs_control_number")["clearance_process"])
        .eq("Top Secret")
    )
    uncleared = applications[top_secret & ~applications["is_cleared"]]
    checks.append(
        Check(
            "Top Secret applicants without one who hold a Secret",
            float(uncleared["holds_secret_only"].mean()),
            clearance.secret_holders_among_uncleared_top_secret_applicants,
            0.01,
        )
    )
    full = hires[hires["clearance_path"].eq("full_investigation")]
    checks.append(
        Check(
            "full-investigation hires who withdraw before starting",
            float(full["withdrawal_date"].notna().mean()),
            clearance.withdraw_during_full_investigation,
            0.02,
        )
    )
    withdrawn = hires[hires["status"].eq("Withdrew before start")]
    reopened = result.requisitions.set_index("requisition_id")
    checks.append(
        Check(
            "withdrawals before start without a reopened requisition",
            int(
                (
                    reopened.loc[withdrawn["requisition_id"], "reopened_date"].to_numpy()
                    != withdrawn["withdrawal_date"].to_numpy()
                ).sum()
            ),
            0,
            0,
        )
    )
    return checks


def _print_offer_summary(
    result: RecruitingResult, postings: pd.DataFrame, config: GeneratorConfig
) -> None:
    offers = result.offers.offers.join(
        postings.set_index("usajobs_control_number")[["job_function"]], on="usajobs_control_number"
    ).merge(result.funnel.applications[["application_id", "source"]], on="application_id")
    settings = config.offers
    group = offers["job_function"].map(
        lambda f: (
            "premium"
            if f in settings.premium_functions
            else ("discount" if f in settings.discount_functions else "other")
        )
    )
    realized = offers.groupby(group)["compa_ratio"].mean().round(3).to_dict()
    configured = {
        "premium": settings.premium.mean,
        "discount": settings.discount.mean,
        "other": settings.other.mean,
    }
    print(f"offers {len(offers):,}; compa ratio realized {realized} vs configured {configured}")
    by_source = offers.groupby("source")["compa_ratio"].mean() - offers["compa_ratio"].mean()
    print("compa ratio by source minus overall:", by_source.round(3).to_dict())
    print(
        "offers bounded by the posted range only (it misses the level's band):",
        int(offers["bounded_by_posting_only"].sum()),
    )
    hires = result.offers.hires
    print("hire status:", hires["status"].value_counts().to_dict())
    print(
        "clearance path by process:",
        hires.groupby(hires["clearance_process"].fillna("none"))["clearance_path"]
        .value_counts(normalize=True)
        .round(3)
        .to_dict(),
    )
    to_start = (hires["planned_start_date"] - hires["accepted_date"]).dt.days
    print(
        "days from acceptance to start, median by path:",
        to_start.groupby(hires["clearance_path"]).median().to_dict(),
    )


def _open_by_recruiter_day(result: RecruitingResult, config: GeneratorConfig) -> pd.Series:
    """Open requisitions (the workload estimate) per recruiter per day they held any."""
    start, end = expected_open_days(result.requisitions, config)
    spans = pd.DataFrame(
        {"requisition_id": result.requisitions["requisition_id"], "open": start, "close": end}
    )
    held = result.recruiters.assignments.assign(
        day=result.recruiters.assignments["assigned_date"]
        .to_numpy(dtype="datetime64[D]")
        .astype(np.int64)
    ).merge(spans, on="requisition_id")
    held = held.sort_values(["requisition_id", "day"])
    held["until"] = held.groupby("requisition_id")["day"].shift(-1).fillna(held["close"])
    held["from"] = np.maximum(held["day"], held["open"])
    events = pd.concat(
        [
            pd.DataFrame({"recruiter_id": held["recruiter_id"], "day": held["from"], "step": 1}),
            pd.DataFrame({"recruiter_id": held["recruiter_id"], "day": held["until"], "step": -1}),
        ]
    ).sort_values(["recruiter_id", "day", "step"])
    events = events.groupby(["recruiter_id", "day"])["step"].sum().reset_index()
    events["open"] = events.groupby("recruiter_id")["step"].cumsum()
    events["next"] = events.groupby("recruiter_id")["day"].shift(-1)
    events = events.dropna(subset=["next"])
    events = events[events["open"] > 0]
    return pd.Series(
        np.repeat(events["open"].to_numpy(), (events["next"] - events["day"]).astype(np.int64)),
        index=np.repeat(
            events["recruiter_id"].to_numpy(), (events["next"] - events["day"]).astype(np.int64)
        ),
    )


def main() -> None:
    config = load_config()
    inputs = load_inputs(config)
    postings = inputs.requisitions
    rng = np.random.default_rng(config.random_seed)
    # The starting workforce supplies the recruiting team's worker IDs and levels.
    bands = build_pay_bands(postings)
    workers = build_starting_workforce(rng, config, postings, inputs.locations, bands).workers
    result = simulate_recruiting(rng, postings, config, workers, bands)
    checks = run_checks(result, postings, config)
    applications = result.funnel.applications
    print(
        f"applications {len(applications):,}; requisitions {len(result.requisitions):,}; moves {len(result.moves):,}"
    )
    print("outcomes:", applications["outcome"].value_counts().to_dict())
    rank = _stage_rank(applications)
    print(
        "interview -> offer: %.3f (accepted Dec 23 at ~0.23 on hiring postings)"
        % ((rank > 3).sum() / (rank >= 3).sum())
    )
    print(
        "dropped: could not apply (no approved requisition open):",
        f"{result.funnel.dropped_no_open_requisition:,}",
    )
    open_days = _open_by_recruiter_day(result, config)
    ceiling = config.recruiters.max_open_requisitions
    print(
        f"recruiter-days above the soft ceiling of {ceiling}: {(open_days > ceiling).mean():.3f}"
        f"; above {ceiling + 4}: {(open_days > ceiling + 4).mean():.3f}"
        f"; most at once: {int(open_days.max())}"
    )
    held = result.moves.merge(
        result.funnel.requisition_fills, left_on="from_requisition_id", right_on="requisition_id"
    )
    hold_days = (held["move_date"] - held["filled_date"]).dt.days
    print(
        f"moves after a hold for the next approval: {int((hold_days > 0).sum()):,}"
        f" (median hold {hold_days[hold_days > 0].median():.0f} days)"
    )
    managers = result.recruiters.recruiters
    managers = managers[managers["role"].eq("Recruiting manager")]
    print(
        "recruiting managers by level:",
        managers["level_code"].fillna("unknown").value_counts().to_dict(),
    )
    _print_offer_summary(result, postings, config)
    requisitions = result.requisitions
    reopened = requisitions[requisitions["reopened_from_requisition_id"].notna()]
    filler = reopened["filling_application_id"].map(
        result.funnel.applications.set_index("application_id")["is_repost_application"]
    )
    reengaged = result.funnel.applications[result.funnel.applications["reengaged_date"].notna()]
    print(
        f"reopened requisitions {len(reopened):,}: filled by re-engaged {int(filler.eq(False).sum())},"
        f" by repost {int(filler.eq(True).sum())}, open at end {int(filler.isna().sum())};"
        f" re-engaged candidates {len(reengaged):,}, accepted"
        f" {reengaged['outcome'].eq(OUTCOME_HIRED).mean():.2f};"
        f" repost applications {int(result.funnel.applications['is_repost_application'].sum()):,}"
    )
    for check in checks:
        print(check.line())
    failed = sum(not check.passed for check in checks)
    print(f"{len(checks) - failed} of {len(checks)} checks pass")


if __name__ == "__main__":
    main()
