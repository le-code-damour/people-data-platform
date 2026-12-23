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
from generator.recruiters import ROLE_RECRUITER
from generator.simulate_recruiting import RecruitingResult, simulate_recruiting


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

    pe7_posting = requisitions.groupby("usajobs_control_number")["is_pe7_recruiter"].any()
    hired = applications[applications["outcome"].eq(OUTCOME_HIRED)]
    on_pe7 = hired["usajobs_control_number"].map(pe7_posting).astype(bool)
    days = (hired["outcome_date"] - hired["application_date"]).dt.days
    split = config.stage_days.external_split
    owned = (
        split["application_to_recruiter_screen"]
        + split["recruiter_screen_to_hiring_manager_review"]
        + split["interviews_to_offer"]
    )
    expected = 1 + owned * (config.planted_effects.pe7_stage_multiplier - 1)
    checks.append(
        Check(
            "days to hire, PE7 postings / others",
            float(days[on_pe7].mean() / days[~on_pe7].mean()),
            expected,
            0.06,
        )
    )
    return checks


def main() -> None:
    config = load_config()
    postings = load_inputs(config).requisitions
    result = simulate_recruiting(np.random.default_rng(config.random_seed), postings, config)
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
    for check in checks:
        print(check.line())
    failed = sum(not check.passed for check in checks)
    print(f"{len(checks) - failed} of {len(checks)} checks pass")


if __name__ == "__main__":
    main()
