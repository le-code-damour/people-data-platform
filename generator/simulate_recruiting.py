"""Run the recruiting side in order: requisitions, roles, recruiters, applicants, moves, offers.

Badly recorded moves are decided here (ground truth); the ATS extract writer
applies them. Each move's recruiter is whoever held its requisition on the
move date. PE7's recruiters record ``pe7_share_of_badly_recorded_moves`` of the
bad moves overall; the rest are spread over everyone else, keeping each kind's rate
(evergreen and within-posting).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from generator.config import BAD_MOVE_TYPES, GeneratorConfig
from generator.funnel import FunnelResult, assign_fill_types, run_external_funnel
from generator.offers import OffersResult, make_offers
from generator.pay import PayBands, build_pay_bands
from generator.recruiters import RecruiterPlan, first_recruiter_by_requisition, plan_recruiters
from generator.recruiting import assign_evergreen_roles, build_requisitions


@dataclass(frozen=True)
class RecruitingResult:
    requisitions: pd.DataFrame
    """One row per requisition: posting, role, fill type, first recruiter, filled date."""
    recruiters: RecruiterPlan
    funnel: FunnelResult
    moves: pd.DataFrame
    """The funnel's moves with the recruiter who made each and ``bad_move_type`` (null if clean)."""
    offers: OffersResult


def simulate_recruiting(
    rng: np.random.Generator,
    postings: pd.DataFrame,
    config: GeneratorConfig,
    workers: pd.DataFrame | None = None,
    bands: PayBands | None = None,
) -> RecruitingResult:
    """Requisitions, evergreen roles, recruiters, the external funnel, bad-move flags and
    offers (``bands`` defaults to the pay bands fitted on ``postings``)."""
    roles = assign_evergreen_roles(postings, config)
    requisitions = build_requisitions(rng, postings, config)
    requisitions["evergreen_role_id"] = requisitions["usajobs_control_number"].map(
        roles.set_axis(postings["usajobs_control_number"])
    )
    requisitions["fill_type"] = assign_fill_types(rng, requisitions, config)
    plan = plan_recruiters(rng, requisitions, config, workers)
    requisitions = requisitions.merge(
        first_recruiter_by_requisition(plan), on="requisition_id", how="left", validate="1:1"
    )
    funnel = run_external_funnel(rng, postings, requisitions, config)
    requisitions = requisitions.merge(
        funnel.requisition_fills, on="requisition_id", how="left", validate="1:1"
    ).rename(columns={"application_id": "filling_application_id"})
    moves = flag_badly_recorded_moves(rng, funnel.moves, plan, config)
    offers = make_offers(
        rng, funnel.applications, postings, bands or build_pay_bands(postings), config
    )
    return RecruitingResult(
        requisitions=requisitions, recruiters=plan, funnel=funnel, moves=moves, offers=offers
    )


def recruiter_on_date(
    plan: RecruiterPlan, requisition_ids: pd.Series, dates: pd.Series
) -> pd.Series:
    """The recruiter holding each requisition on each date (latest assignment on or before it)."""
    query = pd.DataFrame(
        {"requisition_id": requisition_ids.to_numpy(), "date": dates.to_numpy()}
    ).reset_index(names="row")
    history = plan.assignments.rename(columns={"assigned_date": "date"})
    matched = pd.merge_asof(
        query.sort_values("date"),
        history.sort_values("date"),
        on="date",
        by="requisition_id",
        direction="backward",
    )
    # Moves before the first assignment date (rare: approval later than a move) use the first.
    first = plan.assignments.drop_duplicates("requisition_id").set_index("requisition_id")
    fallback = matched["requisition_id"].map(first["recruiter_id"])
    recruiter = matched["recruiter_id"].fillna(fallback)
    return pd.Series(recruiter.to_numpy(), index=matched["row"].to_numpy()).sort_index()


def flag_badly_recorded_moves(
    rng: np.random.Generator,
    moves: pd.DataFrame,
    plan: RecruiterPlan,
    config: GeneratorConfig,
) -> pd.DataFrame:
    """Add ``recruiter_id``, ``is_pe7_recruiter`` and ``bad_move_type`` to each move."""
    issues = config.injected_issues
    flagged = moves.reset_index(drop=True).copy()
    flagged["recruiter_id"] = recruiter_on_date(
        plan, flagged["from_requisition_id"], flagged["move_date"]
    ).to_numpy()
    is_pe7 = plan.recruiters.set_index("recruiter_id")["is_pe7"]
    flagged["is_pe7_recruiter"] = flagged["recruiter_id"].map(is_pe7).fillna(False).astype(bool)

    evergreen = flagged["is_evergreen_role"].to_numpy(dtype=bool)
    pe7 = flagged["is_pe7_recruiter"].to_numpy(dtype=bool)
    kinds = [
        (evergreen, issues.badly_recorded_moves_evergreen),
        (~evergreen, issues.badly_recorded_moves_within_posting),
    ]
    chance = np.zeros(len(flagged))
    for (in_kind, rate), (pe7_rate, other_rate) in zip(
        kinds, _bad_move_rates(kinds, pe7, config), strict=True
    ):
        chance[in_kind & pe7] = pe7_rate
        chance[in_kind & ~pe7] = other_rate
    bad = rng.random(len(flagged)) < chance

    split = issues.badly_recorded_move_split
    types = np.asarray(BAD_MOVE_TYPES, dtype=object)[
        rng.choice(len(BAD_MOVE_TYPES), size=len(flagged), p=[split[t] for t in BAD_MOVE_TYPES])
    ]
    types[~bad] = None
    flagged["bad_move_type"] = types
    return flagged


def _bad_move_rates(
    kinds: list[tuple[npt.NDArray[np.bool_], float]],
    pe7: npt.NDArray[np.bool_],
    config: GeneratorConfig,
) -> list[tuple[float, float]]:
    """(PE7 rate, everyone else's rate) per kind of move.

    Each kind keeps its own overall rate. PE7's share applies to all bad moves together:
    their rate in each kind is k x that kind's rate (capped at 1), with k chosen so they
    record the target share; if they hold few moves of one kind (e.g. few evergreen
    roles), the other kind makes up the difference. A kind's rate is never exceeded, so
    if PE7 hold too few moves overall, their share falls short (the self-check shows it).
    """
    share = config.planted_effects.pe7_share_of_badly_recorded_moves
    totals = [(int(in_kind.sum()), int((in_kind & pe7).sum()), rate) for in_kind, rate in kinds]
    target = share * sum(rate * total for total, _, rate in totals)

    def pe7_rate(multiplier: float, total: int, pe7_moves: int, rate: float) -> float:
        # Never more bad moves than the kind's own rate allows.
        return min(1.0, multiplier * rate, rate * total / pe7_moves) if pe7_moves else 0.0

    def pe7_bad(multiplier: float) -> float:
        return sum(pe7_rate(multiplier, *kind) * kind[1] for kind in totals)

    low, high = 0.0, 1.0
    while pe7_bad(high) < target and high < 1e6:  # stops at the cap if the target is out of reach
        high *= 2
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if pe7_bad(middle) < target else (low, middle)
    rates = []
    for total, pe7_moves, rate in totals:
        their_rate = pe7_rate(high, total, pe7_moves, rate)
        others = total - pe7_moves
        other_rate = (rate * total - their_rate * pe7_moves) / others if others else 0.0
        rates.append((their_rate, float(np.clip(other_rate, 0.0, 1.0))))
    return rates
