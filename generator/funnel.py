"""External applicants and the stage funnel on each requisition.

Volume: applicants per opening average ``mean_per_opening_company`` across the
company, scaled by job function (Gem's department Application -> Hire rates:
fewer hires per applicant means more applicants) and by audience (Open
postings get ``open_to_restricted_ratio`` times Restricted's), with lognormal
spread and a cap.

Stages: Applied -> Recruiter screen -> Hiring manager review -> Interview ->
Offer -> Accepted. The first pass (application review) is derived per
requisition so that expected external hires are ``screen_pool_slack`` times
the openings to fill externally (recruiters screen in more of a thin pool);
later passes are Gem's. Requisitions still short after that source more
applicants at the same pass rates (top-ups, arriving evenly across the
window). Offers go to offer-eligible candidates in random order until each
requisition's external openings are filled; only if top-ups run out are the
next-furthest candidates offered (``was_offer_eligible`` marks who got there on
the calibrated pass rates).

Internal candidates and internal fills are added by the monthly simulation,
which knows who is employed at the time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from generator.config import GeneratorConfig

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

# Furthest stage reached, in order.
STAGE_APPLIED = 0
STAGE_RECRUITER_SCREEN = 1
STAGE_HIRING_MANAGER_REVIEW = 2
STAGE_INTERVIEW = 3
STAGE_OFFER = 4
STAGE_NAMES: tuple[str, ...] = (
    "Applied",
    "Recruiter screen",
    "Hiring manager review",
    "Interview",
    "Offer",
)

OUTCOME_HIRED = "Hired"
OUTCOME_DECLINED = "Offer declined"
OUTCOME_REJECTED = "Rejected"
OUTCOME_WITHDREW = "Withdrew"
OUTCOME_NOT_SELECTED = "Not selected"
OUTCOME_IN_PROCESS = "In process"

# Top-up rounds for short requisitions; a floor on the per-applicant hire chance keeps
# a single round from drawing an unbounded number of applicants.
MAX_TOP_UP_ROUNDS = 10
MIN_HIRE_CHANCE = 0.002

# Durations: application -> screen, screen -> HM review, HM review -> interviews done,
# interviews done -> offer, offer -> accepted (config.stage_days.external_split keys).
SEGMENT_KEYS: tuple[str, ...] = (
    "application_to_recruiter_screen",
    "recruiter_screen_to_hiring_manager_review",
    "hiring_manager_review_to_interviews_done",
    "interviews_to_offer",
    "offer_to_accepted",
)


def assign_fill_types(
    rng: np.random.Generator, openings: pd.DataFrame, config: GeneratorConfig
) -> pd.Series:
    """'internal', 'external' or None (not filled) for each opening."""
    share = (
        openings["posting_audience"]
        .map(config.internal_candidates.share_of_hires_by_audience)
        .to_numpy(dtype=np.float64)
    )
    internal = rng.random(len(openings)) < share
    fill_type = np.where(internal, "internal", "external").astype(object)
    fill_type[~openings["will_fill"].to_numpy(dtype=bool)] = None
    return pd.Series(fill_type, index=openings.index, name="fill_type")


def mean_applicants_per_opening(requisitions: pd.DataFrame, config: GeneratorConfig) -> pd.Series:
    """Expected external applicants per opening for each requisition."""
    applicants = config.applicants
    relative = requisitions["job_function"].map(applicants.relative_volume_by_job_function())
    audience = np.where(
        requisitions["posting_audience"].eq("Open"), applicants.open_to_restricted_ratio, 1.0
    )
    weight = relative.to_numpy(dtype=np.float64) * audience
    openings = requisitions["openings_to_fill"].to_numpy(dtype=np.float64)
    scale = applicants.mean_per_opening_company * openings.sum() / (weight * openings).sum()
    return pd.Series(scale * weight, index=requisitions.index)


def draw_applicant_counts(
    rng: np.random.Generator, requisitions: pd.DataFrame, config: GeneratorConfig
) -> pd.Series:
    """External applicants per requisition: lognormal around the mean, capped per opening."""
    sigma = config.applicants.lognormal_sigma
    openings = requisitions["openings_to_fill"].to_numpy(dtype=np.float64)
    expected = mean_applicants_per_opening(requisitions, config).to_numpy() * openings
    spread = np.exp(rng.normal(0.0, sigma, len(expected)) - sigma**2 / 2.0)
    cap = config.applicants.max_per_opening * openings
    counts = rng.poisson(np.minimum(expected * spread, cap))
    return pd.Series(np.maximum(counts, 1).astype(np.int64), index=requisitions.index)


def _lognormal(rng: np.random.Generator, means: FloatArray, sigma: float) -> FloatArray:
    """Lognormal draws with the given means."""
    return means * np.exp(rng.normal(0.0, sigma, len(means)) - sigma**2 / 2.0)


@dataclass(frozen=True)
class FunnelResult:
    applications: pd.DataFrame
    """One row per external application: source, stages reached, dates and outcome."""
    screen_pass_by_job_function: dict[str, float]
    """Derived application -> recruiter screen pass rate (before multipliers)."""
    unfilled_external_openings: int
    """External openings left unfilled because the pool ran out (should be ~0)."""


def run_external_funnel(
    rng: np.random.Generator,
    requisitions: pd.DataFrame,
    openings: pd.DataFrame,
    config: GeneratorConfig,
) -> FunnelResult:
    """Generate external applications and walk them through the stages.

    ``openings`` must carry ``fill_type`` (see ``assign_fill_types``).
    """
    funnel = config.funnel_external
    requisitions = requisitions.reset_index(drop=True)
    external_needed: IntArray = (
        openings[openings["fill_type"].eq("external")]
        .groupby("usajobs_control_number")
        .size()
        .reindex(requisitions["usajobs_control_number"], fill_value=0)
        .to_numpy()
        .astype(np.int64)
    )

    # --- first pool, and the first pass derived from it ---
    counts = draw_applicant_counts(rng, requisitions, config).to_numpy(dtype=np.int64)
    requisition_of = np.repeat(np.arange(len(requisitions)), counts)
    pool = _draw_attributes(rng, requisition_of, requisitions, config)
    later_passes = funnel.screen_to_interview * funnel.interview_to_offer
    requisition_rate, function_rate = _derive_first_pass_rates(
        requisition_of, pool, external_needed, requisitions, funnel.screen_pool_slack, later_passes
    )
    stages = _draw_stages(rng, requisition_of, pool, requisition_rate, config)
    is_top_up = np.zeros(len(requisition_of), dtype=bool)

    # --- top-ups: short requisitions source more applicants at the same pass rates ---
    for _ in range(MAX_TOP_UP_ROUNDS):
        secured = np.bincount(
            requisition_of[
                stages["offer_eligible"].astype(np.bool_) & stages["accepts"].astype(np.bool_)
            ],
            minlength=len(requisitions),
        )
        short = np.maximum(external_needed - secured, 0)
        if not short.any():
            break
        hire_chance = np.bincount(
            requisition_of,
            weights=stages["first_pass"].astype(np.float64)
            * later_passes
            * pool["accept_probability"].astype(np.float64),
            minlength=len(requisitions),
        ) / np.maximum(np.bincount(requisition_of, minlength=len(requisitions)), 1)
        extra = np.where(
            short > 0, np.ceil(short / np.maximum(hire_chance, MIN_HIRE_CHANCE)), 0
        ).astype(np.int64)
        new_of = np.repeat(np.arange(len(requisitions)), extra)
        new_pool = _draw_attributes(rng, new_of, requisitions, config)
        new_stages = _draw_stages(rng, new_of, new_pool, requisition_rate, config)
        requisition_of = np.concatenate([requisition_of, new_of])
        pool = {key: np.concatenate([pool[key], new_pool[key]]) for key in pool}
        stages = {key: np.concatenate([stages[key], new_stages[key]]) for key in stages}
        is_top_up = np.concatenate([is_top_up, np.ones(len(new_of), dtype=bool)])

    total = len(requisition_of)
    job_function = requisitions["job_function"].to_numpy()[requisition_of]
    source = pool["source"]
    is_cleared: BoolArray = pool["is_cleared"].astype(np.bool_)
    first_pass: FloatArray = stages["first_pass"].astype(np.float64)
    reached_screen: BoolArray = stages["reached_screen"].astype(np.bool_)
    reached_review: BoolArray = stages["reached_review"].astype(np.bool_)
    reached_interview: BoolArray = stages["reached_interview"].astype(np.bool_)
    offer_eligible: BoolArray = stages["offer_eligible"].astype(np.bool_)
    accepts: BoolArray = stages["accepts"].astype(np.bool_)
    screen_pass = {
        function: float(first_pass[job_function == function].mean())
        for function in function_rate
        if (job_function == function).any()
    }

    # --- offers: per requisition, eligible first; screened-in candidates only as a last resort ---
    priority = np.select(
        [offer_eligible, reached_interview, reached_review, reached_screen], [0, 1, 2, 3], 4
    )
    order = np.lexsort((rng.random(total), priority, requisition_of))
    sorted_requisition = requisition_of[order]
    sorted_accepts = accepts[order]
    group_start = np.r_[0, np.flatnonzero(np.diff(sorted_requisition)) + 1]
    group_index = np.repeat(np.arange(len(group_start)), np.diff(np.r_[group_start, total]))
    cumulative = np.cumsum(sorted_accepts)
    offset = np.r_[0, cumulative][group_start][group_index]
    accepted_before = cumulative - sorted_accepts - offset  # acceptances earlier in the group
    offered_sorted = accepted_before < external_needed[sorted_requisition]
    offered = np.zeros(total, dtype=bool)
    offered[order] = offered_sorted
    hired = offered & accepts

    hires_per_requisition = np.bincount(requisition_of[hired], minlength=len(requisitions))
    unfilled = int(np.maximum(external_needed - hires_per_requisition, 0).sum())

    furthest = np.select(
        [offered, reached_interview, reached_review, reached_screen],
        [STAGE_OFFER, STAGE_INTERVIEW, STAGE_HIRING_MANAGER_REVIEW, STAGE_RECRUITER_SCREEN],
        STAGE_APPLIED,
    )

    # --- dates ---
    open_date = requisitions["position_open_date"].to_numpy(dtype="datetime64[D]")[requisition_of]
    window_days = np.maximum(requisitions["days_open"].to_numpy(dtype=np.int64), 1)[requisition_of]
    staged_requisitions = set(
        openings.loc[openings["is_staged_approval"], "usajobs_control_number"]
    )
    is_staged = (
        requisitions["usajobs_control_number"].isin(staged_requisitions).to_numpy()[requisition_of]
    )
    # Staged postings and top-up applicants arrive evenly across the window.
    arrival_fraction = np.where(
        is_staged | is_top_up, rng.random(total), rng.beta(1.0, funnel.arrival_beta_b, total)
    )
    application_date = open_date + np.floor(arrival_fraction * window_days).astype("timedelta64[D]")

    totals = np.array(
        [config.stage_days.total_by_job_function[str(f)] for f in job_function], dtype=np.float64
    )
    sigma = config.stage_days.lognormal_sigma
    segments = np.vstack(
        [
            _lognormal(rng, totals * config.stage_days.external_split[key], sigma)
            for key in SEGMENT_KEYS
        ]
    )
    pe4_unit = requisitions["business_unit_code"].to_numpy()[requisition_of] == (
        config.planted_effects.pe4_business_unit
    )
    hiring_manager_share = funnel.hiring_manager_review_share
    review_days = segments[2] * hiring_manager_share
    review_days[pe4_unit] *= config.planted_effects.pe4_multiplier
    interview_days = segments[2] * (1.0 - hiring_manager_share)
    day_steps = np.vstack(
        [segments[0], segments[1], review_days, interview_days, segments[3], segments[4]]
    )
    elapsed = np.cumsum(np.maximum(np.round(day_steps), 1.0).astype(np.int64), axis=0)
    stage_dates = application_date + elapsed.astype("timedelta64[D]")
    # Rows: screen, HM review, interview, interviews done, offer, accepted/declined.
    recruiter_screen_date = stage_dates[0]
    review_date = stage_dates[1]
    interview_date = stage_dates[2]
    interviews_done_date = stage_dates[3]
    offer_date = stage_dates[4]
    decision_date = stage_dates[5]

    # --- outcomes ---
    exit_dates = np.select(
        [
            furthest == STAGE_APPLIED,
            furthest == STAGE_RECRUITER_SCREEN,
            furthest == STAGE_HIRING_MANAGER_REVIEW,
            furthest == STAGE_INTERVIEW,
        ],
        [recruiter_screen_date, review_date, interview_date, interviews_done_date],
        decision_date,
    )
    withdrew = rng.random(total) < funnel.withdrawal_share_of_stage_exits
    outcome = np.where(withdrew, OUTCOME_WITHDREW, OUTCOME_REJECTED).astype(object)
    outcome[offer_eligible & ~offered] = OUTCOME_NOT_SELECTED
    outcome[offered] = OUTCOME_DECLINED
    outcome[hired] = OUTCOME_HIRED
    window_end = np.datetime64(config.window.end, "D")
    outcome[exit_dates > window_end] = OUTCOME_IN_PROCESS

    applications = pd.DataFrame(
        {
            "usajobs_control_number": requisitions["usajobs_control_number"].to_numpy()[
                requisition_of
            ],
            "candidate_type": "external",
            "source": source,
            "is_cleared": is_cleared,
            "furthest_stage": np.asarray(STAGE_NAMES, dtype=object)[furthest],
            "outcome": outcome,
            "application_date": application_date,
            "recruiter_screen_date": np.where(
                furthest >= 1, recruiter_screen_date, np.datetime64("NaT", "ns")
            ),
            "hiring_manager_review_date": np.where(
                furthest >= 2, review_date, np.datetime64("NaT", "ns")
            ),
            "interview_date": np.where(furthest >= 3, interview_date, np.datetime64("NaT", "ns")),
            "offer_date": np.where(offered, offer_date, np.datetime64("NaT", "ns")),
            "outcome_date": exit_dates,
            "was_offer_eligible": offer_eligible,
        }
    )
    return FunnelResult(
        applications=applications,
        screen_pass_by_job_function=screen_pass,
        unfilled_external_openings=unfilled,
    )


def _draw_attributes(
    rng: np.random.Generator,
    requisition_of: IntArray,
    requisitions: pd.DataFrame,
    config: GeneratorConfig,
) -> dict[str, npt.NDArray[np.generic]]:
    """Source, clearance, first-screen multiplier and offer-accept probability per application."""
    funnel = config.funnel_external
    total = len(requisition_of)
    job_function = requisitions["job_function"].to_numpy()[requisition_of]
    audience = requisitions["posting_audience"].to_numpy()[requisition_of]
    clearance_process = requisitions["clearance_process"].to_numpy(dtype=object)[requisition_of]

    sources = list(config.applicants.source_shares)
    source_probabilities = np.array([config.applicants.source_shares[s] for s in sources])
    source = np.asarray(sources, dtype=object)[
        rng.choice(len(sources), size=total, p=source_probabilities)
    ]

    cleared_share = np.zeros(total)
    for process, by_audience in config.clearance.applicants_already_cleared.items():
        for audience_name, share in by_audience.items():
            cleared_share[(clearance_process == process) & (audience == audience_name)] = share
    needs_clearance = pd.notna(clearance_process)
    is_cleared = np.where(needs_clearance, rng.random(total) < cleared_share, True)

    multiplier = np.ones(total)
    for source_name, value in config.applicants.first_screen_multiplier_by_source.items():
        multiplier[source == source_name] = value
    multiplier[needs_clearance & is_cleared] *= funnel.cleared_first_screen_multiplier

    accept_probability = np.array([funnel.offer_accept(str(f)) for f in job_function])
    accept_probability[source == "referral"] += config.planted_effects.pe3_offer_accept_bonus
    return {
        "source": source,
        "is_cleared": is_cleared,
        "multiplier": multiplier,
        "accept_probability": np.minimum(accept_probability, 1.0),
    }


def _derive_first_pass_rates(
    requisition_of: IntArray,
    pool: dict[str, npt.NDArray[np.generic]],
    external_needed: IntArray,
    requisitions: pd.DataFrame,
    slack: float,
    later_passes: float,
) -> tuple[FloatArray, dict[str, float]]:
    """First-pass rate per requisition (before multipliers) so expected hires = slack x need.

    Recruiters screen in more of a thin pool and fewer of a deep one. Requisitions with
    nothing to fill externally use their job function's rate.
    """
    weights = (
        pool["multiplier"].astype(np.float64)
        * later_passes
        * pool["accept_probability"].astype(np.float64)
    )
    unit = np.bincount(requisition_of, weights=weights, minlength=len(requisitions))
    needed = external_needed.astype(np.float64)
    safe_unit = np.where(unit > 0, unit, 1.0)
    requisition_rate = np.where(unit > 0, slack * needed / safe_unit, 0.0)
    requisition_function = requisitions["job_function"].to_numpy()
    function_rate: dict[str, float] = {}
    for function in np.unique(requisition_function):
        in_function = (requisition_function == function) & (external_needed > 0)
        function_unit = float(unit[in_function].sum())
        function_rate[str(function)] = (
            float(needed[in_function].sum()) / function_unit if function_unit else 0.0
        )
    fallback = np.array([function_rate[str(f)] for f in requisition_function])
    return np.where(external_needed > 0, requisition_rate, fallback), function_rate


def _draw_stages(
    rng: np.random.Generator,
    requisition_of: IntArray,
    pool: dict[str, npt.NDArray[np.generic]],
    requisition_rate: FloatArray,
    config: GeneratorConfig,
) -> dict[str, npt.NDArray[np.generic]]:
    """Stages reached, offer eligibility and whether each candidate would accept an offer."""
    funnel = config.funnel_external
    total = len(requisition_of)
    first_pass = np.minimum(
        requisition_rate[requisition_of] * pool["multiplier"].astype(np.float64), 1.0
    )
    draws = rng.random((4, total))
    reached_screen = draws[0] < first_pass
    reached_review = reached_screen & (draws[1] < funnel.recruiter_screen_pass)
    reached_interview = reached_review & (draws[2] < funnel.hiring_manager_review_pass)
    offer_eligible = reached_interview & (draws[3] < funnel.interview_to_offer)
    accepts = rng.random(total) < pool["accept_probability"].astype(np.float64)
    return {
        "first_pass": first_pass,
        "reached_screen": reached_screen,
        "reached_review": reached_review,
        "reached_interview": reached_interview,
        "offer_eligible": offer_eligible,
        "accepts": accepts,
    }
