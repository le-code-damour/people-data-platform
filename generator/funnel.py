"""External applicants and the stage funnel on each requisition.

Volume: applicants per opening average ``mean_per_opening_company`` across the
company, scaled by job function (Gem's department Application -> Hire rates:
fewer hires per applicant means more applicants) and by audience (Open
postings get ``open_to_restricted_ratio`` times Restricted's), with lognormal
spread and a cap. The first pool is scaled down so that the total, including
top-ups, still averages ``mean_per_opening_company``.

Stages: Applied -> Recruiter screen -> Hiring manager review -> Interview ->
Offer -> Accepted. The first pass (application review) is derived per
requisition so that expected external hires equal the openings to fill
externally (recruiters screen in more of a thin pool); later passes are the
configured ones. Source and clearance advantages multiply the chance of being
hired: they apply at application review, and whatever the 100% cap there cuts
off carries over to the recruiter screen. Requisitions still short source more
applicants at the same pass rates (top-ups, arriving evenly across the window).

Offers go to offer-eligible candidates in the order they reach the offer point
until the requisition's external openings are filled. When the last opening
fills, the pipeline closes: candidates still in progress end as "Position
filled". Postings that make no hire close at the point they would have made
their first offer ("Position closed"); postings still open when the data ends
leave their candidates "In process". Only if top-ups run out are candidates who
were not offer-eligible offered (``was_offer_eligible``).

Internal candidates and internal fills are added by the monthly simulation,
which knows who is employed at the time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from generator.config import WITHDRAWAL_EXIT_STAGES, GeneratorConfig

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
OUTCOME_POSITION_FILLED = "Position filled"
OUTCOME_POSITION_CLOSED = "Position closed"
OUTCOME_IN_PROCESS = "In process"
OUTCOMES: tuple[str, ...] = (
    OUTCOME_HIRED,
    OUTCOME_DECLINED,
    OUTCOME_REJECTED,
    OUTCOME_WITHDREW,
    OUTCOME_NOT_SELECTED,
    OUTCOME_POSITION_FILLED,
    OUTCOME_POSITION_CLOSED,
    OUTCOME_IN_PROCESS,
)

# Top-up rounds for short requisitions; a floor on the per-applicant hire chance keeps
# a single round from drawing an unbounded number of applicants.
MAX_TOP_UP_ROUNDS = 10
MIN_HIRE_CHANCE = 0.002
# Dry runs used to scale the first pool so the total lands on the target.
POOL_CALIBRATION_ROUNDS = 3
# Day number meaning "no cutoff".
NO_CUTOFF = np.iinfo(np.int64).max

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
    rng: np.random.Generator,
    requisitions: pd.DataFrame,
    config: GeneratorConfig,
    scale: float = 1.0,
) -> pd.Series:
    """External applicants per requisition: lognormal around the mean, capped per opening."""
    sigma = config.applicants.lognormal_sigma
    openings = requisitions["openings_to_fill"].to_numpy(dtype=np.float64)
    expected = mean_applicants_per_opening(requisitions, config).to_numpy() * openings * scale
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
    """Average application -> recruiter screen pass rate, after multipliers."""
    external_hires: int
    """Accepted offers, including those decided after the data ends."""
    unfilled_external_openings: int
    """External openings left unfilled because the pool ran out (should be ~0)."""
    pool_scale: float
    """Scale applied to the first pool so the total, with top-ups, hits the target."""


@dataclass(frozen=True)
class _Pool:
    requisition_of: IntArray
    attributes: dict[str, npt.NDArray[np.generic]]
    stages: dict[str, npt.NDArray[np.generic]]
    is_top_up: BoolArray


def run_external_funnel(
    rng: np.random.Generator,
    requisitions: pd.DataFrame,
    openings: pd.DataFrame,
    config: GeneratorConfig,
) -> FunnelResult:
    """Generate external applications and walk them through the stages.

    ``openings`` must carry ``fill_type`` (see ``assign_fill_types``).
    """
    requisitions = requisitions.reset_index(drop=True)
    control_numbers = requisitions["usajobs_control_number"]
    by_requisition = openings.groupby("usajobs_control_number")
    external_needed = _count_per_requisition(
        openings["fill_type"].eq("external"), openings, control_numbers
    )
    internal_fills = _count_per_requisition(
        openings["fill_type"].eq("internal"), openings, control_numbers
    )
    in_process_requisition = (
        by_requisition["is_in_process_at_end"].any().reindex(control_numbers, fill_value=False)
    ).to_numpy(dtype=bool)
    staged_requisition = (
        by_requisition["is_staged_approval"].any().reindex(control_numbers, fill_value=False)
    ).to_numpy(dtype=bool)

    # --- scale the first pool so the total, with top-ups, averages the target ---
    target = config.applicants.mean_per_opening_company * float(
        requisitions["openings_to_fill"].sum()
    )
    calibration_seed = int(rng.integers(2**62))
    pool_scale = 1.0
    for _ in range(POOL_CALIBRATION_ROUNDS):
        trial = _build_pool(
            np.random.default_rng(calibration_seed),
            requisitions,
            external_needed,
            config,
            pool_scale,
        )
        pool_scale *= target / len(trial.requisition_of)
    pool = _build_pool(rng, requisitions, external_needed, config, pool_scale)

    requisition_of = pool.requisition_of
    total = len(requisition_of)
    job_function = requisitions["job_function"].to_numpy()[requisition_of]
    first_pass = pool.stages["first_pass"].astype(np.float64)
    reached_screen = pool.stages["reached_screen"].astype(np.bool_)
    reached_review = pool.stages["reached_review"].astype(np.bool_)
    reached_interview = pool.stages["reached_interview"].astype(np.bool_)
    offer_eligible = pool.stages["offer_eligible"].astype(np.bool_)
    accepts = pool.stages["accepts"].astype(np.bool_)
    screen_pass = {
        str(function): float(first_pass[job_function == function].mean())
        for function in np.unique(job_function)
    }
    days = _draw_stage_days(
        rng, requisition_of, pool.is_top_up, staged_requisition, requisitions, config
    )

    # --- offers: in order of reaching the offer point; non-eligible only as a last resort ---
    priority = np.select(
        [offer_eligible, reached_interview, reached_review, reached_screen], [0, 1, 2, 3], 4
    )
    order = np.lexsort((rng.random(total), days["offer"], priority, requisition_of))
    sorted_requisition = requisition_of[order]
    sorted_accepts = accepts[order]
    group_start = np.r_[0, np.flatnonzero(np.diff(sorted_requisition)) + 1]
    group_index = np.repeat(np.arange(len(group_start)), np.diff(np.r_[group_start, total]))
    cumulative = np.cumsum(sorted_accepts)
    offset = np.r_[0, cumulative][group_start][group_index]
    accepted_before = cumulative - sorted_accepts - offset  # acceptances earlier in the group
    offered = np.zeros(total, dtype=bool)
    offered[order] = accepted_before < external_needed[sorted_requisition]
    hired = offered & accepts

    hires_per_requisition = np.bincount(requisition_of[hired], minlength=len(requisitions))
    unfilled = int(np.maximum(external_needed - hires_per_requisition, 0).sum())

    # --- where each candidate would leave on their own ---
    furthest = np.select(
        [offered, reached_interview, reached_review, reached_screen],
        [STAGE_OFFER, STAGE_INTERVIEW, STAGE_HIRING_MANAGER_REVIEW, STAGE_RECRUITER_SCREEN],
        STAGE_APPLIED,
    ).astype(np.int64)
    not_selected = offer_eligible & ~offered
    exit_day = np.select(
        [
            offered,
            not_selected,
            furthest == STAGE_APPLIED,
            furthest == STAGE_RECRUITER_SCREEN,
            furthest == STAGE_HIRING_MANAGER_REVIEW,
        ],
        [days["decision"], days["offer"], days["screen"], days["review"], days["interview"]],
        days["interviews_done"],
    )

    # --- pipeline close-out: when the last opening fills, or when a no-hire posting closes ---
    filled = (external_needed > 0) & (hires_per_requisition == external_needed)
    fill_day = np.full(len(requisitions), NO_CUTOFF, dtype=np.int64)
    last_decision = np.full(len(requisitions), np.iinfo(np.int64).min, dtype=np.int64)
    np.maximum.at(last_decision, requisition_of[hired], days["decision"][hired])
    fill_day[filled] = last_decision[filled]
    closes_without_hire = (external_needed == 0) & (internal_fills == 0) & ~in_process_requisition
    first_offer_point = np.full(len(requisitions), NO_CUTOFF, dtype=np.int64)
    np.minimum.at(first_offer_point, requisition_of[offer_eligible], days["offer"][offer_eligible])
    close_day = np.where(closes_without_hire, first_offer_point, NO_CUTOFF)

    application_close_out = np.minimum(fill_day, close_day)[requisition_of]
    on_closing_posting = closes_without_hire[requisition_of]
    closed_out = ~offered & (
        (exit_day > application_close_out) | (on_closing_posting & offer_eligible)
    )

    # --- outcomes ---
    exit_stage = np.minimum(furthest, STAGE_INTERVIEW)
    withdrawal_share = np.array(
        [config.funnel_external.withdrawal_share_by_exit_stage[s] for s in WITHDRAWAL_EXIT_STAGES]
    )[exit_stage]
    withdrew = rng.random(total) < withdrawal_share
    outcome = np.where(withdrew, OUTCOME_WITHDREW, OUTCOME_REJECTED).astype(object)
    outcome[not_selected] = OUTCOME_NOT_SELECTED
    outcome[offered] = OUTCOME_DECLINED
    outcome[hired] = OUTCOME_HIRED
    outcome_day = exit_day.copy()

    outcome[closed_out] = np.where(
        on_closing_posting[closed_out], OUTCOME_POSITION_CLOSED, OUTCOME_POSITION_FILLED
    )
    outcome_day[closed_out] = np.maximum(
        application_close_out[closed_out], days["applied"][closed_out] + 1
    )
    furthest[closed_out] = np.minimum(
        furthest[closed_out], _stage_entered_by(days, application_close_out)[closed_out]
    )

    # --- the data ends: anything decided later is still in process ---
    window_end = int(np.datetime64(config.window.end, "D").astype(np.int64))
    in_process = (outcome_day > window_end) | (
        in_process_requisition[requisition_of] & offer_eligible
    )
    outcome[in_process] = OUTCOME_IN_PROCESS
    furthest[in_process] = np.minimum(
        furthest[in_process],
        _stage_entered_by(days, np.full(total, window_end, dtype=np.int64), offered)[in_process],
    )

    keep = days["applied"] <= window_end  # applications after the data ends are not observed
    applications = pd.DataFrame(
        {
            "usajobs_control_number": control_numbers.to_numpy()[requisition_of],
            "candidate_type": "external",
            "source": pool.attributes["source"],
            "is_cleared": pool.attributes["is_cleared"].astype(np.bool_),
            "furthest_stage": np.asarray(STAGE_NAMES, dtype=object)[furthest],
            "outcome": outcome,
            "application_date": _dates(days["applied"]),
            "recruiter_screen_date": _dates(days["screen"], furthest >= STAGE_RECRUITER_SCREEN),
            "hiring_manager_review_date": _dates(
                days["review"], furthest >= STAGE_HIRING_MANAGER_REVIEW
            ),
            "interview_date": _dates(days["interview"], furthest >= STAGE_INTERVIEW),
            "offer_date": _dates(days["offer"], furthest >= STAGE_OFFER),
            "outcome_date": _dates(outcome_day, ~in_process),
            "was_offer_eligible": offer_eligible,
        }
    )[keep].reset_index(drop=True)
    return FunnelResult(
        applications=applications,
        screen_pass_by_job_function=screen_pass,
        external_hires=int(hired.sum()),
        unfilled_external_openings=unfilled,
        pool_scale=pool_scale,
    )


def _count_per_requisition(
    mask: pd.Series, openings: pd.DataFrame, control_numbers: pd.Series
) -> IntArray:
    """Openings matching ``mask`` on each requisition, in requisition order."""
    counts = (
        openings[mask.to_numpy(dtype=bool)]
        .groupby("usajobs_control_number")
        .size()
        .reindex(control_numbers, fill_value=0)
    )
    return counts.to_numpy().astype(np.int64)


def _dates(day_numbers: IntArray, shown: BoolArray | None = None) -> npt.NDArray[np.datetime64]:
    """Day numbers as datetime64[ns], NaT where not shown."""
    dates = day_numbers.astype("datetime64[D]").astype("datetime64[ns]")
    if shown is None:
        return dates
    return np.where(shown, dates, np.datetime64("NaT", "ns"))


def _stage_entered_by(
    days: dict[str, IntArray], cutoff: IntArray, offered: BoolArray | None = None
) -> IntArray:
    """Furthest stage each candidate had entered by the cutoff day."""
    entered = (
        (days["screen"] <= cutoff).astype(np.int64)
        + (days["review"] <= cutoff)
        + (days["interview"] <= cutoff)
    )
    if offered is not None:
        entered = entered + (offered & (days["offer"] <= cutoff))
    return entered.astype(np.int64)


def _build_pool(
    rng: np.random.Generator,
    requisitions: pd.DataFrame,
    external_needed: IntArray,
    config: GeneratorConfig,
    scale: float,
) -> _Pool:
    """First pool, first-pass rates derived from it, then top-ups for short requisitions."""
    funnel = config.funnel_external
    counts = draw_applicant_counts(rng, requisitions, config, scale).to_numpy(dtype=np.int64)
    requisition_of = np.repeat(np.arange(len(requisitions)), counts)
    attributes = _draw_attributes(rng, requisition_of, requisitions, config)
    later_passes = funnel.screen_to_interview * funnel.interview_to_offer
    requisition_rate = _derive_first_pass_rates(
        requisition_of, attributes, external_needed, requisitions, later_passes
    )
    stages = _draw_stages(rng, requisition_of, attributes, requisition_rate, config)
    is_top_up = np.zeros(len(requisition_of), dtype=bool)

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
            weights=stages["hire_chance"].astype(np.float64),
            minlength=len(requisitions),
        ) / np.maximum(np.bincount(requisition_of, minlength=len(requisitions)), 1)
        extra = np.where(
            short > 0, np.ceil(short / np.maximum(hire_chance, MIN_HIRE_CHANCE)), 0
        ).astype(np.int64)
        new_of = np.repeat(np.arange(len(requisitions)), extra)
        new_attributes = _draw_attributes(rng, new_of, requisitions, config)
        new_stages = _draw_stages(rng, new_of, new_attributes, requisition_rate, config)
        requisition_of = np.concatenate([requisition_of, new_of])
        attributes = {k: np.concatenate([attributes[k], new_attributes[k]]) for k in attributes}
        stages = {k: np.concatenate([stages[k], new_stages[k]]) for k in stages}
        is_top_up = np.concatenate([is_top_up, np.ones(len(new_of), dtype=bool)])
    return _Pool(requisition_of, attributes, stages, is_top_up)


def _draw_attributes(
    rng: np.random.Generator,
    requisition_of: IntArray,
    requisitions: pd.DataFrame,
    config: GeneratorConfig,
) -> dict[str, npt.NDArray[np.generic]]:
    """Source, clearance, hire multiplier and offer-accept probability per application."""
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

    accept_probability = (
        pd.Series(job_function)
        .map(funnel.offer_accept_by_job_function)
        .fillna(funnel.offer_accept_default)
        .to_numpy(dtype=np.float64, copy=True)
    )
    accept_probability[source == "referral"] += config.planted_effects.pe3_offer_accept_bonus
    return {
        "source": source,
        "is_cleared": is_cleared,
        "multiplier": multiplier,
        "accept_probability": np.minimum(accept_probability, 1.0),
    }


def _derive_first_pass_rates(
    requisition_of: IntArray,
    attributes: dict[str, npt.NDArray[np.generic]],
    external_needed: IntArray,
    requisitions: pd.DataFrame,
    later_passes: float,
) -> FloatArray:
    """First-pass rate per requisition (before multipliers) so expected hires = need.

    Recruiters screen in more of a thin pool and fewer of a deep one. Requisitions with
    nothing to fill externally use their job function's rate.
    """
    weights = (
        attributes["multiplier"].astype(np.float64)
        * later_passes
        * attributes["accept_probability"].astype(np.float64)
    )
    unit = np.bincount(requisition_of, weights=weights, minlength=len(requisitions))
    needed = external_needed.astype(np.float64)
    safe_unit = np.where(unit > 0, unit, 1.0)
    requisition_rate = np.where(unit > 0, needed / safe_unit, 0.0)
    requisition_function = requisitions["job_function"].to_numpy()
    function_rate: dict[str, float] = {}
    for function in np.unique(requisition_function):
        in_function = (requisition_function == function) & (external_needed > 0)
        function_unit = float(unit[in_function].sum())
        function_rate[str(function)] = (
            float(needed[in_function].sum()) / function_unit if function_unit else 0.0
        )
    fallback = np.array([function_rate[str(f)] for f in requisition_function])
    return np.where(external_needed > 0, requisition_rate, fallback)


def _draw_stages(
    rng: np.random.Generator,
    requisition_of: IntArray,
    attributes: dict[str, npt.NDArray[np.generic]],
    requisition_rate: FloatArray,
    config: GeneratorConfig,
) -> dict[str, npt.NDArray[np.generic]]:
    """Stages reached, offer eligibility and whether each candidate would accept an offer.

    A candidate's multiplier scales their chance of passing application review; the part
    the 100% cap cuts off (beyond what the requisition's own rate loses to the cap)
    carries over to the recruiter screen, then to hiring manager review, so the
    advantage survives thin pools.
    """
    funnel = config.funnel_external
    total = len(requisition_of)
    rate = requisition_rate[requisition_of]
    boosted = rate * attributes["multiplier"].astype(np.float64)
    first_pass = np.minimum(boosted, 1.0)
    carry_over = np.maximum(boosted, 1.0) / np.maximum(rate, 1.0)
    recruiter_pass = np.minimum(funnel.recruiter_screen_pass * carry_over, 1.0)
    review_carry_over = funnel.recruiter_screen_pass * carry_over / recruiter_pass
    review_pass = np.minimum(funnel.hiring_manager_review_pass * review_carry_over, 1.0)
    accept_probability = attributes["accept_probability"].astype(np.float64)

    draws = rng.random((4, total))
    reached_screen = draws[0] < first_pass
    reached_review = reached_screen & (draws[1] < recruiter_pass)
    reached_interview = reached_review & (draws[2] < review_pass)
    offer_eligible = reached_interview & (draws[3] < funnel.interview_to_offer)
    accepts = rng.random(total) < accept_probability
    hire_chance = (
        first_pass * recruiter_pass * review_pass * funnel.interview_to_offer * accept_probability
    )
    return {
        "first_pass": first_pass,
        "reached_screen": reached_screen,
        "reached_review": reached_review,
        "reached_interview": reached_interview,
        "offer_eligible": offer_eligible,
        "accepts": accepts,
        "hire_chance": hire_chance,
    }


def _draw_stage_days(
    rng: np.random.Generator,
    requisition_of: IntArray,
    is_top_up: BoolArray,
    staged_requisition: BoolArray,
    requisitions: pd.DataFrame,
    config: GeneratorConfig,
) -> dict[str, IntArray]:
    """Day numbers (days since 1970-01-01) for entering each stage, as if it were reached."""
    funnel = config.funnel_external
    total = len(requisition_of)
    open_day = (
        requisitions["position_open_date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
    )[requisition_of]
    window_days = np.maximum(requisitions["days_open"].to_numpy(dtype=np.int64), 1)[requisition_of]
    # Staged postings and top-up applicants arrive evenly across the window.
    even = staged_requisition[requisition_of] | is_top_up
    arrival_fraction = np.where(
        even, rng.random(total), rng.beta(1.0, funnel.arrival_beta_b, total)
    )
    applied = open_day + np.floor(arrival_fraction * window_days).astype(np.int64)

    job_function = pd.Series(requisitions["job_function"].to_numpy()[requisition_of])
    totals: FloatArray = (
        job_function.map(config.stage_days.total_by_job_function).to_numpy().astype(np.float64)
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
    review_days = segments[2] * funnel.hiring_manager_review_share
    review_days[pe4_unit] *= config.planted_effects.pe4_multiplier
    interview_days = segments[2] * (1.0 - funnel.hiring_manager_review_share)
    steps = np.vstack(
        [segments[0], segments[1], review_days, interview_days, segments[3], segments[4]]
    )
    elapsed = np.cumsum(np.maximum(np.round(steps), 1.0).astype(np.int64), axis=0)
    stage_days = applied + elapsed
    return {
        "applied": applied,
        "screen": stage_days[0],
        "review": stage_days[1],
        "interview": stage_days[2],
        "interviews_done": stage_days[3],
        "offer": stage_days[4],
        "decision": stage_days[5],
    }
