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

from collections.abc import Callable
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

# Top-up rounds for short postings; a floor on the per-applicant hire chance keeps
# a single round from drawing an unbounded number of applicants.
MAX_TOP_UP_ROUNDS = 10
MIN_HIRE_CHANCE = 0.002
# Dry runs used to scale the first pool so the total lands on the target.
POOL_CALIBRATION_ROUNDS = 3
# Passes to settle which applications arrive while a requisition is open (usually 2-4).
MAX_APPROVAL_PASSES = 20
# Rounds of late re-applications for roles left short by dropped applications.
MAX_RESCUE_ROUNDS = 10
# How far the realized pool may drift from the target before one more rescale.
POOL_TOLERANCE = 0.01
# Redraws of the pool, each scaled by the realized shortfall, to land on the target.
MAX_POOL_CORRECTIONS = 3
# Day number meaning "no cutoff".
NO_CUTOFF = np.iinfo(np.int64).max

# Rows of the stage-step matrix PE7 changes, and their config.planted_effects keys.
PE7_STEP_ROWS: dict[int, str] = {
    0: "application_to_recruiter_screen",
    1: "recruiter_screen_to_hiring_manager_review",
    3: "interview_scheduling",
    4: "interviews_to_offer",
}
# Why an application moved: its requisition filled, or the role was reposted.
MOVE_FILLED = "Requisition filled"
MOVE_REPOSTED = "Role reposted"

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


def mean_applicants_per_opening(postings: pd.DataFrame, config: GeneratorConfig) -> pd.Series:
    """Expected external applicants per opening for each requisition."""
    applicants = config.applicants
    relative = postings["job_function"].map(applicants.relative_volume_by_job_function())
    audience = np.where(
        postings["posting_audience"].eq("Open"), applicants.open_to_restricted_ratio, 1.0
    )
    weight = relative.to_numpy(dtype=np.float64) * audience
    openings = postings["openings_to_fill"].to_numpy(dtype=np.float64)
    scale = applicants.mean_per_opening_company * openings.sum() / (weight * openings).sum()
    return pd.Series(scale * weight, index=postings.index)


def draw_applicant_counts(
    rng: np.random.Generator,
    postings: pd.DataFrame,
    config: GeneratorConfig,
    scale: float = 1.0,
) -> pd.Series:
    """External applicants per requisition: lognormal around the mean, capped per opening."""
    sigma = config.applicants.lognormal_sigma
    openings = postings["openings_to_fill"].to_numpy(dtype=np.float64)
    expected = mean_applicants_per_opening(postings, config).to_numpy() * openings * scale
    spread = np.exp(rng.normal(0.0, sigma, len(expected)) - sigma**2 / 2.0)
    cap = config.applicants.max_per_opening * openings
    counts = rng.poisson(np.minimum(expected * spread, cap))
    return pd.Series(np.maximum(counts, 1).astype(np.int64), index=postings.index)


def _lognormal(rng: np.random.Generator, means: FloatArray, sigma: float) -> FloatArray:
    """Lognormal draws with the given means."""
    return means * np.exp(rng.normal(0.0, sigma, len(means)) - sigma**2 / 2.0)


@dataclass(frozen=True)
class FunnelResult:
    applications: pd.DataFrame
    """One row per external application: posting, current requisition, stages, dates, outcome."""
    moves: pd.DataFrame
    """One row per move of an application between requisitions of the same role."""
    requisition_fills: pd.DataFrame
    """One row per requisition filled by an external hire within the data window."""
    screen_pass_by_job_function: dict[str, float]
    """Average application -> recruiter screen pass rate, after multipliers."""
    external_hires: int
    """Accepted offers, including those decided after the data ends."""
    unfilled_external_openings: int
    """External requisitions left unfilled because the pool ran out (should be ~0)."""
    pool_scale: float
    """Scale applied to the first pool so the total, with top-ups, hits the target."""
    dropped_no_open_requisition: int = 0
    """Drawn applicants who could not apply: the role had no approved requisition open."""


@dataclass(frozen=True)
class _Pool:
    posting_of: IntArray
    attributes: dict[str, npt.NDArray[np.generic]]
    stages: dict[str, npt.NDArray[np.generic]]
    is_top_up: BoolArray


def application_id(number: int) -> str:
    """Application key, e.g. A00001234."""
    return f"A{number:08d}"


def run_external_funnel(
    rng: np.random.Generator,
    postings: pd.DataFrame,
    requisitions: pd.DataFrame,
    config: GeneratorConfig,
) -> FunnelResult:
    """Generate external applications and walk them through the stages.

    ``requisitions`` must carry ``fill_type`` (see ``assign_fill_types``),
    ``evergreen_role_id`` (null for ordinary postings) and ``is_pe7_recruiter``.
    """
    postings = postings.reset_index(drop=True)
    control_numbers = postings["usajobs_control_number"]
    by_posting = requisitions.groupby("usajobs_control_number")
    external_needed = _count_per_posting(
        requisitions["fill_type"].eq("external"), requisitions, control_numbers
    )
    internal_fills = _count_per_posting(
        requisitions["fill_type"].eq("internal"), requisitions, control_numbers
    )
    in_process_posting = (
        by_posting["is_in_process_at_end"].any().reindex(control_numbers, fill_value=False)
    ).to_numpy(dtype=bool)
    staged_posting = (
        by_posting["is_staged_approval"].any().reindex(control_numbers, fill_value=False)
    ).to_numpy(dtype=bool)
    pe7_posting = (
        by_posting["is_pe7_recruiter"].any().reindex(control_numbers, fill_value=False)
    ).to_numpy(dtype=bool)

    # Roles: an evergreen role groups its postings; every other posting is its own role.
    role_key = (
        by_posting["evergreen_role_id"]
        .first()
        .reindex(control_numbers)
        .fillna(control_numbers.astype(str).set_axis(control_numbers))
    )
    role_of_posting, role_names = pd.factorize(role_key.to_numpy())
    role_of_posting = role_of_posting.astype(np.int64)
    roles = len(role_names)
    is_evergreen_role = pd.Series(role_names).astype(str).str.startswith("EG-").to_numpy()
    needed_by_role: IntArray = np.bincount(
        role_of_posting, weights=external_needed, minlength=roles
    ).astype(np.int64)
    internal_by_role = np.bincount(role_of_posting, weights=internal_fills, minlength=roles)
    in_process_role = np.bincount(role_of_posting, weights=in_process_posting, minlength=roles) > 0

    # --- scale the first pool so the total, with top-ups, averages the target ---
    target = config.applicants.mean_per_opening_company * float(postings["openings_to_fill"].sum())
    calibration_seed = int(rng.integers(2**62))

    def calibrated_scale(pool_target: float) -> float:
        """Scale whose dry-run pool (fixed seed) lands on ``pool_target`` applicants."""
        scale = 1.0
        for _ in range(POOL_CALIBRATION_ROUNDS):
            trial = _build_pool(
                np.random.default_rng(calibration_seed), postings, external_needed, config, scale
            )
            scale *= pool_target / len(trial.posting_of)
        return scale

    pool_scale = calibrated_scale(target)

    # --- applications exist only while the role has an approved requisition still open ---
    context = _RoleContext(
        role_of_posting=role_of_posting,
        roles=roles,
        needed_by_role=needed_by_role,
        internal_by_role=internal_by_role,
        in_process_role=in_process_role,
        in_process_posting=in_process_posting,
        requisitions=requisitions,
        control_numbers=control_numbers,
        posting_close_day=postings["position_close_date"]
        .to_numpy(dtype="datetime64[D]")
        .astype(np.int64),
        window_end=int(np.datetime64(config.window.end, "D").astype(np.int64)),
    )
    days_args = (staged_posting, pe7_posting, postings, config)
    pool, full_days, tiebreak, withdraw_draw = _draw_pool(
        rng, postings, external_needed, config, pool_scale, days_args
    )
    settled, present = _settle_with_approvals(
        rng, pool, full_days, tiebreak, withdraw_draw, context, config
    )
    # Applicants who could not apply are lost: draw a larger pool so those who can still
    # average the target (corrections scale by the realized shortfall).
    for _ in range(MAX_POOL_CORRECTIONS):
        if abs(int(present.sum()) / target - 1.0) <= POOL_TOLERANCE:
            break
        pool_scale *= target / max(int(present.sum()), 1)
        pool, full_days, tiebreak, withdraw_draw = _draw_pool(
            rng, postings, external_needed, config, pool_scale, days_args
        )
        settled, present = _settle_with_approvals(
            rng, pool, full_days, tiebreak, withdraw_draw, context, config
        )
    dropped_no_open_requisition = int((~present).sum())

    present_index = np.flatnonzero(present)
    posting_of = pool.posting_of[present_index]
    total = len(posting_of)
    role_of = role_of_posting[posting_of]
    days = settled.days
    sequence = settled.sequence
    furthest, outcome, outcome_day = settled.furthest, settled.outcome, settled.outcome_day
    in_process, hired, hire_index = settled.in_process, settled.hired, settled.hire_index
    slot_of, offer_slot = settled.slot_of, settled.offer_slot
    window_end = context.window_end
    job_function = postings["job_function"].to_numpy()[posting_of]
    first_pass = pool.stages["first_pass"].astype(np.float64)[present_index]
    offer_eligible = pool.stages["offer_eligible"].astype(np.bool_)[present_index]
    screen_pass = {
        str(function): float(first_pass[job_function == function].mean())
        for function in np.unique(job_function)
    }

    # --- attachment on applying, and moves along the role's requisitions ---
    last_day = np.where(in_process, window_end + 1, outcome_day)
    (
        attached,
        final,
    ) = _attachments(sequence, role_of, days["applied"], last_day, slot_of)

    keep = days["applied"] <= window_end  # applications after the data ends are not observed
    kept = np.flatnonzero(keep)
    numbers = np.full(total, -1, dtype=np.int64)
    numbers[kept] = np.arange(1, len(kept) + 1)
    ids = np.array([application_id(int(n)) for n in numbers[kept]], dtype=object)
    id_of = np.empty(total, dtype=object)
    id_of[kept] = ids

    evergreen_role_of = np.asarray(role_names, dtype=object)[role_of]
    evergreen_role_of[~is_evergreen_role[role_of]] = None
    attributes = {key: values[present_index] for key, values in pool.attributes.items()}
    applications = pd.DataFrame(
        {
            "application_id": ids,
            "usajobs_control_number": control_numbers.to_numpy()[posting_of][kept],
            "requisition_id": sequence.requisition_id[final][kept],
            "evergreen_role_id": evergreen_role_of[kept],
            "candidate_type": "external",
            "source": attributes["source"][kept],
            "is_cleared": attributes["is_cleared"].astype(np.bool_)[kept],
            "holds_secret_only": attributes["holds_secret_only"].astype(np.bool_)[kept],
            "furthest_stage": np.asarray(STAGE_NAMES, dtype=object)[furthest][kept],
            "outcome": outcome[kept],
            "application_date": _dates(days["applied"])[kept],
            "recruiter_screen_date": _dates(days["screen"], furthest >= STAGE_RECRUITER_SCREEN)[
                kept
            ],
            "hiring_manager_review_date": _dates(
                days["review"], furthest >= STAGE_HIRING_MANAGER_REVIEW
            )[kept],
            "interview_date": _dates(days["interview"], furthest >= STAGE_INTERVIEW)[kept],
            "offer_date": _dates(days["offer"], furthest >= STAGE_OFFER)[kept],
            "offer_requisition_id": _offer_requisition_ids(
                sequence, offer_slot, furthest >= STAGE_OFFER
            )[kept],
            "outcome_date": _dates(outcome_day, ~in_process)[kept],
            "was_offer_eligible": offer_eligible[kept],
        }
    )

    move_application = np.repeat(np.arange(total), final - attached)
    move_from = np.concatenate(
        [np.arange(a, f) for a, f in zip(attached, final, strict=True) if f > a]
        or [np.zeros(0, dtype=np.int64)]
    ).astype(np.int64)
    observed = keep[move_application]
    move_application, move_from = move_application[observed], move_from[observed]
    from_posting = sequence.control_number[move_from]
    to_posting = sequence.control_number[move_from + 1]
    moves = pd.DataFrame(
        {
            "application_id": id_of[move_application],
            "from_requisition_id": sequence.requisition_id[move_from],
            "to_requisition_id": sequence.requisition_id[move_from + 1],
            "move_date": _dates(_move_days(sequence)[move_from]),
            "reason": np.where(from_posting == to_posting, MOVE_FILLED, MOVE_REPOSTED),
            "is_evergreen_role": is_evergreen_role[role_of[move_application]],
        }
    )

    filled_in_window = hire_index[days["decision"][hire_index] <= window_end]
    filled_in_window = filled_in_window[keep[filled_in_window]]
    requisition_fills = pd.DataFrame(
        {
            "requisition_id": sequence.requisition_id[slot_of[filled_in_window]],
            "application_id": id_of[filled_in_window],
            "filled_date": _dates(days["decision"][filled_in_window]),
        }
    )
    return FunnelResult(
        applications=applications,
        moves=moves,
        requisition_fills=requisition_fills,
        screen_pass_by_job_function=screen_pass,
        external_hires=int(hired.sum()),
        unfilled_external_openings=settled.unfilled,
        pool_scale=pool_scale,
        dropped_no_open_requisition=dropped_no_open_requisition,
    )


def _draw_pool(
    rng: np.random.Generator,
    postings: pd.DataFrame,
    external_needed: IntArray,
    config: GeneratorConfig,
    pool_scale: float,
    days_args: tuple[BoolArray, BoolArray, pd.DataFrame, GeneratorConfig],
) -> tuple[_Pool, dict[str, IntArray], FloatArray, FloatArray]:
    """The applicant pool, its stage days and the random draws the settling passes reuse."""
    pool = _build_pool(rng, postings, external_needed, config, pool_scale)
    staged_posting, pe7_posting, days_postings, days_config = days_args
    full_days = _draw_stage_days(
        rng,
        pool.posting_of,
        pool.is_top_up,
        staged_posting,
        pe7_posting,
        days_postings,
        days_config,
    )
    return pool, full_days, rng.random(len(pool.posting_of)), rng.random(len(pool.posting_of))


def _settle_with_approvals(
    rng: np.random.Generator,
    pool: _Pool,
    full_days: dict[str, IntArray],
    tiebreak: FloatArray,
    withdraw_draw: FloatArray,
    context: _RoleContext,
    config: GeneratorConfig,
) -> tuple[_Settled, BoolArray]:
    """Settle offers and fills keeping only applications made while a requisition was open.

    Fills depend on who applies, so this repeats: drop applications that arrived when the
    role had nothing open (a staged approval gap, after its last fill, or after a no-hire
    role closed), recompute, and stop when none remain. If dropping leaves a role short,
    some of its dropped candidates apply again while a requisition is open (late
    applicants, like top-ups) and the passes repeat.
    """
    present = np.ones(len(pool.posting_of), dtype=bool)
    for _ in range(MAX_RESCUE_ROUNDS):
        for _ in range(MAX_APPROVAL_PASSES):
            index = np.flatnonzero(present)
            settled = _settle(
                pool.posting_of[index],
                {key: values[index] for key, values in pool.stages.items()},
                {key: values[index].copy() for key, values in full_days.items()},
                tiebreak[index],
                withdraw_draw[index],
                context,
                config,
            )
            if not settled.arrived_with_nothing_open.any():
                break
            present[index[settled.arrived_with_nothing_open]] = False
        else:
            raise RuntimeError("applications still arrive with no approved requisition open")
        if settled.unfilled == 0:
            return settled, present
        rescued = _reapply_for_short_roles(rng, settled, present, pool, full_days, context)
        if not len(rescued):
            return settled, present
        present[rescued] = True
    return settled, present


def _reapply_for_short_roles(
    rng: np.random.Generator,
    settled: _Settled,
    present: BoolArray,
    pool: _Pool,
    full_days: dict[str, IntArray],
    context: _RoleContext,
) -> IntArray:
    """Dropped would-be hires on short roles apply again while a requisition is open.

    Each arrives between the opening of the role's first unfilled requisition (its
    approval, or the previous fill) and that posting's close; their stage days move with
    them. ``full_days`` is updated in place. Returns their pool positions.
    """
    short = context.needed_by_role - settled.hires_by_role
    role_of = context.role_of_posting[pool.posting_of]
    would_hire = pool.stages["offer_eligible"].astype(np.bool_) & pool.stages["accepts"].astype(
        np.bool_
    )
    sequence = settled.sequence
    posting_index = pd.Series(
        np.arange(len(context.control_numbers)), index=context.control_numbers.to_numpy()
    )
    chosen: list[int] = []
    for role in np.flatnonzero(short > 0):
        candidates = np.flatnonzero(~present & would_hire & (role_of == role))
        if not len(candidates):
            continue
        slots = np.arange(sequence.start[role], sequence.start[role] + sequence.length[role])
        unfilled = slots[sequence.fill_day[slots] == NO_CUTOFF]
        if not len(unfilled):
            continue
        slot = int(unfilled[0])
        previous_fill = int(sequence.fill_day[slot - 1]) if slot > sequence.start[role] else 0
        opens = max(int(sequence.approved_day[slot]), previous_fill)
        closes = int(context.posting_close_day[posting_index[int(sequence.control_number[slot])]])
        closes = max(closes, opens + 1)
        picked = candidates[: int(short[role])]
        new_day = rng.integers(opens, closes, len(picked))
        shift = new_day - full_days["applied"][picked]
        for values in full_days.values():
            values[picked] += shift
        chosen.extend(int(i) for i in picked)
    return np.array(chosen, dtype=np.int64)


@dataclass(frozen=True)
class _RoleContext:
    """Role-level facts the settling passes share."""

    role_of_posting: IntArray
    roles: int
    needed_by_role: IntArray
    internal_by_role: FloatArray
    in_process_role: BoolArray
    in_process_posting: BoolArray
    requisitions: pd.DataFrame
    control_numbers: pd.Series
    posting_close_day: IntArray
    window_end: int


@dataclass(frozen=True)
class _Settled:
    """Offers, fills and outcomes for one set of applications."""

    days: dict[str, IntArray]
    sequence: _RoleSequences
    hired: BoolArray
    hire_index: IntArray
    slot_of: IntArray
    offer_slot: IntArray
    furthest: IntArray
    outcome: npt.NDArray[np.object_]
    outcome_day: IntArray
    in_process: BoolArray
    unfilled: int
    hires_by_role: IntArray
    arrived_with_nothing_open: BoolArray


def _settle(
    posting_of: IntArray,
    stages: dict[str, npt.NDArray[np.generic]],
    days: dict[str, IntArray],
    tiebreak: FloatArray,
    withdraw_draw: FloatArray,
    context: _RoleContext,
    config: GeneratorConfig,
) -> _Settled:
    """Offers per role, fills, close-out and outcomes (``days`` is shifted in place)."""
    role_of = context.role_of_posting[posting_of]
    roles, needed_by_role = context.roles, context.needed_by_role
    total = len(posting_of)
    reached_screen = stages["reached_screen"].astype(np.bool_)
    reached_review = stages["reached_review"].astype(np.bool_)
    reached_interview = stages["reached_interview"].astype(np.bool_)
    offer_eligible = stages["offer_eligible"].astype(np.bool_)
    accepts = stages["accepts"].astype(np.bool_)

    # --- offers per role: in order of reaching the offer point; non-eligible as a last resort ---
    priority = np.select(
        [offer_eligible, reached_interview, reached_review, reached_screen], [0, 1, 2, 3], 4
    )
    order = np.lexsort((tiebreak, days["offer"], priority, role_of))
    sorted_role = role_of[order]
    sorted_accepts = accepts[order]
    group_start = np.r_[0, np.flatnonzero(np.diff(sorted_role)) + 1]
    group_index = np.repeat(np.arange(len(group_start)), np.diff(np.r_[group_start, total]))
    cumulative = np.cumsum(sorted_accepts)
    offset = np.r_[0, cumulative][group_start][group_index]
    accepted_before = cumulative - sorted_accepts - offset  # acceptances earlier in the role
    offered = np.zeros(total, dtype=bool)
    offered[order] = accepted_before < needed_by_role[sorted_role]
    hired = offered & accepts
    hires_by_role = np.bincount(role_of[hired], minlength=roles)
    unfilled = int(np.maximum(needed_by_role - hires_by_role, 0).sum())

    # --- where each candidate would leave on their own ---
    furthest = np.select(
        [offered, reached_interview, reached_review, reached_screen],
        [STAGE_OFFER, STAGE_INTERVIEW, STAGE_HIRING_MANAGER_REVIEW, STAGE_RECRUITER_SCREEN],
        STAGE_APPLIED,
    ).astype(np.int64)
    not_selected = offer_eligible & ~offered
    exit_stage = np.minimum(furthest, STAGE_INTERVIEW)
    withdrawal_share = np.array(
        [config.funnel_external.withdrawal_share_by_exit_stage[s] for s in WITHDRAWAL_EXIT_STAGES]
    )[exit_stage]
    withdrew = ~offered & ~not_selected & (withdraw_draw < withdrawal_share)
    rejected = ~offered & ~not_selected & ~withdrew

    def exit_days(index: IntArray) -> IntArray:
        """The day each of these candidates leaves on their own, from the current ``days``."""
        stage = exit_stage[index]
        left_at = np.vstack(
            [
                days["screen"][index],
                days["review"][index],
                days["interview"][index],
                days["interviews_done"][index],
            ]
        )
        rejected_at = np.vstack(
            [days[f"rejected_at_{name}"][index] for name in WITHDRAWAL_EXIT_STAGES]
        )
        columns = np.arange(len(index))
        chosen: IntArray = np.select(
            [offered[index], not_selected[index], rejected[index]],
            [days["decision"][index], days["offer"][index], rejected_at[stage, columns]],
            left_at[stage, columns],
        ).astype(np.int64)
        return chosen

    # --- each hire fills the role's next requisition; no offer before it is approved, and
    # candidates wait on hold while the next requisition awaits approval ---
    sequence = _role_sequences(
        context.requisitions, context.control_numbers, context.role_of_posting, needed_by_role
    )
    hire_index = np.flatnonzero(hired)
    hire_index = hire_index[np.lexsort((days["decision"][hire_index], role_of[hire_index]))]
    hire_rank = _rank_within(role_of[hire_index])
    hire_slot = sequence.start[role_of[hire_index]] + hire_rank
    slot_of = np.full(total, -1, dtype=np.int64)
    slot_of[hire_index] = hire_slot
    _fill_with_holds(days, sequence, role_of, hire_index, hire_rank, hire_slot, exit_days)

    # Declined offers are made on the requisition current at the time, and also wait for
    # its approval (fills are settled above, so this moves no fill).
    declined = np.flatnonzero(offered & ~hired)
    offer_slot = np.full(total, -1, dtype=np.int64)
    offer_slot[hire_index] = hire_slot
    offer_slot[declined] = _current_slot(sequence, role_of[declined], days["offer"][declined])
    wait = np.maximum(sequence.approved_day[offer_slot[declined]] - days["offer"][declined], 0)
    days["offer"][declined] += wait
    days["decision"][declined] += wait
    exit_day = exit_days(np.arange(total, dtype=np.int64))

    # --- pipeline close-out: when the role's last requisition fills, or a no-hire role closes ---
    filled_role = (needed_by_role > 0) & (hires_by_role == needed_by_role)
    last_fill = np.full(roles, np.iinfo(np.int64).min, dtype=np.int64)
    np.maximum.at(last_fill, role_of[hired], days["decision"][hired])
    role_fill_day = np.where(filled_role, last_fill, NO_CUTOFF)
    closes_without_hire = (
        (needed_by_role == 0) & (context.internal_by_role == 0) & ~context.in_process_role
    )
    first_offer_point = np.full(roles, NO_CUTOFF, dtype=np.int64)
    np.minimum.at(first_offer_point, role_of[offer_eligible], days["offer"][offer_eligible])
    close_day = np.where(closes_without_hire, first_offer_point, NO_CUTOFF)

    application_close_out = np.minimum(role_fill_day, close_day)[role_of]
    on_closing_role = closes_without_hire[role_of]
    closed_out = ~offered & (
        (exit_day > application_close_out) | (on_closing_role & offer_eligible)
    )

    # --- outcomes ---
    outcome = np.where(withdrew, OUTCOME_WITHDREW, OUTCOME_REJECTED).astype(object)
    outcome[not_selected] = OUTCOME_NOT_SELECTED
    outcome[offered] = OUTCOME_DECLINED
    outcome[hired] = OUTCOME_HIRED
    outcome_day = exit_day.copy()

    outcome[closed_out] = np.where(
        on_closing_role[closed_out], OUTCOME_POSITION_CLOSED, OUTCOME_POSITION_FILLED
    )
    outcome_day[closed_out] = np.maximum(
        application_close_out[closed_out], days["applied"][closed_out] + 1
    )
    furthest[closed_out] = np.minimum(
        furthest[closed_out], _stage_entered_by(days, application_close_out)[closed_out]
    )

    # --- the data ends: anything decided later is still in process ---
    window_end = context.window_end
    in_process = (outcome_day > window_end) | (
        context.in_process_posting[posting_of] & offer_eligible & ~offered
    )
    outcome[in_process] = OUTCOME_IN_PROCESS
    furthest[in_process] = np.minimum(
        furthest[in_process],
        _stage_entered_by(days, np.full(total, window_end, dtype=np.int64), offered)[in_process],
    )

    # --- applications that arrived when the role had no approved requisition open ---
    applied = days["applied"]
    current = _current_slot(sequence, role_of, applied)
    nothing_open = (
        (sequence.approved_day[current] > applied)
        | (sequence.fill_day[current] <= applied)
        | (applied >= close_day[role_of])
    )
    return _Settled(
        days=days,
        sequence=sequence,
        hired=hired,
        hire_index=hire_index,
        slot_of=slot_of,
        offer_slot=offer_slot,
        furthest=furthest,
        outcome=outcome,
        outcome_day=outcome_day,
        in_process=in_process,
        unfilled=unfilled,
        hires_by_role=hires_by_role.astype(np.int64),
        arrived_with_nothing_open=nothing_open,
    )


@dataclass
class _RoleSequences:
    """Each role's requisitions in the order candidates move through them (flat arrays)."""

    start: IntArray  # first slot of each role
    length: IntArray
    requisition_id: npt.NDArray[np.object_]
    control_number: IntArray
    approved_day: IntArray
    fill_day: IntArray  # NO_CUTOFF until filled


def _role_sequences(
    requisitions: pd.DataFrame,
    control_numbers: pd.Series,
    role_of_posting: IntArray,
    needed_by_role: IntArray,
) -> _RoleSequences:
    """Roles that hire externally move through their external requisitions in approval order;
    other roles keep every requisition (candidates stay on the first one)."""
    posting_index = pd.Series(np.arange(len(control_numbers)), index=control_numbers.to_numpy())
    role = role_of_posting[posting_index[requisitions["usajobs_control_number"]].to_numpy()]
    hires_externally = needed_by_role[role] > 0
    in_sequence = ~hires_externally | requisitions["fill_type"].eq("external").to_numpy()
    approved = requisitions["approved_date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
    rows = np.flatnonzero(in_sequence)
    rows = rows[
        np.lexsort((requisitions["requisition_id"].to_numpy()[rows], approved[rows], role[rows]))
    ]
    length = np.bincount(role[rows], minlength=len(needed_by_role)).astype(np.int64)
    start = np.r_[0, np.cumsum(length)[:-1]].astype(np.int64)
    return _RoleSequences(
        start=start,
        length=length,
        requisition_id=requisitions["requisition_id"].to_numpy(dtype=object)[rows],
        control_number=requisitions["usajobs_control_number"].to_numpy(dtype=np.int64)[rows],
        approved_day=approved[rows],
        fill_day=np.full(len(rows), NO_CUTOFF, dtype=np.int64),
    )


def _rank_within(groups: IntArray) -> IntArray:
    """0, 1, 2, ... within each run of equal values (groups must be sorted)."""
    if len(groups) == 0:
        return np.zeros(0, dtype=np.int64)
    run_start = np.r_[0, np.flatnonzero(np.diff(groups)) + 1]
    run_index = np.repeat(run_start, np.diff(np.r_[run_start, len(groups)]))
    ranks: IntArray = (np.arange(len(groups)) - run_index).astype(np.int64)
    return ranks


def _fill_with_holds(
    days: dict[str, IntArray],
    sequence: _RoleSequences,
    role_of: IntArray,
    hire_index: IntArray,
    hire_rank: IntArray,
    hire_slot: IntArray,
    exit_days: Callable[[IntArray], IntArray],
) -> None:
    """Fill each role's requisitions in order, holding candidates through approval gaps.

    The k-th hire of a role fills its k-th requisition: the offer waits for that
    requisition's approval and fill days rise along the sequence. When a requisition
    fills before the next one is approved, everyone still in process on the role is on
    hold until that approval: their stage clock pauses, so every later stage day (and
    their exit) moves by the gap. ``days`` and ``sequence.fill_day`` are set in place.
    """
    if not len(hire_index):
        return
    by_role = np.argsort(role_of, kind="stable")
    sorted_roles = role_of[by_role]
    role_ids = np.arange(len(sequence.length))
    member_start = np.searchsorted(sorted_roles, role_ids, side="left")
    member_end = np.searchsorted(sorted_roles, role_ids, side="right")
    fills_slot = np.full(len(role_of), np.iinfo(np.int64).max, dtype=np.int64)
    fills_slot[hire_index] = hire_rank
    for rank in range(int(hire_rank.max()) + 1):
        at_rank = hire_rank == rank
        hires, slots = hire_index[at_rank], hire_slot[at_rank]
        wait = np.maximum(sequence.approved_day[slots] - days["offer"][hires], 0)
        if rank > 0:
            wait = np.maximum(wait, sequence.fill_day[slots - 1] - days["decision"][hires])
        days["offer"][hires] += wait
        days["decision"][hires] += wait
        sequence.fill_day[slots] = days["decision"][hires]
        roles = role_of[hires]
        has_next = rank + 1 < sequence.length[roles]
        next_slot = np.where(has_next, slots + 1, slots)
        gap = np.where(has_next, sequence.approved_day[next_slot] - sequence.fill_day[slots], 0)
        for role, slot, hold in zip(roles[gap > 0], slots[gap > 0], gap[gap > 0], strict=True):
            members = by_role[member_start[role] : member_end[role]]
            filled = int(sequence.fill_day[slot])
            waiting = members[
                (days["applied"][members] < filled)
                & (fills_slot[members] > rank)
                & (exit_days(members) > filled)
            ]
            for values in days.values():
                later = values[waiting] > filled
                values[waiting[later]] += int(hold)


def _move_days(sequence: _RoleSequences) -> IntArray:
    """The day candidates move off each requisition: its fill, or the next one's approval
    when that comes later (they wait on hold in between). NO_CUTOFF while unfilled."""
    slot_role = np.repeat(np.arange(len(sequence.length)), sequence.length)
    has_next = np.r_[slot_role[1:] == slot_role[:-1], False]
    next_approved = np.r_[sequence.approved_day[1:], NO_CUTOFF]
    move: IntArray = np.where(
        has_next & (sequence.fill_day != NO_CUTOFF),
        np.maximum(sequence.fill_day, next_approved),
        sequence.fill_day,
    ).astype(np.int64)
    return move


def _offer_requisition_ids(
    sequence: _RoleSequences, offer_slot: IntArray, offered: npt.NDArray[np.bool_]
) -> npt.NDArray[np.object_]:
    """The requisition each offer was made on; null for candidates never offered."""
    if (offer_slot[offered] < 0).any():
        raise ValueError("an offered candidate has no offer requisition")
    ids: npt.NDArray[np.object_] = np.full(len(offer_slot), None, dtype=object)
    ids[offered] = np.asarray(sequence.requisition_id, dtype=object)[offer_slot[offered]]
    return ids


def _current_slot(sequence: _RoleSequences, role_of: IntArray, day: IntArray) -> IntArray:
    """The role's first requisition not yet filled on ``day`` (the last one if all are)."""
    scale = 10**6
    slot_role = np.repeat(np.arange(len(sequence.length)), sequence.length)
    keys = slot_role * scale + np.minimum(sequence.fill_day, scale - 1)
    first = sequence.start[role_of]
    last = first + sequence.length[role_of] - 1
    slot = np.searchsorted(keys, role_of * scale + day, side="right")
    clipped: IntArray = np.clip(slot, first, last).astype(np.int64)
    return clipped


def _attachments(
    sequence: _RoleSequences,
    role_of: IntArray,
    applied_day: IntArray,
    last_day: IntArray,
    slot_of_hire: IntArray,
) -> tuple[IntArray, IntArray]:
    """(slot attached to on applying, slot at the end) for every application.

    A candidate attaches to the role's first requisition not yet filled when they apply
    (the last one if all are filled) and moves to the next each time their current one
    fills before they leave: on the fill day, or on the next requisition's approval if
    that comes later (they stay on the filled one, on hold, until then). A hire ends on
    the requisition they fill.
    """
    scale = 10**6
    fill = np.minimum(sequence.fill_day, scale - 1)
    slot_role = np.repeat(np.arange(len(sequence.length)), sequence.length)
    keys = slot_role * scale + fill
    move_keys = slot_role * scale + np.minimum(_move_days(sequence), scale - 1)
    first = sequence.start[role_of]
    last = first + sequence.length[role_of] - 1
    attached = np.searchsorted(keys, role_of * scale + applied_day, side="right")
    attached = np.clip(attached, first, last)
    final = np.searchsorted(
        move_keys, role_of * scale + np.minimum(last_day, scale - 1), side="left"
    )
    final = np.clip(final, attached, last)
    hired = slot_of_hire >= 0
    final[hired] = slot_of_hire[hired]
    attached[hired] = np.minimum(attached[hired], final[hired])
    return attached.astype(np.int64), final.astype(np.int64)


def _count_per_posting(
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
    postings: pd.DataFrame,
    external_needed: IntArray,
    config: GeneratorConfig,
    scale: float,
) -> _Pool:
    """First pool, first-pass rates derived from it, then top-ups for short postings."""
    funnel = config.funnel_external
    counts = draw_applicant_counts(rng, postings, config, scale).to_numpy(dtype=np.int64)
    posting_of = np.repeat(np.arange(len(postings)), counts)
    attributes = _draw_attributes(rng, posting_of, postings, config)
    later_passes = funnel.screen_to_interview * funnel.interview_to_offer
    posting_rate = _derive_first_pass_rates(
        posting_of, attributes, external_needed, postings, later_passes
    )
    stages = _draw_stages(rng, posting_of, attributes, posting_rate, config)
    is_top_up = np.zeros(len(posting_of), dtype=bool)

    for _ in range(MAX_TOP_UP_ROUNDS):
        secured = np.bincount(
            posting_of[
                stages["offer_eligible"].astype(np.bool_) & stages["accepts"].astype(np.bool_)
            ],
            minlength=len(postings),
        )
        short = np.maximum(external_needed - secured, 0)
        if not short.any():
            break
        hire_chance = np.bincount(
            posting_of,
            weights=stages["hire_chance"].astype(np.float64),
            minlength=len(postings),
        ) / np.maximum(np.bincount(posting_of, minlength=len(postings)), 1)
        extra = np.where(
            short > 0, np.ceil(short / np.maximum(hire_chance, MIN_HIRE_CHANCE)), 0
        ).astype(np.int64)
        new_of = np.repeat(np.arange(len(postings)), extra)
        new_attributes = _draw_attributes(rng, new_of, postings, config)
        new_stages = _draw_stages(rng, new_of, new_attributes, posting_rate, config)
        posting_of = np.concatenate([posting_of, new_of])
        attributes = {k: np.concatenate([attributes[k], new_attributes[k]]) for k in attributes}
        stages = {k: np.concatenate([stages[k], new_stages[k]]) for k in stages}
        is_top_up = np.concatenate([is_top_up, np.ones(len(new_of), dtype=bool)])
    return _Pool(posting_of, attributes, stages, is_top_up)


def _draw_attributes(
    rng: np.random.Generator,
    posting_of: IntArray,
    postings: pd.DataFrame,
    config: GeneratorConfig,
) -> dict[str, npt.NDArray[np.generic]]:
    """Source, clearance, hire multiplier and offer-accept probability per application."""
    funnel = config.funnel_external
    total = len(posting_of)
    job_function = postings["job_function"].to_numpy()[posting_of]
    audience = postings["posting_audience"].to_numpy()[posting_of]
    clearance_process = postings["clearance_process"].to_numpy(dtype=object)[posting_of]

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
    # Top Secret roles: some applicants without a Top Secret hold a Secret (an upgrade).
    holds_secret_only = (
        (clearance_process == "Top Secret")
        & ~is_cleared
        & (
            rng.random(total)
            < config.clearance.secret_holders_among_uncleared_top_secret_applicants
        )
    )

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
        "holds_secret_only": holds_secret_only,
        "multiplier": multiplier,
        "accept_probability": np.minimum(accept_probability, 1.0),
    }


def _derive_first_pass_rates(
    posting_of: IntArray,
    attributes: dict[str, npt.NDArray[np.generic]],
    external_needed: IntArray,
    postings: pd.DataFrame,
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
    unit = np.bincount(posting_of, weights=weights, minlength=len(postings))
    needed = external_needed.astype(np.float64)
    safe_unit = np.where(unit > 0, unit, 1.0)
    posting_rate = np.where(unit > 0, needed / safe_unit, 0.0)
    requisition_function = postings["job_function"].to_numpy()
    function_rate: dict[str, float] = {}
    for function in np.unique(requisition_function):
        in_function = (requisition_function == function) & (external_needed > 0)
        function_unit = float(unit[in_function].sum())
        function_rate[str(function)] = (
            float(needed[in_function].sum()) / function_unit if function_unit else 0.0
        )
    fallback = np.array([function_rate[str(f)] for f in requisition_function])
    return np.where(external_needed > 0, posting_rate, fallback)


def _draw_stages(
    rng: np.random.Generator,
    posting_of: IntArray,
    attributes: dict[str, npt.NDArray[np.generic]],
    posting_rate: FloatArray,
    config: GeneratorConfig,
) -> dict[str, npt.NDArray[np.generic]]:
    """Stages reached, offer eligibility and whether each candidate would accept an offer.

    A candidate's multiplier scales their chance of passing application review; the part
    the 100% cap cuts off (beyond what the requisition's own rate loses to the cap)
    carries over to the recruiter screen, then to hiring manager review, so the
    advantage survives thin pools.
    """
    funnel = config.funnel_external
    total = len(posting_of)
    rate = posting_rate[posting_of]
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
    posting_of: IntArray,
    is_top_up: BoolArray,
    staged_posting: BoolArray,
    pe7_posting: BoolArray,
    postings: pd.DataFrame,
    config: GeneratorConfig,
) -> dict[str, IntArray]:
    """Day numbers (days since 1970-01-01) for entering each stage, as if it were reached."""
    funnel = config.funnel_external
    total = len(posting_of)
    open_day = (postings["position_open_date"].to_numpy(dtype="datetime64[D]").astype(np.int64))[
        posting_of
    ]
    window_days = np.maximum(postings["days_open"].to_numpy(dtype=np.int64), 1)[posting_of]
    # Staged postings and top-up applicants arrive evenly across the window.
    even = staged_posting[posting_of] | is_top_up
    arrival_fraction = np.where(
        even, rng.random(total), rng.beta(1.0, funnel.arrival_beta_b, total)
    )
    applied = open_day + np.floor(arrival_fraction * window_days).astype(np.int64)

    job_function = pd.Series(postings["job_function"].to_numpy()[posting_of])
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
    pe4_unit = postings["business_unit_code"].to_numpy()[posting_of] == (
        config.planted_effects.pe4_business_unit
    )
    review_days = segments[2] * funnel.hiring_manager_review_share
    review_days[pe4_unit] *= config.planted_effects.pe4_multiplier
    interview_days = segments[2] * (1.0 - funnel.hiring_manager_review_share)
    # Steps: to screen, to HM review, HM review, interview scheduling, to offer, to accepted.
    base = np.vstack(
        [segments[0], segments[1], review_days, interview_days, segments[3], segments[4]]
    )
    # PE7: prompt early tracking, slack in the middle, normal speed to offers.
    slow = pe7_posting[posting_of]
    multipliers = config.planted_effects.pe7_stage_multipliers
    steps = base.copy()
    for row, segment in PE7_STEP_ROWS.items():
        steps[row, slow] *= multipliers[segment]
    whole = np.maximum(np.round(steps), 1.0).astype(np.int64)
    stage_days = applied + np.cumsum(whole, axis=0)
    entered = np.vstack([applied, stage_days[:3]])  # stage start for each pre-offer exit point
    # Rejections: the step ending in a rejection takes rejection_multiplier x its normal time
    # on PE7's postings (they stay focused on the candidates heading to offers).
    rejection_steps = base[:4].copy()
    rejection_steps[:, slow] *= config.planted_effects.pe7_rejection_multiplier
    rejection_days = np.where(
        slow, entered + np.maximum(np.round(rejection_steps), 1.0).astype(np.int64), stage_days[:4]
    )
    days = {
        "applied": applied,
        "screen": stage_days[0],
        "review": stage_days[1],
        "interview": stage_days[2],
        "interviews_done": stage_days[3],
        "offer": stage_days[4],
        "decision": stage_days[5],
    }
    for index, stage in enumerate(WITHDRAWAL_EXIT_STAGES):
        days[f"rejected_at_{stage}"] = rejection_days[index]
    return days
