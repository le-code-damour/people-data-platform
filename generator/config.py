"""Load and validate ``generator/config.yaml`` into typed, immutable settings.

Every value the generator uses comes from this module. Loading fails with a
message naming the offending key when a value is missing, out of range, or when
shares that must add up to 1 don't.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.yaml")

JOB_FUNCTIONS: tuple[str, ...] = (
    "Business Operations",
    "Data & Analytics",
    "Engineering",
    "Facilities & Trades",
    "Finance",
    "Legal",
    "People",
    "Procurement",
    "Program Management",
    "Science & Research",
    "Security & Safety",
    "Supply Chain",
    "Technology",
)
LEVEL_CODES: tuple[str, ...] = tuple(f"L{number}" for number in range(1, 11))
POSTING_AUDIENCES: tuple[str, ...] = ("Open", "Restricted")
CLEARANCE_PROCESSES: tuple[str, ...] = ("Secret", "Top Secret")
# Ways a move between requisitions can be recorded badly (injected issue).
BAD_MOVE_TYPES: tuple[str, ...] = ("left_behind", "restarted_history", "no_move_event")
# Stages a candidate can leave before an offer (withdrawal shares are set per stage).
# Stage segments PE7's recruiters change (interview scheduling is the non-HM part of
# hiring_manager_review_to_interviews_done).
PE7_SEGMENTS: tuple[str, ...] = (
    "application_to_recruiter_screen",
    "recruiter_screen_to_hiring_manager_review",
    "interview_scheduling",
    "interviews_to_offer",
)
# Recruiting manager vacancy means are keyed by these level bands (L6 and below, L7, L8+).
VACANCY_LEVEL_BANDS: tuple[str, ...] = ("L6", "L7", "L8")
WITHDRAWAL_EXIT_STAGES: tuple[str, ...] = (
    "application_review",
    "recruiter_screen",
    "hiring_manager_review",
    "interview",
)
SHARE_TOLERANCE = 1e-6


class ConfigError(ValueError):
    """Raised when config.yaml is missing a value or holds an invalid one."""


# --- typed readers -----------------------------------------------------------


def _section(parent: Mapping[str, Any], key: str, path: str) -> Mapping[str, Any]:
    value = parent.get(key)
    if not isinstance(value, Mapping):
        raise ConfigError(f"{path}{key}: expected a mapping")
    return value


def _number(parent: Mapping[str, Any], key: str, path: str) -> float:
    value = parent.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{path}{key}: expected a number, got {value!r}")
    return float(value)


def _positive(parent: Mapping[str, Any], key: str, path: str) -> float:
    value = _number(parent, key, path)
    if value <= 0:
        raise ConfigError(f"{path}{key}: must be positive, got {value}")
    return value


def _probability(parent: Mapping[str, Any], key: str, path: str) -> float:
    value = _number(parent, key, path)
    if not 0.0 <= value <= 1.0:
        raise ConfigError(f"{path}{key}: must be between 0 and 1, got {value}")
    return value


def _integer(parent: Mapping[str, Any], key: str, path: str) -> int:
    value = parent.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{path}{key}: expected an integer, got {value!r}")
    return value


def _text(parent: Mapping[str, Any], key: str, path: str) -> str:
    value = parent.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{path}{key}: expected text, got {value!r}")
    return value


def _date(parent: Mapping[str, Any], key: str, path: str) -> date:
    value = parent.get(key)
    if not isinstance(value, date):
        raise ConfigError(f"{path}{key}: expected a date (YYYY-MM-DD), got {value!r}")
    return value


def _month(parent: Mapping[str, Any], key: str, path: str) -> date:
    """Read a YYYY-MM month as the first day of that month."""
    value = _text(parent, key, path)
    try:
        year_text, month_text = value.split("-")
        return date(int(year_text), int(month_text), 1)
    except ValueError as error:
        raise ConfigError(f"{path}{key}: expected YYYY-MM, got {value!r}") from error


def _range(parent: Mapping[str, Any], key: str, path: str) -> tuple[float, float]:
    value = parent.get(key)
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value)
    ):
        raise ConfigError(f"{path}{key}: expected [low, high], got {value!r}")
    low, high = float(value[0]), float(value[1])
    if low > high:
        raise ConfigError(f"{path}{key}: low {low} is above high {high}")
    return low, high


def _text_list(parent: Mapping[str, Any], key: str, path: str) -> tuple[str, ...]:
    value = parent.get(key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ConfigError(f"{path}{key}: expected a list of text, got {value!r}")
    return tuple(value)


def _numbers_by_key(
    parent: Mapping[str, Any],
    key: str,
    path: str,
    *,
    probabilities: bool = False,
) -> dict[str, float]:
    section = _section(parent, key, path)
    reader = _probability if probabilities else _number
    return {str(name): reader(section, name, f"{path}{key}.") for name in section}


def _require_keys(
    values: Mapping[str, Any], expected: tuple[str, ...], path: str, *, exact: bool = True
) -> None:
    missing = sorted(set(expected) - set(values))
    unknown = sorted(set(values) - set(expected))
    if missing:
        raise ConfigError(f"{path}: missing {missing}")
    if exact and unknown:
        raise ConfigError(f"{path}: unknown keys {unknown}")


def _subset_of(
    values: Mapping[str, Any] | tuple[str, ...], allowed: tuple[str, ...], path: str
) -> None:
    unknown = sorted(set(values) - set(allowed))
    if unknown:
        raise ConfigError(f"{path}: unknown keys {unknown}")


def _require_sum_to_one(values: Mapping[str, float], path: str) -> None:
    total = sum(values.values())
    if not math.isclose(total, 1.0, abs_tol=SHARE_TOLERANCE):
        raise ConfigError(f"{path}: shares must add up to 1, got {total:.6f}")


def _normalized(values: Mapping[str, float]) -> dict[str, float]:
    total = sum(values.values())
    return {name: value / total for name, value in values.items()}


# --- settings ----------------------------------------------------------------


@dataclass(frozen=True)
class Window:
    start: date
    end: date
    in_process_after: date


@dataclass(frozen=True)
class StartingTenure:
    median_years_by_age_band: tuple[float, ...]
    """One median per demographics.age_bands entry (BLS Employee Tenure, January 2016)."""
    earliest_start_age: int


@dataclass(frozen=True)
class Company:
    starting_headcount: int
    starting_tenure: StartingTenure


@dataclass(frozen=True)
class Requisitions:
    unknown_outcome_fill_probability: float
    long_open_days: int
    opening_approval_lead_days: tuple[float, float]
    evergreen_repost_window_days: int


@dataclass(frozen=True)
class Recruiters:
    open_requisitions_per_recruiter: float
    level_weights: dict[str, float]
    """Workload weight per level code (every level; 1.0 unless configured)."""
    capacity_range: tuple[float, float]
    max_open_requisitions: int
    non_exempt_desk_minimum_recruiters: float
    recruiter_replacement_lag_days: tuple[int, int]
    recruiting_manager_annual_exit_rate: float
    recruiting_manager_vacancy_days: tuple[int, int]
    recruiting_manager_vacancy_mean_days: dict[str, float]
    recruiting_manager_level_floor_percentile: float

    def vacancy_mean_days(self, level_code: str | None) -> float:
        """Mean vacancy for a recruiting manager at this level.

        Unknown level (only when no starting workforce is given, as in unit tests): L7's.
        """
        number = int(level_code[1:]) if level_code else 7
        band = "L6" if number <= 6 else ("L7" if number == 7 else "L8")
        return self.recruiting_manager_vacancy_mean_days[band]


@dataclass(frozen=True)
class ExemptStatus:
    hourly_salary_type: str
    non_exempt_levels: tuple[str, ...]
    technician_and_clerical_max_level: int
    technician_and_clerical_series: tuple[str, ...]
    student_trainee_series_suffix: str


@dataclass(frozen=True)
class Applicants:
    mean_per_opening_company: float
    open_to_restricted_ratio: float
    hire_rate_by_job_function: dict[str, float]
    lognormal_sigma: float
    max_per_opening: int
    source_shares: dict[str, float]
    """External source channels, renormalized to add up to 1."""
    first_screen_multiplier_by_source: dict[str, float]

    def relative_volume_by_job_function(self) -> dict[str, float]:
        """Applicants per opening relative to the mean (1 / hire rate, before weighting)."""
        return {function: 1.0 / rate for function, rate in self.hire_rate_by_job_function.items()}


@dataclass(frozen=True)
class InternalCandidates:
    share_of_hires_by_audience: dict[str, float]
    hiring_manager_review_pass: float
    interview_to_offer: float
    offer_accept: float


@dataclass(frozen=True)
class FunnelExternal:
    screen_to_interview: float
    interview_to_offer: float
    offer_accept_default: float
    offer_accept_by_job_function: dict[str, float]
    cleared_first_screen_multiplier: float
    recruiter_screen_pass: float
    withdrawal_share_by_exit_stage: dict[str, float]
    arrival_beta_b: float
    hiring_manager_review_share: float

    @property
    def hiring_manager_review_pass(self) -> float:
        """Derived so the two stages together pass Gem's screen_to_interview."""
        return self.screen_to_interview / self.recruiter_screen_pass

    def offer_accept(self, job_function: str) -> float:
        return self.offer_accept_by_job_function.get(job_function, self.offer_accept_default)


@dataclass(frozen=True)
class StageDays:
    total_by_job_function: dict[str, float]
    external_split: dict[str, float]
    internal_total_share: float
    internal_split: dict[str, float]
    lognormal_sigma: float
    internal_notice_days: int
    external_notice_days: tuple[float, float]


@dataclass(frozen=True)
class Clearance:
    applicants_already_cleared: dict[str, dict[str, float]]
    """Process ("Secret", "Top Secret") -> audience -> share of applicants already cleared."""
    external_hire_path: dict[str, dict[str, float]]
    """Process -> path (already_cleared, interim, full_investigation) -> share of external hires."""
    interim_wait_days: tuple[float, float]
    secret_holders_among_uncleared_top_secret_applicants: float
    full_investigation_fastest_90_days: dict[str, dict[int, float]]
    all_cases_scale: dict[str, float]
    full_investigation_sigma: float
    withdraw_during_full_investigation: float
    process_by_clearance: dict[str, str | None]
    """Posted clearance name -> process, or None when no clearance is needed."""

    def full_investigation_mean_days(self, process: str, year: int) -> float:
        """Mean full investigation wait (all cases) for an acceptance in ``year``."""
        by_year = self.full_investigation_fastest_90_days[process]
        nearest = min(by_year, key=lambda known: (abs(known - year), known))
        return by_year[nearest] * self.all_cases_scale[process]


@dataclass(frozen=True)
class CompaRatio:
    mean: float
    sd: float


@dataclass(frozen=True)
class Offers:
    premium_functions: tuple[str, ...]
    discount_functions: tuple[str, ...]
    premium: CompaRatio
    discount: CompaRatio
    other: CompaRatio
    source_adjustment: dict[str, float]
    """Added to the compa-ratio mean by application source (0 when absent)."""
    hours_per_year: float
    start_weekday: int
    """0 = Monday ... 6 = Sunday."""

    def compa_ratio(self, job_function: str) -> CompaRatio:
        """Offer position (offer / range midpoint) for a job function."""
        if job_function in self.premium_functions:
            return self.premium
        if job_function in self.discount_functions:
            return self.discount
        return self.other


@dataclass(frozen=True)
class Reopen:
    runner_up_window_days: int
    runner_up_accept_multiplier: float


@dataclass(frozen=True)
class GradeSpans:
    one_step_lower_share: float
    wider_lowest_share: float


@dataclass(frozen=True)
class Exits:
    annual_rate: float
    split: dict[str, float]
    voluntary_shape_series: Path
    tenure_multiplier: dict[str, float]
    recent_promotion_multiplier: float
    junior_levels_voluntary_multiplier: float
    senior_levels_involuntary_multiplier: float
    manager_effect_range: tuple[float, float]
    other_by_age: dict[str, float]
    involuntary_layoff_share: float


@dataclass(frozen=True)
class Promotions:
    annual_rate_by_level: dict[str, float]
    minimum_months_in_level: int
    pay_increase: tuple[float, float]


@dataclass(frozen=True)
class Pay:
    merit_month: int
    merit_mean: float
    merit_sd: float
    below_midpoint_bonus: float
    merit_no_increase_share: float


@dataclass(frozen=True)
class Rehires:
    share_of_external_hires: float
    new_id_share: float
    voluntary_gap_months: tuple[float, float]


@dataclass(frozen=True)
class Managers:
    span_min: int
    span_max: int
    target_span: int
    split_team_above: int
    split_max_manager_share: float
    vacant_seat_fallback_days: int
    vacant_seat_promote_share: float


@dataclass(frozen=True)
class OccupationGroup:
    """CPS percentages for one occupation group (race shares exclude Hispanic origin)."""

    women: float
    white: float
    black: float
    asian: float
    hispanic: float
    age_counts: tuple[float, ...]


@dataclass(frozen=True)
class Demographics:
    declined_to_state: float
    gender_non_disclosed: float
    name_from_other_gender_list: float
    minimum_age_by_level: dict[str, int]
    occupation_group_by_job_function: dict[str, str]
    occupation_groups: dict[str, OccupationGroup]
    age_bands: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class WorkArrangement:
    shares_by_group: dict[str, dict[str, float]]
    field_functions: tuple[str, ...]
    technical_functions: tuple[str, ...]

    def shares(self, job_function: str) -> dict[str, float]:
        if job_function in self.field_functions:
            return self.shares_by_group["field"]
        if job_function in self.technical_functions:
            return self.shares_by_group["technical"]
        return self.shares_by_group["office"]


@dataclass(frozen=True)
class PlantedEffects:
    pe1_multiplier: float
    pe1_years: tuple[int, int]
    pe1_job_function: str
    pe2_multiplier: float
    pe3_offer_accept_bonus: float
    pe3_first_year_attrition_multiplier: float
    pe4_multiplier: float
    pe4_business_unit: str
    pe5_share: float
    pe5_month: date
    pe5_business_unit: str
    pe6_multiplier: float
    pe6_manager_count: int
    pe7_stage_multipliers: dict[str, float]
    pe7_rejection_multiplier: float
    pe7_evergreen_roles_per_recruiter: tuple[int, int]
    pe7_late_stage_updates: dict[str, float]
    pe7_late_stage_update_days: tuple[int, int]
    pe7_wrong_or_skipped_stages: dict[str, float]
    pe7_share_of_badly_recorded_moves: float
    pe7_recruiters_by_unit: dict[str, int]
    descriptions: dict[str, str]


@dataclass(frozen=True)
class InjectedIssues:
    duplicate_candidate_profiles: float
    backdated_status_changes: float
    out_of_order_or_skipped_stages: float
    missing_candidate_source: float
    ats_stage_rename_date: date
    requisitions_closed_and_reopened: float
    late_or_future_dated_terminations: float
    badly_recorded_moves_evergreen: float
    badly_recorded_moves_within_posting: float
    badly_recorded_move_split: dict[str, float]


@dataclass(frozen=True)
class GeneratorConfig:
    random_seed: int
    window: Window
    company: Company
    requisitions: Requisitions
    recruiters: Recruiters
    exempt_status: ExemptStatus
    applicants: Applicants
    internal_candidates: InternalCandidates
    funnel_external: FunnelExternal
    stage_days: StageDays
    clearance: Clearance
    offers: Offers
    grade_spans: GradeSpans
    reopen: Reopen
    exits: Exits
    promotions: Promotions
    transfer_annual_rate: float
    transfer_split: dict[str, float]
    pay: Pay
    rehires: Rehires
    managers: Managers
    demographics: Demographics
    work_arrangement: WorkArrangement
    planted_effects: PlantedEffects
    injected_issues: InjectedIssues


# --- section parsers -----------------------------------------------------------


def _parse_window(raw: Mapping[str, Any]) -> Window:
    section = _section(raw, "window", "")
    window = Window(
        start=_date(section, "start", "window."),
        end=_date(section, "end", "window."),
        in_process_after=_date(section, "in_process_after", "window."),
    )
    if not window.start < window.in_process_after <= window.end:
        raise ConfigError("window: expected start < in_process_after <= end")
    return window


def _parse_company(raw: Mapping[str, Any], demographics: Demographics) -> Company:
    path = "company."
    section = _section(raw, "company", "")
    tenure = _section(section, "starting_tenure", path)
    tenure_path = f"{path}starting_tenure."
    if tenure.get("distribution") != "exponential":
        raise ConfigError(f"{tenure_path}distribution: only 'exponential' is supported")
    medians = tenure.get("median_years_by_age_band")
    if (
        not isinstance(medians, list)
        or len(medians) != len(demographics.age_bands)
        or not all(
            isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0
            for value in medians
        )
    ):
        raise ConfigError(
            f"{tenure_path}median_years_by_age_band: expected {len(demographics.age_bands)} "
            "positive numbers, one per age band"
        )
    return Company(
        starting_headcount=_integer(section, "starting_headcount", path),
        starting_tenure=StartingTenure(
            median_years_by_age_band=tuple(float(value) for value in medians),
            earliest_start_age=_integer(tenure, "earliest_start_age", tenure_path),
        ),
    )


def _parse_requisitions(raw: Mapping[str, Any]) -> Requisitions:
    path = "requisitions."
    section = _section(raw, "requisitions", "")
    fill = _section(section, "unknown_outcome_fill_probability", path)
    return Requisitions(
        unknown_outcome_fill_probability=_probability(
            fill, "value", f"{path}unknown_outcome_fill_probability."
        ),
        long_open_days=_integer(section, "long_open_days", path),
        opening_approval_lead_days=_range(section, "opening_approval_lead_days", path),
        evergreen_repost_window_days=_integer(section, "evergreen_repost_window_days", path),
    )


def _parse_recruiters(raw: Mapping[str, Any]) -> Recruiters:
    path = "recruiters."
    section = _section(raw, "recruiters", "")
    weights = _numbers_by_key(section, "level_weights", path)
    _subset_of(weights, LEVEL_CODES, f"{path}level_weights")
    if any(value <= 0 for value in weights.values()):
        raise ConfigError(f"{path}level_weights: weights must be positive")
    capacity = _range(section, "capacity_range", path)
    target = _positive(
        _section(section, "open_requisitions_per_recruiter", path),
        "value",
        f"{path}open_requisitions_per_recruiter.",
    )
    ceiling = _integer(section, "max_open_requisitions", path)
    if not capacity[0] <= target <= capacity[1] <= ceiling:
        raise ConfigError(
            f"{path}: expected capacity low <= target <= capacity high <= max_open_requisitions"
        )
    vacancy = _range(section, "recruiting_manager_vacancy_days", path)
    vacancy_means = _numbers_by_key(section, "recruiting_manager_vacancy_mean_days", path)
    _require_keys(vacancy_means, VACANCY_LEVEL_BANDS, f"{path}recruiting_manager_vacancy_mean_days")
    if not all(vacancy[0] < mean < vacancy[1] for mean in vacancy_means.values()):
        raise ConfigError(
            f"{path}recruiting_manager_vacancy_mean_days: means must be inside the range"
        )
    lag = _range(section, "recruiter_replacement_lag_days", path)
    floor_percentile = _number(section, "recruiting_manager_level_floor_percentile", path)
    if not 0 <= floor_percentile <= 100:
        raise ConfigError(f"{path}recruiting_manager_level_floor_percentile: must be 0-100")
    return Recruiters(
        open_requisitions_per_recruiter=target,
        level_weights={level: weights.get(level, 1.0) for level in LEVEL_CODES},
        capacity_range=capacity,
        max_open_requisitions=ceiling,
        non_exempt_desk_minimum_recruiters=_positive(
            section, "non_exempt_desk_minimum_recruiters", path
        ),
        recruiter_replacement_lag_days=(int(lag[0]), int(lag[1])),
        recruiting_manager_annual_exit_rate=_probability(
            section, "recruiting_manager_annual_exit_rate", path
        ),
        recruiting_manager_vacancy_days=(int(vacancy[0]), int(vacancy[1])),
        recruiting_manager_vacancy_mean_days=vacancy_means,
        recruiting_manager_level_floor_percentile=floor_percentile,
    )


def _parse_exempt_status(raw: Mapping[str, Any]) -> ExemptStatus:
    path = "exempt_status."
    section = _section(raw, "exempt_status", "")
    levels = _text_list(section, "non_exempt_levels", path)
    _subset_of(levels, LEVEL_CODES, f"{path}non_exempt_levels")
    max_level = _text(section, "technician_and_clerical_max_level", path)
    _subset_of((max_level,), LEVEL_CODES, f"{path}technician_and_clerical_max_level")
    return ExemptStatus(
        hourly_salary_type=_text(section, "hourly_salary_type", path),
        non_exempt_levels=levels,
        technician_and_clerical_max_level=int(max_level[1:]),
        technician_and_clerical_series=_text_list(section, "technician_and_clerical_series", path),
        student_trainee_series_suffix=_text(section, "student_trainee_series_suffix", path),
    )


def _parse_applicants(raw: Mapping[str, Any]) -> Applicants:
    path = "applicants."
    section = _section(raw, "applicants", "")
    hire_rates = _numbers_by_key(
        _section(section, "gem_department_hire_rate", path),
        "by_job_function",
        f"{path}gem_department_hire_rate.",
        probabilities=True,
    )
    _require_keys(hire_rates, JOB_FUNCTIONS, f"{path}gem_department_hire_rate.by_job_function")
    if min(hire_rates.values()) <= 0:
        raise ConfigError(f"{path}gem_department_hire_rate: rates must be positive")

    source_shares = _numbers_by_key(
        _section(section, "source_mix", path), "shares", f"{path}source_mix.", probabilities=True
    )
    multipliers = _numbers_by_key(
        _section(section, "first_screen_multiplier", path),
        "by_source",
        f"{path}first_screen_multiplier.",
    )
    _subset_of(multipliers, tuple(source_shares), f"{path}first_screen_multiplier.by_source")

    return Applicants(
        mean_per_opening_company=_positive(
            _section(section, "mean_per_opening_company", path),
            "value",
            f"{path}mean_per_opening_company.",
        ),
        open_to_restricted_ratio=_positive(
            _section(section, "open_to_restricted_ratio", path),
            "value",
            f"{path}open_to_restricted_ratio.",
        ),
        hire_rate_by_job_function=hire_rates,
        lognormal_sigma=_positive(section, "lognormal_sigma", path),
        max_per_opening=_integer(section, "max_per_opening", path),
        source_shares=_normalized(source_shares),
        first_screen_multiplier_by_source=multipliers,
    )


def _parse_internal(raw: Mapping[str, Any]) -> InternalCandidates:
    path = "internal_candidates."
    section = _section(raw, "internal_candidates", "")
    share = _section(section, "share_of_hires", path)
    rates = _section(section, "pass_rates", path)
    return InternalCandidates(
        share_of_hires_by_audience={
            "Restricted": _probability(share, "restricted", f"{path}share_of_hires."),
            "Open": _probability(share, "open", f"{path}share_of_hires."),
        },
        hiring_manager_review_pass=_probability(
            rates, "hiring_manager_review", f"{path}pass_rates."
        ),
        interview_to_offer=_probability(rates, "interview_to_offer", f"{path}pass_rates."),
        offer_accept=_probability(rates, "offer_accept", f"{path}pass_rates."),
    )


def _parse_funnel(raw: Mapping[str, Any]) -> FunnelExternal:
    path = "funnel_external."
    section = _section(raw, "funnel_external", "")
    screen_to_interview = _probability(section, "screen_to_interview", path)
    recruiter_screen_pass = _probability(section, "recruiter_screen_pass", path)
    if recruiter_screen_pass < screen_to_interview:
        raise ConfigError(
            f"{path}recruiter_screen_pass: must be at least screen_to_interview, "
            "since hiring manager review passes screen_to_interview / recruiter_screen_pass"
        )
    withdrawal = _numbers_by_key(
        section, "withdrawal_share_by_exit_stage", path, probabilities=True
    )
    if set(withdrawal) != set(WITHDRAWAL_EXIT_STAGES):
        raise ConfigError(
            f"{path}withdrawal_share_by_exit_stage: needs exactly "
            f"{', '.join(WITHDRAWAL_EXIT_STAGES)}"
        )
    by_function = _numbers_by_key(section, "offer_accept_by_job_function", path, probabilities=True)
    _subset_of(by_function, JOB_FUNCTIONS, f"{path}offer_accept_by_job_function")
    return FunnelExternal(
        screen_to_interview=screen_to_interview,
        interview_to_offer=_probability(section, "interview_to_offer", path),
        offer_accept_default=_probability(section, "offer_accept_default", path),
        offer_accept_by_job_function=by_function,
        cleared_first_screen_multiplier=_positive(
            _section(section, "cleared_first_screen_multiplier", path),
            "value",
            f"{path}cleared_first_screen_multiplier.",
        ),
        recruiter_screen_pass=recruiter_screen_pass,
        withdrawal_share_by_exit_stage=withdrawal,
        arrival_beta_b=_positive(section, "arrival_beta_b", path),
        hiring_manager_review_share=_probability(section, "hiring_manager_review_share", path),
    )


def _parse_stage_days(raw: Mapping[str, Any]) -> StageDays:
    path = "stage_days."
    section = _section(raw, "stage_days", "")
    totals = _numbers_by_key(
        _section(section, "total_by_job_function", path), "values", f"{path}total_by_job_function."
    )
    _require_keys(totals, JOB_FUNCTIONS, f"{path}total_by_job_function.values")
    external_split = _numbers_by_key(section, "external_split", path, probabilities=True)
    internal_split = _numbers_by_key(section, "internal_split", path, probabilities=True)
    _require_sum_to_one(external_split, f"{path}external_split")
    _require_sum_to_one(internal_split, f"{path}internal_split")
    notice = _section(section, "notice_days", path)
    return StageDays(
        total_by_job_function=totals,
        external_split=external_split,
        internal_total_share=_probability(section, "internal_total_share", path),
        internal_split=internal_split,
        lognormal_sigma=_positive(section, "lognormal_sigma", path),
        internal_notice_days=_integer(notice, "internal", f"{path}notice_days."),
        external_notice_days=_range(notice, "external", f"{path}notice_days."),
    )


def _parse_clearance(raw: Mapping[str, Any]) -> Clearance:
    path = "clearance."
    section = _section(raw, "clearance", "")

    cleared_section = _section(section, "applicants_already_cleared", path)
    _require_keys(cleared_section, CLEARANCE_PROCESSES, f"{path}applicants_already_cleared")
    already_cleared: dict[str, dict[str, float]] = {}
    for process in CLEARANCE_PROCESSES:
        shares = _numbers_by_key(
            cleared_section, process, f"{path}applicants_already_cleared.", probabilities=True
        )
        _require_keys(shares, POSTING_AUDIENCES, f"{path}applicants_already_cleared.{process}")
        already_cleared[process] = shares

    path_section = _section(section, "external_hire_path", path)
    _require_keys(path_section, CLEARANCE_PROCESSES, f"{path}external_hire_path")
    hire_paths: dict[str, dict[str, float]] = {}
    for process in CLEARANCE_PROCESSES:
        shares = _numbers_by_key(
            path_section, process, f"{path}external_hire_path.", probabilities=True
        )
        _require_keys(
            shares,
            ("already_cleared", "interim", "full_investigation"),
            f"{path}external_hire_path.{process}",
        )
        _require_sum_to_one(shares, f"{path}external_hire_path.{process}")
        hire_paths[process] = shares

    fastest_section = _section(section, "full_investigation_fastest_90_days", path)
    _require_keys(fastest_section, CLEARANCE_PROCESSES, f"{path}full_investigation_fastest_90_days")
    fastest: dict[str, dict[int, float]] = {}
    for process in CLEARANCE_PROCESSES:
        by_year = _numbers_by_key(
            fastest_section, process, f"{path}full_investigation_fastest_90_days."
        )
        if not by_year or any(value <= 0 for value in by_year.values()):
            raise ConfigError(
                f"{path}full_investigation_fastest_90_days.{process}: positive days by year"
            )
        fastest[process] = {int(year): value for year, value in by_year.items()}
    scale = _numbers_by_key(section, "all_cases_scale", path)
    _require_keys(scale, CLEARANCE_PROCESSES, f"{path}all_cases_scale")

    process_section = _section(section, "process_by_clearance", path)
    process_by_clearance: dict[str, str | None] = {}
    for clearance_name in process_section:
        process = _text(process_section, clearance_name, f"{path}process_by_clearance.")
        if process == "none":
            process_by_clearance[str(clearance_name)] = None
        elif process in CLEARANCE_PROCESSES:
            process_by_clearance[str(clearance_name)] = process
        else:
            raise ConfigError(
                f"{path}process_by_clearance.{clearance_name}: expected one of "
                f"{list(CLEARANCE_PROCESSES)} or 'none', got {process!r}"
            )

    return Clearance(
        applicants_already_cleared=already_cleared,
        external_hire_path=hire_paths,
        interim_wait_days=_range(section, "interim_wait_days", path),
        secret_holders_among_uncleared_top_secret_applicants=_probability(
            section, "secret_holders_among_uncleared_top_secret_applicants", path
        ),
        full_investigation_fastest_90_days=fastest,
        all_cases_scale=scale,
        full_investigation_sigma=_positive(section, "full_investigation_sigma", path),
        withdraw_during_full_investigation=_probability(
            section, "withdraw_during_full_investigation", path
        ),
        process_by_clearance=process_by_clearance,
    )


def _parse_offers(raw: Mapping[str, Any]) -> Offers:
    path = "offers."
    section = _section(raw, "offers", "")
    premium = _text_list(section, "premium_functions", path)
    discount = _text_list(section, "discount_functions", path)
    _subset_of(premium + discount, JOB_FUNCTIONS, f"{path}premium/discount_functions")
    if set(premium) & set(discount):
        raise ConfigError(f"{path}: a job function is both premium and discount")
    ratios = _section(section, "compa_ratio", path)

    def ratio(name: str) -> CompaRatio:
        entry = _section(ratios, name, f"{path}compa_ratio.")
        return CompaRatio(
            mean=_positive(entry, "mean", f"{path}compa_ratio.{name}."),
            sd=_positive(entry, "sd", f"{path}compa_ratio.{name}."),
        )

    return Offers(
        premium_functions=premium,
        discount_functions=discount,
        premium=ratio("premium"),
        discount=ratio("discount"),
        other=ratio("other"),
        source_adjustment=_numbers_by_key(section, "source_adjustment", path),
        hours_per_year=_positive(section, "hours_per_year", path),
        start_weekday=_weekday(_text(section, "start_weekday", path), f"{path}start_weekday"),
    )


WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def _weekday(name: str, path: str) -> int:
    if name not in WEEKDAYS:
        raise ConfigError(f"{path}: expected one of {list(WEEKDAYS)}, got {name!r}")
    return WEEKDAYS.index(name)


def _parse_exits(raw: Mapping[str, Any], config_dir: Path) -> Exits:
    path = "exits."
    section = _section(raw, "exits", "")
    split = _numbers_by_key(section, "split", path, probabilities=True)
    _require_keys(split, ("voluntary", "involuntary", "other"), f"{path}split")
    _require_sum_to_one(split, f"{path}split")
    tenure = _numbers_by_key(section, "tenure_multiplier", path)
    _require_keys(
        tenure,
        ("months_0_2", "months_3_11", "years_1_4", "years_5_plus"),
        f"{path}tenure_multiplier",
    )
    other_by_age = _numbers_by_key(section, "other_by_age", path)
    _require_keys(
        other_by_age, ("under_55", "55_to_61", "62_to_66", "67_plus"), f"{path}other_by_age"
    )
    series_path = config_dir / _text(section, "voluntary_shape_series", path)
    if not series_path.is_file():
        raise ConfigError(f"{path}voluntary_shape_series: file not found: {series_path}")
    return Exits(
        annual_rate=_probability(
            _section(section, "annual_rate", path), "value", f"{path}annual_rate."
        ),
        split=split,
        voluntary_shape_series=series_path,
        tenure_multiplier=tenure,
        recent_promotion_multiplier=_positive(section, "recent_promotion_multiplier", path),
        junior_levels_voluntary_multiplier=_positive(
            section, "junior_levels_voluntary_multiplier", path
        ),
        senior_levels_involuntary_multiplier=_positive(
            section, "senior_levels_involuntary_multiplier", path
        ),
        manager_effect_range=_range(section, "manager_effect_range", path),
        other_by_age=other_by_age,
        involuntary_layoff_share=_probability(section, "involuntary_layoff_share", path),
    )


def _parse_promotions(raw: Mapping[str, Any]) -> Promotions:
    path = "promotions."
    section = _section(raw, "promotions", "")
    rates = _numbers_by_key(section, "annual_rate_by_level", path, probabilities=True)
    _require_keys(rates, LEVEL_CODES, f"{path}annual_rate_by_level")
    return Promotions(
        annual_rate_by_level=rates,
        minimum_months_in_level=_integer(section, "minimum_months_in_level", path),
        pay_increase=_range(section, "pay_increase", path),
    )


TRANSFER_KINDS = ("manager", "location", "business_unit")


def _transfer_split(raw: Mapping[str, Any]) -> dict[str, float]:
    split = _numbers_by_key(
        _section(raw, "transfers", ""), "split", "transfers.", probabilities=True
    )
    _require_keys(split, TRANSFER_KINDS, "transfers.split")
    _require_sum_to_one(split, "transfers.split")
    return split


def _parse_pay(raw: Mapping[str, Any]) -> Pay:
    path = "pay."
    section = _section(raw, "pay", "")
    merit_month = _integer(section, "merit_month", path)
    if not 1 <= merit_month <= 12:
        raise ConfigError(f"{path}merit_month: must be 1-12, got {merit_month}")
    if section.get("structure_adjustment") != "data":
        raise ConfigError(f"{path}structure_adjustment: only 'data' (posted ranges) is supported")
    return Pay(
        merit_month=merit_month,
        merit_mean=_probability(section, "merit_mean", path),
        merit_sd=_probability(section, "merit_sd", path),
        below_midpoint_bonus=_probability(section, "below_midpoint_bonus", path),
        merit_no_increase_share=_probability(section, "merit_no_increase_share", path),
    )


def _parse_managers(raw: Mapping[str, Any]) -> Managers:
    path = "managers."
    section = _section(raw, "managers", "")
    managers = Managers(
        span_min=_integer(section, "span_min", path),
        span_max=_integer(section, "span_max", path),
        target_span=_integer(section, "target_span", path),
        split_team_above=_integer(section, "split_team_above", path),
        split_max_manager_share=_probability(section, "split_max_manager_share", path),
        vacant_seat_fallback_days=_integer(section, "vacant_seat_fallback_days", path),
        vacant_seat_promote_share=_probability(section, "vacant_seat_promote_share", path),
    )
    if not 0 < managers.span_min <= managers.target_span <= managers.span_max:
        raise ConfigError(f"{path}: expected 0 < span_min <= target_span <= span_max")
    return managers


def _parse_demographics(raw: Mapping[str, Any]) -> Demographics:
    path = "demographics."
    section = _section(raw, "demographics", "")
    group_by_function_raw = _section(section, "occupation_group_by_job_function", path)
    _require_keys(group_by_function_raw, JOB_FUNCTIONS, f"{path}occupation_group_by_job_function")
    group_by_function = {
        str(function): _text(
            group_by_function_raw, function, f"{path}occupation_group_by_job_function."
        )
        for function in group_by_function_raw
    }

    bands_raw = section.get("age_bands")
    if not isinstance(bands_raw, list) or not all(
        isinstance(band, list) and len(band) == 2 and all(isinstance(age, int) for age in band)
        for band in bands_raw
    ):
        raise ConfigError(f"{path}age_bands: expected a list of [low, high] ages")
    age_bands = tuple((int(band[0]), int(band[1])) for band in bands_raw)

    groups_raw = _section(section, "occupation_groups", path)
    counts_raw = _section(section, "age_counts", path)
    groups: dict[str, OccupationGroup] = {}
    for name in groups_raw:
        group_path = f"{path}occupation_groups.{name}."
        entry = _section(groups_raw, name, f"{path}occupation_groups.")
        counts = counts_raw.get(name)
        if (
            not isinstance(counts, list)
            or len(counts) != len(age_bands)
            or not all(isinstance(count, (int, float)) and count >= 0 for count in counts)
        ):
            raise ConfigError(
                f"{path}age_counts.{name}: expected {len(age_bands)} non-negative counts"
            )
        percentages = {
            key: _number(entry, key, group_path)
            for key in ("women", "white", "black", "asian", "hispanic")
        }
        if not all(0 <= value <= 100 for value in percentages.values()):
            raise ConfigError(f"{group_path}: percentages must be between 0 and 100")
        groups[str(name)] = OccupationGroup(
            **percentages, age_counts=tuple(float(count) for count in counts)
        )

    unmapped = sorted(set(group_by_function.values()) - set(groups))
    if unmapped:
        raise ConfigError(
            f"{path}occupation_group_by_job_function: groups without CPS data {unmapped}"
        )

    minimum_ages_raw = _section(section, "minimum_age_by_level", path)
    _require_keys(minimum_ages_raw, LEVEL_CODES, f"{path}minimum_age_by_level")
    minimum_ages = {
        str(level): _integer(minimum_ages_raw, level, f"{path}minimum_age_by_level.")
        for level in minimum_ages_raw
    }
    oldest = max(high for _, high in age_bands)
    too_old = sorted(level for level, age in minimum_ages.items() if age > oldest)
    if too_old:
        raise ConfigError(f"{path}minimum_age_by_level: above the oldest age band for {too_old}")

    return Demographics(
        declined_to_state=_probability(section, "declined_to_state", path),
        gender_non_disclosed=_probability(section, "gender_non_disclosed", path),
        name_from_other_gender_list=_probability(section, "name_from_other_gender_list", path),
        minimum_age_by_level=minimum_ages,
        occupation_group_by_job_function=group_by_function,
        occupation_groups=groups,
        age_bands=age_bands,
    )


def _parse_work_arrangement(raw: Mapping[str, Any]) -> WorkArrangement:
    path = "work_arrangement."
    section = _section(raw, "work_arrangement", "")
    groups_raw = _section(section, "by_job_function_group", path)
    _require_keys(groups_raw, ("office", "technical", "field"), f"{path}by_job_function_group")
    shares_by_group: dict[str, dict[str, float]] = {}
    for group in groups_raw:
        shares = _numbers_by_key(
            groups_raw, group, f"{path}by_job_function_group.", probabilities=True
        )
        _require_keys(
            shares, ("remote", "hybrid", "onsite"), f"{path}by_job_function_group.{group}"
        )
        _require_sum_to_one(shares, f"{path}by_job_function_group.{group}")
        shares_by_group[str(group)] = shares
    field = _text_list(section, "field_functions", path)
    technical = _text_list(section, "technical_functions", path)
    _subset_of(field + technical, JOB_FUNCTIONS, f"{path}field/technical_functions")
    return WorkArrangement(
        shares_by_group=shares_by_group, field_functions=field, technical_functions=technical
    )


def _parse_planted_effects(raw: Mapping[str, Any]) -> PlantedEffects:
    path = "planted_effects."
    section = _section(raw, "planted_effects", "")
    effects = {
        name: _section(section, name, path)
        for name in ("PE1", "PE2", "PE3", "PE4", "PE5", "PE6", "PE7")
    }
    pe7_recruiters = {
        str(unit): int(count)
        for unit, count in _numbers_by_key(
            effects["PE7"], "recruiters_by_unit", f"{path}PE7."
        ).items()
    }
    pe7_multipliers = _numbers_by_key(effects["PE7"], "stage_multipliers", f"{path}PE7.")
    _require_keys(pe7_multipliers, PE7_SEGMENTS, f"{path}PE7.stage_multipliers")
    if any(value <= 0 for value in pe7_multipliers.values()):
        raise ConfigError(f"{path}PE7.stage_multipliers: multipliers must be positive")
    pe7_roles = _range(effects["PE7"], "evergreen_roles_per_recruiter", f"{path}PE7.")
    pe7_late_days = _range(effects["PE7"], "late_stage_update_days", f"{path}PE7.")

    def _pe7_rates(key: str) -> dict[str, float]:
        rates = _numbers_by_key(effects["PE7"], key, f"{path}PE7.", probabilities=True)
        _require_keys(rates, ("pe7", "others"), f"{path}PE7.{key}")
        return rates

    pe1_years = _range(effects["PE1"], "years", f"{path}PE1.")
    pe1_function = _text(effects["PE1"], "job_function", f"{path}PE1.")
    if pe1_function not in JOB_FUNCTIONS:
        raise ConfigError(f"{path}PE1.job_function: unknown job function {pe1_function!r}")
    pe4_unit = _text(effects["PE4"], "business_unit", f"{path}PE4.")
    pe5_unit = _text(effects["PE5"], "business_unit", f"{path}PE5.")
    if pe4_unit == pe5_unit:
        raise ConfigError(f"{path}: PE4 and PE5 must use different business units")
    return PlantedEffects(
        pe1_multiplier=_positive(effects["PE1"], "multiplier", f"{path}PE1."),
        pe1_years=(int(pe1_years[0]), int(pe1_years[1])),
        pe1_job_function=pe1_function,
        pe2_multiplier=_positive(effects["PE2"], "multiplier", f"{path}PE2."),
        pe3_offer_accept_bonus=_probability(effects["PE3"], "offer_accept_bonus", f"{path}PE3."),
        pe3_first_year_attrition_multiplier=_positive(
            effects["PE3"], "first_year_attrition_multiplier", f"{path}PE3."
        ),
        pe4_multiplier=_positive(effects["PE4"], "multiplier", f"{path}PE4."),
        pe4_business_unit=pe4_unit,
        pe5_share=_probability(effects["PE5"], "share", f"{path}PE5."),
        pe5_month=_month(effects["PE5"], "month", f"{path}PE5."),
        pe5_business_unit=pe5_unit,
        pe6_multiplier=_positive(effects["PE6"], "multiplier", f"{path}PE6."),
        pe6_manager_count=_integer(effects["PE6"], "manager_count", f"{path}PE6."),
        pe7_stage_multipliers=pe7_multipliers,
        pe7_rejection_multiplier=_positive(effects["PE7"], "rejection_multiplier", f"{path}PE7."),
        pe7_evergreen_roles_per_recruiter=(int(pe7_roles[0]), int(pe7_roles[1])),
        pe7_late_stage_updates=_pe7_rates("late_stage_updates"),
        pe7_late_stage_update_days=(int(pe7_late_days[0]), int(pe7_late_days[1])),
        pe7_wrong_or_skipped_stages=_pe7_rates("wrong_or_skipped_stages"),
        pe7_share_of_badly_recorded_moves=_probability(
            effects["PE7"], "share_of_badly_recorded_moves", f"{path}PE7."
        ),
        pe7_recruiters_by_unit=pe7_recruiters,
        descriptions={
            name: _text(effect, "description", f"{path}{name}.") for name, effect in effects.items()
        },
    )


def _parse_injected_issues(raw: Mapping[str, Any]) -> InjectedIssues:
    path = "injected_issues."
    section = _section(raw, "injected_issues", "")
    moves = _section(section, "badly_recorded_moves", path)
    moves_path = f"{path}badly_recorded_moves."
    split = _numbers_by_key(moves, "type_split", moves_path, probabilities=True)
    _require_keys(split, BAD_MOVE_TYPES, f"{moves_path}type_split")
    _require_sum_to_one(split, f"{moves_path}type_split")
    return InjectedIssues(
        duplicate_candidate_profiles=_probability(section, "duplicate_candidate_profiles", path),
        backdated_status_changes=_probability(section, "backdated_status_changes", path),
        out_of_order_or_skipped_stages=_probability(
            section, "out_of_order_or_skipped_stages", path
        ),
        missing_candidate_source=_probability(section, "missing_candidate_source", path),
        ats_stage_rename_date=_date(section, "ats_stage_rename_date", path),
        requisitions_closed_and_reopened=_probability(
            section, "requisitions_closed_and_reopened", path
        ),
        late_or_future_dated_terminations=_probability(
            section, "late_or_future_dated_terminations", path
        ),
        badly_recorded_moves_evergreen=_probability(moves, "evergreen", moves_path),
        badly_recorded_moves_within_posting=_probability(moves, "within_posting", moves_path),
        badly_recorded_move_split=split,
    )


def parse_config(raw: Mapping[str, Any], config_dir: Path) -> GeneratorConfig:
    """Validate a parsed config mapping; ``config_dir`` resolves relative file paths."""
    grade_spans = _section(raw, "grade_spans", "")
    rehires = _section(raw, "rehires", "")
    demographics = _parse_demographics(raw)
    return GeneratorConfig(
        random_seed=_integer(raw, "random_seed", ""),
        window=_parse_window(raw),
        company=_parse_company(raw, demographics),
        requisitions=_parse_requisitions(raw),
        recruiters=_parse_recruiters(raw),
        exempt_status=_parse_exempt_status(raw),
        applicants=_parse_applicants(raw),
        internal_candidates=_parse_internal(raw),
        funnel_external=_parse_funnel(raw),
        stage_days=_parse_stage_days(raw),
        clearance=_parse_clearance(raw),
        offers=_parse_offers(raw),
        reopen=Reopen(
            runner_up_window_days=_integer(
                _section(raw, "reopen", ""), "runner_up_window_days", "reopen."
            ),
            runner_up_accept_multiplier=_probability(
                _section(raw, "reopen", ""), "runner_up_accept_multiplier", "reopen."
            ),
        ),
        grade_spans=GradeSpans(
            one_step_lower_share=_probability(grade_spans, "one_step_lower_share", "grade_spans."),
            wider_lowest_share=_probability(grade_spans, "wider_lowest_share", "grade_spans."),
        ),
        exits=_parse_exits(raw, config_dir),
        promotions=_parse_promotions(raw),
        transfer_annual_rate=_probability(
            _section(raw, "transfers", ""), "annual_rate", "transfers."
        ),
        transfer_split=_transfer_split(raw),
        pay=_parse_pay(raw),
        rehires=Rehires(
            share_of_external_hires=_probability(rehires, "share_of_external_hires", "rehires."),
            new_id_share=_probability(rehires, "new_id_share", "rehires."),
            voluntary_gap_months=_range(rehires, "voluntary_gap_months", "rehires."),
        ),
        managers=_parse_managers(raw),
        demographics=demographics,
        work_arrangement=_parse_work_arrangement(raw),
        planted_effects=_parse_planted_effects(raw),
        injected_issues=_parse_injected_issues(raw),
    )


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> GeneratorConfig:
    """Read and validate the generator config file."""
    with path.open(encoding="utf-8") as config_file:
        raw = yaml.safe_load(config_file)
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    return parse_config(raw, path.parent)
