"""Offers on external applications, and accepted hires' clearance waits and start dates.

Every application the funnel took to an offer gets one offer:

- **Level:** drawn over the posting's grade span (``grade_spans``, as for the starting
  workforce).
- **Pay:** the pay band for the offered level in the posting's year sets the midpoint;
  the offer's position (offer / band midpoint) is a normal draw by job function, plus a
  source adjustment, truncated to the band and to the posted min and max. A posted range
  that doesn't overlap the level's band (rare) bounds the offer on its own; a posting
  with no pay uses the band alone. Hourly postings record an hourly rate as well.
- **Response:** accepted (hired), declined, or none yet when the data ends.

Each accepted offer is a hire. Its clearance path follows the applicant's flags: no
clearance needed, already cleared, an interim Top Secret for Secret holders on Top Secret
roles (the full investigation finishes in the background), or (the rest, split in
``external_hire_path``'s ratio) an interim clearance or a full investigation, whose mean
wait depends on the year of acceptance. The start date is acceptance +
clearance wait + notice period, moved to the next ``start_weekday``. Some hires waiting
for a full investigation withdraw before starting. Starts after the data ends are
"Pending start".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from generator.config import GeneratorConfig
from generator.funnel import OUTCOME_DECLINED, OUTCOME_HIRED, OUTCOME_IN_PROCESS
from generator.pay import PayBands, draw_offer_positions
from generator.workforce import draw_levels_in_span

FloatArray = npt.NDArray[np.float64]

RESPONSE_ACCEPTED = "Accepted"
RESPONSE_DECLINED = "Declined"
PAY_PER_YEAR = "Per Year"
PAY_PER_HOUR = "Per Hour"

PATH_NONE = "none"
PATH_ALREADY_CLEARED = "already_cleared"
PATH_INTERIM = "interim"
PATH_UPGRADE = "interim_upgrade"  # holds a Secret; starts on an interim Top Secret
PATH_FULL = "full_investigation"

STATUS_STARTED = "Started"
STATUS_PENDING = "Pending start"
STATUS_WITHDREW = "Withdrew before start"
NOT_A_DAY = np.datetime64("NaT", "D")


@dataclass(frozen=True)
class OffersResult:
    offers: pd.DataFrame
    """One row per offer. ``compa_ratio`` and ``bounded_by_posting_only`` are ground truth."""
    hires: pd.DataFrame
    """One row per accepted offer: clearance path and wait, notice, start, status.

    ``planned_start_date`` and ``withdrawal_date`` are ground truth; ``start_date`` is
    shown only for hires who started by the end of the data.
    """


def offer_id(number: int) -> str:
    return f"O{number:07d}"


def make_offers(
    rng: np.random.Generator,
    applications: pd.DataFrame,
    postings: pd.DataFrame,
    bands: PayBands,
    config: GeneratorConfig,
    first_offer_number: int = 1,
) -> OffersResult:
    """Offers for every offered application, and the hires among them.

    Offer IDs count up from ``first_offer_number`` (later batches continue the sequence).
    """
    offered = applications[applications["offer_date"].notna()].reset_index(drop=True)
    unexpected = set(offered["outcome"]) - {OUTCOME_HIRED, OUTCOME_DECLINED, OUTCOME_IN_PROCESS}
    if unexpected:
        raise ValueError(f"offered applications with outcomes {sorted(unexpected)}")
    unknown_sources = set(config.offers.source_adjustment) - set(config.applicants.source_shares)
    if unknown_sources:
        raise ValueError(f"offers.source_adjustment: unknown sources {sorted(unknown_sources)}")
    posting = (
        postings.set_index("usajobs_control_number")
        .loc[offered["usajobs_control_number"]]
        .reset_index()
    )

    level = draw_levels_in_span(
        rng, posting["level_number"], posting["level_span"], config.grade_spans
    ).astype("int64")
    salary, ratio, posting_only = _offer_pay(rng, offered, posting, level, bands, config)
    hourly = posting["salary_type"].eq(PAY_PER_HOUR).to_numpy()
    response = np.select(
        [offered["outcome"].eq(OUTCOME_HIRED), offered["outcome"].eq(OUTCOME_DECLINED)],
        [RESPONSE_ACCEPTED, RESPONSE_DECLINED],
        "",
    ).astype(object)
    response[response == ""] = None
    responded = offered["outcome"].isin([OUTCOME_HIRED, OUTCOME_DECLINED])
    offers = pd.DataFrame(
        {
            "offer_id": [
                offer_id(n) for n in range(first_offer_number, first_offer_number + len(offered))
            ],
            "application_id": offered["application_id"],
            "requisition_id": offered["offer_requisition_id"],
            "usajobs_control_number": offered["usajobs_control_number"],
            "offer_date": offered["offer_date"],
            "offered_level_code": "L" + level.astype(str),
            "pay_basis": np.where(hourly, PAY_PER_HOUR, PAY_PER_YEAR),
            "offered_annual_salary": salary,
            "offered_hourly_rate": np.where(
                hourly, np.round(salary / config.offers.hours_per_year, 2), np.nan
            ),
            "response": response,
            "response_date": offered["outcome_date"].where(responded),
            "compa_ratio": ratio,
            "bounded_by_posting_only": posting_only,
        }
    )
    accepted = offers["response"].eq(RESPONSE_ACCEPTED).to_numpy()
    hires = _start_hires(
        rng,
        offers[accepted].reset_index(drop=True),
        offered[accepted].reset_index(drop=True),
        posting[accepted].reset_index(drop=True),
        config,
    )
    return OffersResult(offers=offers, hires=hires)


def _offer_pay(
    rng: np.random.Generator,
    offered: pd.DataFrame,
    posting: pd.DataFrame,
    level: pd.Series,
    bands: PayBands,
    config: GeneratorConfig,
) -> tuple[FloatArray, FloatArray, npt.NDArray[np.bool_]]:
    """(offered annual salary, offer / band midpoint, bounded by the posted range only)."""
    years = posting["position_open_date"].dt.year.astype("int64")
    band = bands.ranges(years, level, posting["job_function"])
    midpoint = band["band_midpoint"].to_numpy(dtype=np.float64)
    lower = band["band_minimum"].to_numpy(dtype=np.float64) / midpoint
    upper = band["band_maximum"].to_numpy(dtype=np.float64) / midpoint
    posted = posting["has_salary_range"].to_numpy(dtype=bool)
    posted_low = posting["annual_minimum_salary"].to_numpy(dtype=np.float64) / midpoint
    posted_high = posting["annual_maximum_salary"].to_numpy(dtype=np.float64) / midpoint
    lower = np.where(posted, np.maximum(lower, posted_low), lower)
    upper = np.where(posted, np.minimum(upper, posted_high), upper)
    # A posted range that misses the level's band bounds the offer on its own.
    posting_only = posted & (lower > upper)
    lower[posting_only] = posted_low[posting_only]
    upper[posting_only] = posted_high[posting_only]

    settings = [config.offers.compa_ratio(str(f)) for f in posting["job_function"]]
    adjustment = (
        offered["source"].map(config.offers.source_adjustment).fillna(0.0).to_numpy(np.float64)
    )
    means = np.array([s.mean for s in settings], dtype=np.float64) + adjustment
    deviations = np.array([s.sd for s in settings], dtype=np.float64)
    position = draw_offer_positions(rng, means, deviations, lower, upper)
    salary = np.round(midpoint * position, -2)
    # Rounding must not leave the posted range.
    salary = np.where(
        posted,
        np.clip(
            salary,
            posting["annual_minimum_salary"].to_numpy(dtype=np.float64),
            posting["annual_maximum_salary"].to_numpy(dtype=np.float64),
        ),
        salary,
    )
    return salary, salary / midpoint, posting_only


def _start_hires(
    rng: np.random.Generator,
    offers: pd.DataFrame,
    offered: pd.DataFrame,
    posting: pd.DataFrame,
    config: GeneratorConfig,
) -> pd.DataFrame:
    clearance = config.clearance
    count = len(offers)
    process = posting["clearance_process"].to_numpy(dtype=object)
    needs = pd.notna(process)
    cleared = offered["is_cleared"].to_numpy(dtype=bool)
    interim_share = np.zeros(count)
    for name, shares in clearance.external_hire_path.items():
        waiting = shares["interim"] + shares["full_investigation"]
        interim_share[process == name] = shares["interim"] / waiting
    goes_interim = rng.random(count) < interim_share
    upgrade = offered["holds_secret_only"].to_numpy(dtype=bool)
    path = np.select(
        [~needs, cleared, upgrade, goes_interim],
        [PATH_NONE, PATH_ALREADY_CLEARED, PATH_UPGRADE, PATH_INTERIM],
        PATH_FULL,
    ).astype(object)

    wait = np.zeros(count, dtype=np.int64)
    low, high = clearance.interim_wait_days
    interim = (path == PATH_INTERIM) | (path == PATH_UPGRADE)
    wait[interim] = rng.integers(int(low), int(high) + 1, int(interim.sum()))
    full = path == PATH_FULL
    sigma = clearance.full_investigation_sigma
    accepted_years = offers["response_date"].dt.year.to_numpy()
    means = np.array(
        [
            clearance.full_investigation_mean_days(str(p), int(year))
            for p, year in zip(process[full], accepted_years[full], strict=True)
        ]
    )
    # Lognormal with the configured mean: mu = ln(mean) - sigma^2 / 2.
    wait[full] = np.maximum(np.round(rng.lognormal(np.log(means) - sigma**2 / 2, sigma)), 1).astype(
        np.int64
    )

    accepted = offers["response_date"].to_numpy(dtype="datetime64[D]")
    notice_low, notice_high = config.stage_days.external_notice_days
    notice = rng.integers(int(notice_low), int(notice_high) + 1, count)
    earliest = accepted + (wait + notice).astype("timedelta64[D]")
    planned_start = _next_weekday(earliest, config.offers.start_weekday)

    withdraws = full & (rng.random(count) < clearance.withdraw_during_full_investigation)
    withdrawal = np.full(count, NOT_A_DAY, dtype="datetime64[D]")
    withdrawal[withdraws] = accepted[withdraws] + np.floor(
        rng.random(int(withdraws.sum())) * wait[withdraws]
    ).astype("timedelta64[D]")

    window_end = np.datetime64(config.window.end, "D")
    withdrew = withdraws & (withdrawal <= window_end)
    started = ~withdraws & (planned_start <= window_end)
    status = np.where(withdrew, STATUS_WITHDREW, np.where(started, STATUS_STARTED, STATUS_PENDING))
    hires = pd.DataFrame(
        {
            "application_id": offers["application_id"],
            "offer_id": offers["offer_id"],
            "requisition_id": offers["requisition_id"],
            "accepted_date": offers["response_date"],
            "level_code": offers["offered_level_code"],
            "annual_salary": offers["offered_annual_salary"],
            "clearance_process": process,
            "clearance_path": path,
            "clearance_wait_days": wait,
            "clearance_granted_date": pd.to_datetime(
                np.where(interim | full, accepted + wait.astype("timedelta64[D]"), NOT_A_DAY)
            ),
            "notice_days": notice,
            "planned_start_date": pd.to_datetime(planned_start),
            "start_date": pd.to_datetime(np.where(started, planned_start, NOT_A_DAY)),
            "withdrawal_date": pd.to_datetime(withdrawal),
            "status": status,
        }
    )
    for column in ("clearance_granted_date", "planned_start_date", "start_date", "withdrawal_date"):
        hires[column] = hires[column].astype("datetime64[ns]")
    return hires


def _next_weekday(days: npt.NDArray[np.datetime64], weekday: int) -> npt.NDArray[np.datetime64]:
    """Each day moved forward to the next ``weekday`` (0 = Monday), or kept if it is one."""
    # 1970-01-01 was a Thursday (weekday 3).
    current = (days.astype(np.int64) + 3) % 7
    shift = (weekday - current) % 7
    moved: npt.NDArray[np.datetime64] = days + shift.astype("timedelta64[D]")
    return moved
