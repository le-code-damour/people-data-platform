"""Reopen requisitions whose hire withdrew before starting, and fill them again.

A withdrawal before start (``offers.STATUS_WITHDREW``) reopens the requisition as a new
requisition row, approved on the withdrawal date (Chris, Dec 29). It is filled by, in
order:

1. Undispositioned offer-eligible candidates still in process on the posting who have
   interviewed (normal offer acceptance).
2. Runners-up on the same role: offer-eligible candidates who interviewed and were
   turned away (position filled or not selected) within ``reopen.runner_up_window_days``,
   most recent first, accepting at ``runner_up_accept_multiplier`` x the normal rate.
3. A repost: new applicants through the normal funnel, open from the day the earlier
   tries ran out for the original posting's days open, at the normal volume.

Re-engaged candidates keep their application: it moves to the reopened requisition
(``MOVE_REOPENED``), and its outcome is the re-offer's. Their earlier outcome is kept in
``reengaged_from_outcome`` and ``reengaged_from_outcome_date`` (ground truth). Hires on reopened requisitions get offers and
start dates like any other, so a second withdrawal reopens again.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from generator.config import GeneratorConfig
from generator.funnel import (
    OUTCOME_DECLINED,
    OUTCOME_HIRED,
    OUTCOME_IN_PROCESS,
    OUTCOME_NOT_SELECTED,
    OUTCOME_POSITION_FILLED,
    STAGE_NAMES,
    FunnelResult,
    application_id,
    run_external_funnel,
)
from generator.offers import STATUS_WITHDREW, OffersResult, make_offers
from generator.pay import PayBands
from generator.recruiters import ASSIGNED, RecruiterPlan, recruiter_on_date

MOVE_REOPENED = "Requisition reopened"
MAX_REOPEN_ROUNDS = 5  # a reopened requisition's hire can withdraw too (rarely twice)
STAGE_INTERVIEW_NAME = STAGE_NAMES[3]
STAGE_OFFER_NAME = STAGE_NAMES[4]


@dataclass(frozen=True)
class Reopened:
    requisitions: pd.DataFrame
    funnel: FunnelResult
    offers: OffersResult
    plan: RecruiterPlan


def reopen_withdrawn_hires(
    rng: np.random.Generator,
    postings: pd.DataFrame,
    requisitions: pd.DataFrame,
    funnel: FunnelResult,
    offers: OffersResult,
    plan: RecruiterPlan,
    bands: PayBands,
    config: GeneratorConfig,
) -> Reopened:
    """Reopen and refill every requisition whose hire withdrew before starting."""
    state = _State(
        requisitions=requisitions.assign(
            reopened_date=_no_dates(len(requisitions), requisitions.index),
            reopened_from_requisition_id=pd.Series(pd.NA, index=requisitions.index, dtype="string"),
        ),
        applications=funnel.applications.assign(
            is_repost_application=False,
            reengaged_date=_no_dates(len(funnel.applications), funnel.applications.index),
            reengaged_from_outcome=pd.Series(
                pd.NA, index=funnel.applications.index, dtype="string"
            ),
            reengaged_from_outcome_date=_no_dates(
                len(funnel.applications), funnel.applications.index
            ),
        ),
        moves=[funnel.moves],
        fills=[funnel.requisition_fills],
        offers=[offers.offers],
        hires=[offers.hires],
        assignments=[plan.assignments],
        postings=postings.set_index("usajobs_control_number"),
        config=config,
        window_end=_timestamp(pd.Timestamp(config.window.end)),
    )
    processed: set[str] = set()
    pending = offers.hires
    for _ in range(MAX_REOPEN_ROUNDS):
        withdrawn = pending[
            pending["status"].eq(STATUS_WITHDREW) & ~pending["requisition_id"].isin(processed)
        ].sort_values("withdrawal_date")
        if withdrawn.empty:
            break
        processed.update(withdrawn["requisition_id"])
        new_ids = _reopen(state, withdrawn, plan)
        offered_before = set(pd.concat(state.offers)["application_id"])
        _try_candidates(rng, state, new_ids)
        _repost(rng, state, [rid for rid in new_ids if not state.is_settled(rid)])
        apps = state.applications
        newly = apps[apps["offer_date"].notna() & ~apps["application_id"].isin(offered_before)]
        number = len(offered_before) + 1
        batch = make_offers(rng, newly, postings, bands, config, first_offer_number=number)
        state.offers.append(batch.offers)
        state.hires.append(batch.hires)
        pending = batch.hires

    fills = pd.concat(state.fills, ignore_index=True)
    applications = state.applications
    new_funnel = replace(
        funnel,
        applications=applications,
        moves=pd.concat(state.moves, ignore_index=True),
        requisition_fills=fills,
        external_hires=int(applications["outcome"].eq(OUTCOME_HIRED).sum()),
    )
    return Reopened(
        requisitions=state.requisitions,
        funnel=new_funnel,
        offers=OffersResult(
            offers=pd.concat(state.offers, ignore_index=True),
            hires=pd.concat(state.hires, ignore_index=True),
        ),
        plan=replace(plan, assignments=pd.concat(state.assignments, ignore_index=True)),
    )


@dataclass
class _State:
    requisitions: pd.DataFrame
    applications: pd.DataFrame
    moves: list[pd.DataFrame]
    fills: list[pd.DataFrame]
    offers: list[pd.DataFrame]
    hires: list[pd.DataFrame]
    assignments: list[pd.DataFrame]
    postings: pd.DataFrame
    config: GeneratorConfig
    window_end: pd.Timestamp
    settled: dict[str, str] | None = None
    """Reopened requisition -> "filled" or "open at end" once its candidate tries end."""
    repost_from: dict[str, pd.Timestamp] | None = None

    def is_settled(self, requisition_id: str) -> bool:
        return bool(self.settled and requisition_id in self.settled)

    def settle(self, requisition_id: str, how: str) -> None:
        if self.settled is None:
            self.settled = {}
        self.settled[requisition_id] = how


def _timestamp(value: object) -> pd.Timestamp:
    if not isinstance(value, pd.Timestamp):
        raise TypeError(f"expected a date, got {value!r}")
    return value


def _no_dates(count: int, index: pd.Index | None = None) -> pd.Series:
    return pd.Series(
        np.full(count, np.datetime64("NaT", "ns")), index=index, dtype="datetime64[ns]"
    )


def _reopened_id(requisition_id: str, requisitions: pd.DataFrame) -> str:
    base = requisition_id.split("-R")[0]
    taken = requisitions["requisition_id"].str.startswith(base + "-R").sum()
    return f"{base}-R{int(taken) + 1}"


def _reopen(state: _State, withdrawn: pd.DataFrame, plan: RecruiterPlan) -> list[str]:
    """Add a reopened requisition row for each withdrawal; returns their IDs in order."""
    requisitions = state.requisitions
    by_id = requisitions.set_index("requisition_id")
    recruiters = recruiter_on_date(
        plan,
        withdrawn["requisition_id"].reset_index(drop=True),
        withdrawn["withdrawal_date"].reset_index(drop=True),
    )
    is_pe7 = plan.recruiters.set_index("recruiter_id")["is_pe7"]
    rows: list[pd.Series] = []
    ids: list[str] = []
    for position, (_, hire) in enumerate(withdrawn.iterrows()):
        original = by_id.loc[hire["requisition_id"]].copy()
        new_id = _reopened_id(
            str(hire["requisition_id"]),
            pd.concat([requisitions, pd.DataFrame({"requisition_id": ids})]),
        )
        original["requisition_id"] = new_id
        original["approved_date"] = hire["withdrawal_date"]
        original["is_staged_approval"] = False
        original["fill_type"] = "external"
        original["recruiter_id"] = recruiters.iloc[position]
        original["is_pe7_recruiter"] = bool(is_pe7.get(recruiters.iloc[position], False))
        original["reopened_date"] = pd.NaT
        original["reopened_from_requisition_id"] = hire["requisition_id"]
        rows.append(original)
        ids.append(new_id)
    added = pd.DataFrame(rows).reset_index(drop=True)
    flagged = requisitions.set_index("requisition_id")
    flagged.loc[withdrawn["requisition_id"], "reopened_date"] = withdrawn[
        "withdrawal_date"
    ].to_numpy()
    state.requisitions = pd.concat([flagged.reset_index(), added], ignore_index=True)
    state.assignments.append(
        pd.DataFrame(
            {
                "requisition_id": ids,
                "recruiter_id": recruiters.to_numpy(),
                "reason": ASSIGNED,
                "assigned_date": withdrawn["withdrawal_date"].to_numpy(),
            }
        )
    )
    return ids


def _accept_probability(state: _State, application: pd.Series, job_function: str) -> float:
    funnel = state.config.funnel_external
    rate = funnel.offer_accept_by_job_function.get(job_function, funnel.offer_accept_default)
    if application["source"] == "referral":
        rate += state.config.planted_effects.pe3_offer_accept_bonus
    return float(min(rate, 1.0))


def _step_days(rng: np.random.Generator, state: _State, job_function: str, step: str) -> int:
    stage_days = state.config.stage_days
    mean = stage_days.total_by_job_function[job_function] * stage_days.external_split[step]
    sigma = stage_days.lognormal_sigma
    return max(1, round(float(rng.lognormal(np.log(mean) - sigma**2 / 2, sigma))))


def _try_candidates(rng: np.random.Generator, state: _State, new_ids: list[str]) -> None:
    """Offer each reopened requisition to undispositioned candidates, then runners-up."""
    config = state.config
    window = pd.Timedelta(days=config.reopen.runner_up_window_days)
    multiplier = config.reopen.runner_up_accept_multiplier
    state.repost_from = state.repost_from or {}
    requisitions = state.requisitions.set_index("requisition_id")
    used: set[str] = set()
    for new_id in new_ids:
        apps = state.applications
        role = apps["evergreen_role_id"].fillna(apps["usajobs_control_number"].astype(str))
        requisition = requisitions.loc[new_id]
        posting = requisition["usajobs_control_number"]
        role_of = requisition["evergreen_role_id"]
        role_key = str(posting) if pd.isna(role_of) else str(role_of)
        opened = _timestamp(requisition["approved_date"])
        job_function = str(requisition["job_function"])
        interviewed = (
            apps["was_offer_eligible"]
            & apps["furthest_stage"].eq(STAGE_INTERVIEW_NAME)
            & ~apps["application_id"].isin(used)
        )
        undispositioned = apps[
            interviewed
            & apps["usajobs_control_number"].eq(posting)
            & (apps["interview_date"] <= opened)
            & (apps["outcome_date"].isna() | (apps["outcome_date"] > opened))
            & ~apps["outcome"].isin([OUTCOME_HIRED, OUTCOME_DECLINED])
        ].sort_values("application_date")
        runners_up = apps[
            interviewed
            & role.eq(role_key)
            & apps["outcome"].isin([OUTCOME_POSITION_FILLED, OUTCOME_NOT_SELECTED])
            & apps["outcome_date"].between(opened - window, opened)
        ].sort_values("outcome_date", ascending=False)
        tries = [(index, 1.0) for index in undispositioned.index] + [
            (index, multiplier) for index in runners_up.index
        ]
        day = opened
        outcome_of_req = None
        for index, accept_multiplier in tries:
            application = apps.loc[index]
            offer_day = day + pd.Timedelta(
                days=_step_days(rng, state, job_function, "interviews_to_offer")
            )
            if offer_day > state.window_end:
                outcome_of_req = "open at end"
                break
            decision_day = offer_day + pd.Timedelta(
                days=_step_days(rng, state, job_function, "offer_to_accepted")
            )
            accepts = rng.random() < accept_multiplier * _accept_probability(
                state, application, job_function
            )
            used.add(str(application["application_id"]))
            _record_reoffer(state, index, new_id, opened, offer_day, decision_day, accepts)
            if decision_day > state.window_end:
                outcome_of_req = "open at end"
                break
            if accepts:
                state.fills.append(
                    pd.DataFrame(
                        {
                            "requisition_id": [new_id],
                            "application_id": [application["application_id"]],
                            "filled_date": [decision_day],
                        }
                    )
                )
                outcome_of_req = "filled"
                break
            day = decision_day
        if outcome_of_req is not None:
            state.settle(new_id, outcome_of_req)
        else:
            state.repost_from[new_id] = day


def _record_reoffer(
    state: _State,
    index: int,
    new_id: str,
    opened: pd.Timestamp,
    offer_day: pd.Timestamp,
    decision_day: pd.Timestamp,
    accepts: bool,
) -> None:
    apps = state.applications
    application = apps.loc[index]
    if application["requisition_id"] != new_id:
        state.moves.append(
            pd.DataFrame(
                {
                    "application_id": [application["application_id"]],
                    "from_requisition_id": [application["requisition_id"]],
                    "to_requisition_id": [new_id],
                    "move_date": [opened],
                    "reason": [MOVE_REOPENED],
                    "is_evergreen_role": [pd.notna(application["evergreen_role_id"])],
                }
            )
        )
    decided = decision_day <= state.window_end
    apps.loc[index, "reengaged_date"] = opened
    apps.loc[index, "reengaged_from_outcome"] = application["outcome"]
    apps.loc[index, "reengaged_from_outcome_date"] = application["outcome_date"]
    apps.loc[index, "requisition_id"] = new_id
    apps.loc[index, "furthest_stage"] = STAGE_OFFER_NAME
    apps.loc[index, "offer_date"] = offer_day
    apps.loc[index, "offer_requisition_id"] = new_id
    apps.loc[index, "outcome"] = (
        (OUTCOME_HIRED if accepts else OUTCOME_DECLINED) if decided else OUTCOME_IN_PROCESS
    )
    apps.loc[index, "outcome_date"] = decision_day if decided else pd.NaT


def _repost(rng: np.random.Generator, state: _State, reposted: list[str]) -> None:
    """New applicants for reopened requisitions no earlier candidate filled."""
    if not reposted:
        return
    assert state.repost_from is not None
    requisitions = state.requisitions.set_index("requisition_id").loc[reposted].reset_index()
    pseudo_numbers = -np.arange(1, len(requisitions) + 1, dtype=np.int64)
    original_numbers = requisitions["usajobs_control_number"].to_numpy()
    postings = state.postings.loc[original_numbers].reset_index()
    opens = pd.Series([state.repost_from[rid] for rid in reposted])
    postings["usajobs_control_number"] = pseudo_numbers
    postings["position_open_date"] = opens.to_numpy()
    postings["position_close_date"] = (
        opens + pd.to_timedelta(postings["days_open"], unit="D")
    ).to_numpy()
    postings["openings_to_fill"] = 1
    pseudo = requisitions.assign(
        usajobs_control_number=pseudo_numbers,
        evergreen_role_id=pd.Series([None] * len(requisitions), dtype=object),
        approved_date=opens.to_numpy(),
        is_in_process_at_end=(postings["position_close_date"] > state.window_end).to_numpy(),
    )
    result = run_external_funnel(rng, postings, pseudo, state.config)
    found = result.applications
    if found.empty:
        for rid in reposted:
            state.settle(rid, "open at end")
        return
    original_of = dict(zip(pseudo_numbers, original_numbers, strict=True))
    role_of = dict(zip(reposted, requisitions["evergreen_role_id"], strict=True))
    first = _next_application_number(state.applications)
    renumber = {
        old: application_id(first + position)
        for position, old in enumerate(found["application_id"])
    }
    found = found.assign(
        application_id=found["application_id"].map(renumber),
        usajobs_control_number=found["usajobs_control_number"].map(original_of),
        evergreen_role_id=found["requisition_id"].map(role_of),
        is_repost_application=True,
        reengaged_date=_no_dates(len(found), found.index),
        reengaged_from_outcome=pd.Series(pd.NA, index=found.index, dtype="string"),
        reengaged_from_outcome_date=_no_dates(len(found), found.index),
    )
    state.applications = pd.concat([state.applications, found], ignore_index=True)
    fills = result.requisition_fills.assign(
        application_id=result.requisition_fills["application_id"].map(renumber)
    )
    state.fills.append(fills)
    for rid in reposted:
        state.settle(rid, "filled" if rid in set(fills["requisition_id"]) else "open at end")


def _next_application_number(applications: pd.DataFrame) -> int:
    return int(applications["application_id"].str[1:].astype(int).max()) + 1
