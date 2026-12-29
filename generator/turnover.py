"""Exit chances for anyone at the company: employees, recruiters and recruiting managers.

An annual exit rate applies to a full year at the company. Someone there for only part
of a period (hired, or starting a role, partway through) gets the chance for the days
they were there, ``1 - (1 - rate) ** (days / 365.25)``, so mid-period starters don't
leave at the full-year rate. The monthly workforce simulation uses the same rule for
each month's exit chance (a partial first or last month counts only its days).
"""

from __future__ import annotations

DAYS_PER_YEAR = 365.25


def exit_chance(annual_rate: float, days_present: float) -> float:
    """Chance of leaving within ``days_present`` days, at an annual exit rate."""
    if not 0.0 <= annual_rate <= 1.0:
        raise ValueError(f"annual_rate must be within [0, 1], got {annual_rate}")
    if days_present <= 0:
        return 0.0
    return float(1.0 - (1.0 - annual_rate) ** (days_present / DAYS_PER_YEAR))


def exit_chance_between(annual_rate: float, first_day: int, last_day: int) -> float:
    """Chance of leaving between two day numbers, both included."""
    return exit_chance(annual_rate, last_day - first_day + 1)
