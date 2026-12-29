"""Exit chances for anyone at the company: employees, recruiters and recruiting managers.

An annual exit rate means exits per average headcount (the JOLTS and HR measure), so it is
a constant hazard: someone present for ``days`` leaves with chance
``1 - exp(-rate * days / 365.25)``. Part periods (hired, or starting a role, partway
through) count only their days, so mid-period starters don't leave at the full-year rate.
The monthly workforce simulation uses the same rule for each month's exit chance.
"""

from __future__ import annotations

import math

DAYS_PER_YEAR = 365.25


def exit_chance(annual_rate: float, days_present: float) -> float:
    """Chance of leaving within ``days_present`` days, at an annual rate per average headcount."""
    if annual_rate < 0.0:
        raise ValueError(f"annual_rate must not be negative, got {annual_rate}")
    if days_present <= 0:
        return 0.0
    return 1.0 - math.exp(-annual_rate * days_present / DAYS_PER_YEAR)


def exit_chance_between(annual_rate: float, first_day: int, last_day: int) -> float:
    """Chance of leaving between two day numbers, both included."""
    return exit_chance(annual_rate, last_day - first_day + 1)
