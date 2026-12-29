"""Tests for part-period exit chances (shared by employees, recruiters and managers)."""

from __future__ import annotations

import math

import pytest

from generator.turnover import exit_chance, exit_chance_between


def test_the_rate_is_exits_per_average_headcount_and_part_years_scale() -> None:
    # A constant hazard: a full year's chance is 1 - exp(-rate), so exits divided by
    # average headcount come out at the rate.
    assert exit_chance(0.15, 365.25) == pytest.approx(1 - math.exp(-0.15))
    half = exit_chance(0.15, 365.25 / 2)
    # Staying through two halves is the same as staying through the year.
    assert (1 - half) ** 2 == pytest.approx(1 - exit_chance(0.15, 365.25))
    # Twelve monthly chances compound to the annual chance.
    monthly = exit_chance(0.12, 365.25 / 12)
    assert 1 - (1 - monthly) ** 12 == pytest.approx(exit_chance(0.12, 365.25))
    assert exit_chance(0.15, 0) == 0.0


def test_between_counts_both_days() -> None:
    assert exit_chance_between(0.2, 10, 10) == pytest.approx(exit_chance(0.2, 1))
    with pytest.raises(ValueError):
        exit_chance(-0.1, 30)
