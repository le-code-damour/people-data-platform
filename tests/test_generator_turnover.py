"""Tests for part-period exit chances (shared by employees, recruiters and managers)."""

from __future__ import annotations

import pytest

from generator.turnover import exit_chance, exit_chance_between


def test_a_full_year_gets_the_annual_rate_and_part_years_scale() -> None:
    assert exit_chance(0.15, 365.25) == pytest.approx(0.15)
    half = exit_chance(0.15, 365.25 / 2)
    assert half < 0.15 / 2 + 0.01 and half > 0.07
    # Staying through two halves is the same as staying through the year.
    assert (1 - half) ** 2 == pytest.approx(0.85)
    # Twelve months of a monthly chance compound to the annual rate.
    monthly = exit_chance(0.12, 365.25 / 12)
    assert 1 - (1 - monthly) ** 12 == pytest.approx(0.12)
    assert exit_chance(0.15, 0) == 0.0


def test_between_counts_both_days() -> None:
    assert exit_chance_between(0.2, 10, 10) == pytest.approx(exit_chance(0.2, 1))
    with pytest.raises(ValueError):
        exit_chance(1.5, 30)
