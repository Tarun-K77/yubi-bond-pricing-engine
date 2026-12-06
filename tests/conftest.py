import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bond_engine import Bond, CalendarRegistry, HolidayCalendar  # noqa: E402
from bond_engine.cashflows import compile_bond  # noqa: E402
from bond_engine.schedule import build_schedule  # noqa: E402


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def cals() -> CalendarRegistry:
    reg = CalendarRegistry.from_directory(ROOT / "src" / "data" / "calendars")
    return reg


def make_bond(**kw) -> Bond:
    base = dict(bond_id="T", issue_date="2020-01-15", maturity_date="2030-01-15", coupon_rate=0.06,
                frequency=2, day_count="30/360")
    base.update(kw)
    return Bond.from_dict(base)


def compiled(bond: Bond, settle: date, cals=None):
    cals = cals or CalendarRegistry()
    if bond.calendar not in cals.names():
        cals.register(HolidayCalendar(bond.calendar, []))
    return compile_bond(build_schedule(bond, cals), settle)
