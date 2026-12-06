"""Calendar arithmetic: month rolling, business-day calendars and adjustment conventions.

All functions are pure and deterministic. Holidays are data (loaded from files),
never hard-coded, so new markets are supported without code changes.
"""
from __future__ import annotations

import csv
from datetime import date, timedelta
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, Optional

from .errors import TermSheetError


_DIM = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_month(year: int, month: int) -> int:
    # table lookup: calendar.monthrange also computes the weekday (hot path in schedule build)
    return 29 if month == 2 and is_leap(year) else _DIM[month - 1]


def is_end_of_month(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def add_months(d: date, months: int, eom: bool = False) -> date:
    """Shift ``d`` by ``months`` calendar months.

    The day is clipped to the target month length (Jan-31 + 1M = Feb-28/29).
    With ``eom=True`` and ``d`` on a month end, the result is pinned to the
    target month end (Feb-28 + 6M = Aug-31), the ISMA/ISDA end-of-month rule.
    """
    y, m = divmod(d.month - 1 + months, 12)
    y += d.year
    m += 1
    dim = days_in_month(y, m)
    if eom and is_end_of_month(d):
        return date(y, m, dim)
    return date(y, m, min(d.day, dim))


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class HolidayCalendar:
    """Weekend mask + explicit holiday set."""

    __slots__ = ("name", "_holidays", "_weekend")

    def __init__(self, name: str, holidays: Iterable[date] = (), weekend: Iterable[int] = (5, 6)):
        wk = frozenset(int(x) for x in weekend)
        if not wk.issubset(range(7)) or len(wk) >= 7:
            raise TermSheetError(f"calendar {name}: invalid weekend mask {sorted(wk)}")
        self.name = name
        self._weekend = wk
        self._holidays = frozenset(holidays)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self._weekend and d not in self._holidays

    def _roll(self, d: date, step: int) -> date:
        # A calendar can never have > 366 consecutive non-business days unless
        # the data is corrupt; guard so bad data fails loudly instead of hanging.
        for _ in range(400):
            if self.is_business_day(d):
                return d
            d += timedelta(days=step)
        raise TermSheetError(f"calendar {self.name}: no business day within 400 days")

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        conv = convention if isinstance(convention, BusinessDayConvention) else BusinessDayConvention(convention)
        if conv is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if conv in (BusinessDayConvention.FOLLOWING, BusinessDayConvention.MODIFIED_FOLLOWING):
            adj = self._roll(d, 1)
            if conv is BusinessDayConvention.MODIFIED_FOLLOWING and adj.month != d.month:
                adj = self._roll(d, -1)
            return adj
        adj = self._roll(d, -1)
        if conv is BusinessDayConvention.MODIFIED_PRECEDING and adj.month != d.month:
            adj = self._roll(d, 1)
        return adj

    def add_business_days(self, d: date, n: int) -> date:
        """T+n settlement. n=0 rolls a non-business day forward."""
        if n < 0:
            raise ValueError("n must be >= 0")
        d = self._roll(d, 1)
        while n > 0:
            d = self._roll(d + timedelta(days=1), 1)
            n -= 1
        return d


class CalendarRegistry:
    """Name -> HolidayCalendar. ``WEEKENDS`` (Sat/Sun only) always exists."""

    def __init__(self) -> None:
        self._cals: Dict[str, HolidayCalendar] = {"WEEKENDS": HolidayCalendar("WEEKENDS")}

    def register(self, cal: HolidayCalendar) -> None:
        self._cals[cal.name] = cal

    def get(self, name: Optional[str]) -> HolidayCalendar:
        key = name or "WEEKENDS"
        try:
            return self._cals[key]
        except KeyError:
            raise TermSheetError(f"unknown calendar '{key}'") from None

    def names(self):
        return sorted(self._cals)

    @classmethod
    def from_directory(cls, directory: Optional[Path]) -> "CalendarRegistry":
        """Load ``<NAME>.csv`` files with a ``date`` column (ISO yyyy-mm-dd)."""
        reg = cls()
        if directory is None or not Path(directory).is_dir():
            return reg
        for path in sorted(Path(directory).glob("*.csv")):
            hols = []
            with open(path, newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    raw = (row.get("date") or "").strip()
                    if raw:
                        hols.append(date.fromisoformat(raw))
            reg.register(HolidayCalendar(path.stem.upper(), hols))
        return reg
