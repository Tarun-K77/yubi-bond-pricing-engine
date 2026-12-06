"""Day-count conventions (ISDA 2006 Section 4.16 / ICMA Rule 251).

``year_fraction`` is the single entry point. ACT/ACT ICMA needs the coupon
reference period, which the schedule layer supplies via ``icma_fraction``.
"""
from __future__ import annotations

from bisect import bisect_right
from datetime import date
from enum import Enum
from typing import Optional, Sequence

from .dates import days_in_month, is_leap
from .errors import TermSheetError


class DayCount(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"
    ACT_ACT_AFB = "ACT/ACT AFB"
    THIRTY_360 = "30/360"            # ISDA 30/360 "Bond Basis"
    THIRTY_E_360 = "30E/360"         # Eurobond basis
    THIRTY_E_360_ISDA = "30E/360 ISDA"

    @classmethod
    def parse(cls, raw: str) -> "DayCount":
        key = raw.strip().upper().replace("_", "/")
        aliases = {
            "ACT/365": cls.ACT_365F, "ACT/365 FIXED": cls.ACT_365F, "A/365F": cls.ACT_365F,
            "ACT/ACT": cls.ACT_ACT_ICMA, "ACT/ACT ISMA": cls.ACT_ACT_ICMA,
            "30/360 US": cls.THIRTY_360, "30/360 BOND BASIS": cls.THIRTY_360,
            "30E/360 EUROBOND": cls.THIRTY_E_360,
        }
        if key in aliases:
            return aliases[key]
        for member in cls:
            if member.value.upper() == key:
                return member
        raise TermSheetError(f"unsupported day count '{raw}'")

    @property
    def is_thirty(self) -> bool:
        return self in (DayCount.THIRTY_360, DayCount.THIRTY_E_360, DayCount.THIRTY_E_360_ISDA)


def thirty_days(conv: DayCount, d1: date, d2: date, maturity: Optional[date] = None) -> int:
    """Day count numerator for the 30/360 family."""
    y1, m1, dd1 = d1.year, d1.month, d1.day
    y2, m2, dd2 = d2.year, d2.month, d2.day
    if conv is DayCount.THIRTY_360:
        if dd1 == 31:
            dd1 = 30
        if dd2 == 31 and dd1 == 30:
            dd2 = 30
    elif conv is DayCount.THIRTY_E_360:
        dd1 = min(dd1, 30)
        dd2 = min(dd2, 30)
    elif conv is DayCount.THIRTY_E_360_ISDA:
        if dd1 == days_in_month(y1, m1):
            dd1 = 30
        if dd2 == days_in_month(y2, m2) and not (m2 == 2 and maturity is not None and d2 == maturity):
            dd2 = 30
    else:  # pragma: no cover - guarded by callers
        raise TermSheetError(f"{conv} is not a 30/360 convention")
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)


def day_count_days(conv: DayCount, d1: date, d2: date, maturity: Optional[date] = None) -> int:
    """Numerator days used for intra-period ratios (DSC/E style)."""
    if conv.is_thirty:
        return thirty_days(conv, d1, d2, maturity)
    return (d2 - d1).days


def _sub_one_year(d: date) -> date:
    if d.month == 2 and d.day == 29:
        return date(d.year - 1, 2, 28)
    return date(d.year - 1, d.month, d.day)


def _contains_feb29(start: date, end: date) -> bool:
    """True if Feb-29 lies in the half-open interval (start, end]."""
    for y in range(start.year, end.year + 1):
        if is_leap(y):
            f = date(y, 2, 29)
            if start < f <= end:
                return True
    return False


def year_fraction(
    conv: DayCount,
    d1: date,
    d2: date,
    *,
    maturity: Optional[date] = None,
    grid: Optional[Sequence[date]] = None,
    frequency: Optional[int] = None,
) -> float:
    """Accrual year fraction between d1 and d2 (antisymmetric: yf(b,a) = -yf(a,b))."""
    if not isinstance(conv, DayCount):
        conv = DayCount(conv)
    if d1 == d2:
        return 0.0
    if d2 < d1:
        return -year_fraction(conv, d2, d1, maturity=maturity, grid=grid, frequency=frequency)

    if conv is DayCount.ACT_360:
        return (d2 - d1).days / 360.0
    if conv is DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    if conv.is_thirty:
        return thirty_days(conv, d1, d2, maturity) / 360.0
    if conv is DayCount.ACT_ACT_ISDA:
        if d1.year == d2.year:
            return (d2 - d1).days / (366.0 if is_leap(d1.year) else 365.0)
        first = (date(d1.year + 1, 1, 1) - d1).days / (366.0 if is_leap(d1.year) else 365.0)
        last = (d2 - date(d2.year, 1, 1)).days / (366.0 if is_leap(d2.year) else 365.0)
        return first + (d2.year - d1.year - 1) + last
    if conv is DayCount.ACT_ACT_AFB:
        whole = 0
        end = d2
        while True:
            prev = _sub_one_year(end)
            if prev < d1:
                break
            whole += 1
            end = prev
        rem = (end - d1).days
        denom = 366.0 if _contains_feb29(d1, end) else 365.0
        return whole + rem / denom
    if conv is DayCount.ACT_ACT_ICMA:
        if grid is None or not frequency:
            raise TermSheetError("ACT/ACT ICMA requires the coupon reference grid and frequency")
        return icma_fraction(d1, d2, grid, frequency)
    raise TermSheetError(f"unsupported day count {conv}")  # pragma: no cover


def icma_fraction(d1: date, d2: date, grid: Sequence[date], frequency: int) -> float:
    """ICMA Rule 251: sum over notional (quasi-coupon) periods [a, b) overlapping
    [d1, d2) of overlap_days / (days(a, b) * frequency). Handles short and long
    stubs exactly. ``grid`` is ascending and must span [d1, d2]."""
    if d2 <= d1:
        return 0.0 if d1 == d2 else -icma_fraction(d2, d1, grid, frequency)
    if d1 < grid[0] or d2 > grid[-1]:
        raise TermSheetError("ICMA reference grid does not span accrual interval")
    i = bisect_right(grid, d1) - 1
    total = 0.0
    while i < len(grid) - 1 and grid[i] < d2:
        a, b = grid[i], grid[i + 1]
        lo = max(a, d1)
        hi = min(b, d2)
        if hi > lo:
            total += (hi - lo).days / ((b - a).days * frequency)
        i += 1
    return total
