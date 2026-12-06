"""Coupon schedule generation.

Dates are generated BACKWARD from maturity (market standard), so any stub
falls at the front. Accrual dates are unadjusted; payment dates are rolled
with the bond's business-day convention. A quasi-coupon "grid" (the regular
dates extended back past issue) gives the ICMA reference periods and the
fractional-period clock used for yield discounting.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from typing import Dict, Tuple

from .dates import CalendarRegistry, add_months, is_end_of_month
from .daycount import DayCount, day_count_days, year_fraction
from .errors import PricingError, TermSheetError
from .termsheet import Bond, StubType


@dataclass(frozen=True)
class CouponPeriod:
    accrual_start: date
    accrual_end: date
    payment_date: date
    rate: float
    outstanding: float      # per 100 original face, during this accrual period
    year_fraction: float
    coupon: float           # per 100 original face
    principal: float        # amortisation or final redemption paid at period end
    is_regular: bool


@dataclass(frozen=True)
class Schedule:
    bond: Bond
    grid: Tuple[date, ...]
    periods: Tuple[CouponPeriod, ...]

    # -------- fractional period clock ------------------------------------------------
    def period_coordinate(self, d: date) -> float:
        """Position of ``d`` on the quasi-coupon grid, in coupon periods.
        Integer on grid dates; within a period uses DSC/E of the bond basis."""
        g = self.grid
        if d < g[0] or d > g[-1]:
            raise PricingError(f"{self.bond.bond_id}: date {d} outside schedule grid")
        i = bisect_right(g, d) - 1
        if i >= len(g) - 1:
            return float(len(g) - 1)
        a, b = g[i], g[i + 1]
        conv = self.bond.day_count
        num = day_count_days(conv, a, d, self.bond.maturity_date)
        den = day_count_days(conv, a, b, self.bond.maturity_date)
        frac = 0.0 if den <= 0 else min(max(num / den, 0.0), 1.0)
        return i + frac

    def accrual_fraction(self, d1: date, d2: date) -> float:
        b = self.bond
        if b.day_count is DayCount.ACT_ACT_ICMA:
            return year_fraction(b.day_count, d1, d2, grid=self.grid, frequency=b.frequency)
        return year_fraction(b.day_count, d1, d2, maturity=b.maturity_date)

    def period_index(self, settle: date) -> int:
        """Index k with accrual_start <= settle < accrual_end."""
        starts = [p.accrual_start for p in self.periods]
        k = bisect_right(starts, settle) - 1
        if k < 0 or settle >= self.periods[-1].accrual_end:
            raise PricingError(f"{self.bond.bond_id}: settlement {settle} outside bond life")
        return k


def build_quasi_grid(bond: Bond) -> Tuple[date, ...]:
    months = bond.months_per_period
    eom = bond.eom and is_end_of_month(bond.maturity_date)
    out = []
    k = 0
    while True:
        g = add_months(bond.maturity_date, -k * months, eom)
        out.append(g)
        if g <= bond.issue_date:
            break
        k += 1
        if k > 12 * 200:  # 200 years monthly: corrupt input guard
            raise TermSheetError(f"{bond.bond_id}: schedule too long")
    out.reverse()
    if bond.first_coupon_date is not None and bond.first_coupon_date < out[0]:
        raise TermSheetError(f"{bond.bond_id}: first coupon before quasi grid")  # pragma: no cover
    return tuple(out)


def build_schedule(bond: Bond, calendars: CalendarRegistry) -> Schedule:
    bond.validate()
    cal = calendars.get(bond.calendar)
    grid = build_quasi_grid(bond)
    grid_pos: Dict[date, int] = {g: i for i, g in enumerate(grid)}

    if bond.first_coupon_date is not None:
        ends = [bond.first_coupon_date] + [g for g in grid if g > bond.first_coupon_date]
    else:
        ends = [g for g in grid if g > bond.issue_date]
    if bond.stub is StubType.LONG_FRONT and len(ends) >= 2 and bond.issue_date not in grid_pos \
            and bond.first_coupon_date is None:
        ends = ends[1:]
    dates = [bond.issue_date] + ends

    # Every amortisation / call must land on a coupon date: principal flows are
    # tied to coupon cycles in the term sheet; anything else is a data error.
    coupon_dates = set(ends)
    for a in bond.amortization:
        if a.date not in coupon_dates:
            raise TermSheetError(f"{bond.bond_id}: amortization date {a.date} is not a coupon date")
    for c in bond.calls:
        if c.date not in coupon_dates:
            raise TermSheetError(f"{bond.bond_id}: call date {c.date} is not a coupon date")

    sched = Schedule(bond, grid, ())
    amort = {a.date: a.amount for a in bond.amortization}
    periods = []
    n = len(dates) - 1
    for j in range(n):
        s, e = dates[j], dates[j + 1]
        regular = s in grid_pos and e in grid_pos and grid_pos[e] == grid_pos[s] + 1
        rate = bond.rate_for_period(s)
        outstanding = bond.outstanding_at(s)
        yf = sched.accrual_fraction(s, e)
        coupon_yf = (1.0 / bond.frequency) if (bond.fixed_regular_coupons and regular) else yf
        coupon = rate * outstanding * coupon_yf
        if j == n - 1:
            principal = bond.outstanding_at(bond.maturity_date) * bond.redemption / 100.0
        else:
            principal = amort.get(e, 0.0)
        periods.append(CouponPeriod(
            accrual_start=s, accrual_end=e, payment_date=cal.adjust(e, bond.business_day_convention),
            rate=rate, outstanding=outstanding, year_fraction=yf, coupon=coupon,
            principal=principal, is_regular=regular,
        ))
    return Schedule(bond, grid, tuple(periods))
