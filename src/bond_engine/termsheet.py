"""Immutable term-sheet model with exhaustive validation.

All monetary amounts are expressed per 100 of ORIGINAL face, the market
quoting convention. Rates are decimals (7.25% -> 0.0725).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from .dates import BusinessDayConvention
from .daycount import DayCount
from .errors import TermSheetError

VALID_FREQUENCIES = (1, 2, 3, 4, 6, 12)


class StubType(str, Enum):
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"


@dataclass(frozen=True)
class CouponStep:
    """Coupon ``rate`` applies to accrual periods starting on/after ``effective``."""
    effective: date
    rate: float


@dataclass(frozen=True)
class AmortEntry:
    """Scheduled principal repayment of ``amount`` (per 100 original face) on ``date``."""
    date: date
    amount: float


@dataclass(frozen=True)
class CallEntry:
    """Issuer call right exercisable on ``date`` at ``price`` (per 100 outstanding)."""
    date: date
    price: float


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: float
    frequency: int
    day_count: DayCount
    first_coupon_date: Optional[date] = None
    stub: StubType = StubType.SHORT_FRONT
    eom: bool = True
    calendar: str = "WEEKENDS"
    business_day_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    settlement_days: int = 1
    ex_coupon_days: int = 0
    redemption: float = 100.0
    fixed_regular_coupons: bool = False
    last_period_simple: bool = False
    coupon_steps: Tuple[CouponStep, ...] = ()
    amortization: Tuple[AmortEntry, ...] = ()
    calls: Tuple[CallEntry, ...] = ()
    meta: Tuple[Tuple[str, str], ...] = field(default=(), compare=False)

    # ------------------------------------------------------------------ validation
    def validate(self) -> "Bond":
        errs: List[str] = []
        if not self.bond_id or not str(self.bond_id).strip():
            errs.append("bond_id is empty")
        if self.maturity_date <= self.issue_date:
            errs.append("maturity_date must be after issue_date")
        if self.frequency not in VALID_FREQUENCIES:
            errs.append(f"frequency {self.frequency} not in {VALID_FREQUENCIES}")
        if not _finite(self.coupon_rate) or not (0.0 <= self.coupon_rate < 1.0):
            errs.append(f"coupon_rate {self.coupon_rate} outside [0, 1)")
        if not _finite(self.redemption) or self.redemption <= 0:
            errs.append("redemption must be > 0")
        if self.settlement_days < 0 or self.settlement_days > 30:
            errs.append("settlement_days must be in [0, 30]")
        if self.ex_coupon_days < 0 or self.ex_coupon_days > 60:
            errs.append("ex_coupon_days must be in [0, 60]")
        if self.first_coupon_date is not None and not (
            self.issue_date < self.first_coupon_date <= self.maturity_date
        ):
            errs.append("first_coupon_date must lie in (issue_date, maturity_date]")

        prev = None
        for s in self.coupon_steps:
            if not _finite(s.rate) or not (0.0 <= s.rate < 1.0):
                errs.append(f"coupon step rate {s.rate} outside [0, 1)")
            if prev is not None and s.effective <= prev:
                errs.append("coupon_steps must be strictly increasing by date")
            prev = s.effective

        prev = None
        total = 0.0
        for a in self.amortization:
            if not _finite(a.amount) or a.amount <= 0:
                errs.append(f"amortization amount {a.amount} must be > 0")
            if not (self.issue_date < a.date < self.maturity_date):
                errs.append(f"amortization date {a.date} must be strictly inside (issue, maturity)")
            if prev is not None and a.date <= prev:
                errs.append("amortization must be strictly increasing by date")
            prev = a.date
            total += a.amount
        if total >= 100.0 - 1e-9 and self.amortization:
            errs.append(f"amortization totals {total:.6f} >= 100; final redemption must be positive")

        prev = None
        for c in self.calls:
            if not _finite(c.price) or c.price <= 0:
                errs.append(f"call price {c.price} must be > 0")
            if not (self.issue_date < c.date <= self.maturity_date):
                errs.append(f"call date {c.date} must lie in (issue, maturity]")
            if prev is not None and c.date <= prev:
                errs.append("calls must be strictly increasing by date")
            prev = c.date

        if errs:
            raise TermSheetError(f"{self.bond_id}: " + "; ".join(errs))
        return self

    # ------------------------------------------------------------------ helpers
    def rate_for_period(self, accrual_start: date) -> float:
        rate = self.coupon_rate
        for s in self.coupon_steps:
            if accrual_start >= s.effective:
                rate = s.rate
            else:
                break
        return rate

    def outstanding_at(self, d: date) -> float:
        """Outstanding notional (per 100 original) for accrual starting at d:
        principal repaid on or before d is excluded."""
        return 100.0 - math.fsum(a.amount for a in self.amortization if a.date <= d)

    @property
    def months_per_period(self) -> int:
        return 12 // self.frequency

    # ------------------------------------------------------------------ (de)serialisation
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Bond":
        try:
            bond = cls(
                bond_id=str(d["bond_id"]).strip(),
                issue_date=_d(d["issue_date"]),
                maturity_date=_d(d["maturity_date"]),
                coupon_rate=float(d.get("coupon_rate", 0.0)),
                frequency=int(d.get("frequency", 2)),
                day_count=DayCount.parse(str(d.get("day_count", "30/360"))),
                first_coupon_date=_d(d["first_coupon_date"]) if d.get("first_coupon_date") else None,
                stub=StubType(str(d.get("stub", "SHORT_FRONT")).upper()),
                eom=bool(d.get("eom", True)),
                calendar=str(d.get("calendar", "WEEKENDS")).upper(),
                business_day_convention=BusinessDayConvention(
                    str(d.get("business_day_convention", "FOLLOWING")).upper()),
                settlement_days=int(d.get("settlement_days", 1)),
                ex_coupon_days=int(d.get("ex_coupon_days", 0)),
                redemption=float(d.get("redemption", 100.0)),
                fixed_regular_coupons=bool(d.get("fixed_regular_coupons", False)),
                last_period_simple=bool(d.get("last_period_simple", False)),
                coupon_steps=tuple(CouponStep(_d(s["effective"]), float(s["rate"]))
                                   for s in d.get("coupon_steps", []) or []),
                amortization=tuple(AmortEntry(_d(a["date"]), float(a["amount"]))
                                   for a in d.get("amortization", []) or []),
                calls=tuple(CallEntry(_d(c["date"]), float(c["price"]))
                            for c in d.get("calls", []) or []),
                meta=tuple(sorted((str(k), str(v)) for k, v in (d.get("meta") or {}).items())),
            )
        except TermSheetError:
            raise
        except (KeyError, ValueError, TypeError) as exc:
            raise TermSheetError(f"{d.get('bond_id', '?')}: malformed term sheet ({exc!r})") from None
        return bond.validate()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bond_id": self.bond_id,
            "issue_date": self.issue_date.isoformat(),
            "maturity_date": self.maturity_date.isoformat(),
            "coupon_rate": self.coupon_rate,
            "frequency": self.frequency,
            "day_count": self.day_count.value,
            "first_coupon_date": self.first_coupon_date.isoformat() if self.first_coupon_date else None,
            "stub": self.stub.value,
            "eom": self.eom,
            "calendar": self.calendar,
            "business_day_convention": self.business_day_convention.value,
            "settlement_days": self.settlement_days,
            "ex_coupon_days": self.ex_coupon_days,
            "redemption": self.redemption,
            "fixed_regular_coupons": self.fixed_regular_coupons,
            "last_period_simple": self.last_period_simple,
            "coupon_steps": [{"effective": s.effective.isoformat(), "rate": s.rate} for s in self.coupon_steps],
            "amortization": [{"date": a.date.isoformat(), "amount": a.amount} for a in self.amortization],
            "calls": [{"date": c.date.isoformat(), "price": c.price} for c in self.calls],
            "meta": dict(self.meta),
        }


def _finite(x: float) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def _d(x: Any) -> date:
    if isinstance(x, date):
        return x
    return date.fromisoformat(str(x).strip()[:10])
