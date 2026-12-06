"""Settlement-date compilation: schedule -> accrued interest + future cash flows
per workout (maturity and every remaining call date).

The output is an immutable, numeric-only structure that both the scalar and the
vectorised pricers consume, so the two paths cannot diverge on conventions.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import List, Tuple

from .errors import PricingError
from .schedule import Schedule


@dataclass(frozen=True)
class Workout:
    label: str                       # "MATURITY" or "CALL@yyyy-mm-dd"
    workout_date: date
    amounts: Tuple[float, ...]       # per 100 original face
    times: Tuple[float, ...]         # coupon periods from settlement (yield clock)
    pay_dates: Tuple[date, ...]      # business-day adjusted (curve clock)


@dataclass(frozen=True)
class CompiledBond:
    bond_id: str
    settle: date
    frequency: int
    accrued: float
    ex_coupon: bool
    last_period_simple: bool
    current_coupon: float
    workouts: Tuple[Workout, ...]

    @property
    def maturity(self) -> Workout:
        return self.workouts[0]


def settlement_date(schedule: Schedule, trade_date: date, calendars) -> date:
    cal = calendars.get(schedule.bond.calendar)
    return cal.add_business_days(trade_date, schedule.bond.settlement_days)


def compile_bond(schedule: Schedule, settle: date) -> CompiledBond:
    bond = schedule.bond
    if settle < bond.issue_date:
        raise PricingError(f"{bond.bond_id}: settlement {settle} before issue {bond.issue_date}")
    if settle >= bond.maturity_date:
        raise PricingError(f"{bond.bond_id}: matured (settlement {settle} >= maturity {bond.maturity_date})")

    k = schedule.period_index(settle)
    cur = schedule.periods[k]

    if bond.fixed_regular_coupons and cur.is_regular and cur.year_fraction > 0:
        accrued = cur.coupon * schedule.accrual_fraction(cur.accrual_start, settle) / cur.year_fraction
    else:
        accrued = cur.rate * cur.outstanding * schedule.accrual_fraction(cur.accrual_start, settle)

    ex = False
    if bond.ex_coupon_days > 0 and cur.coupon > 0:
        ex_date = cur.payment_date - timedelta(days=bond.ex_coupon_days)
        if settle >= ex_date:
            ex = True
            accrued -= cur.coupon   # negative accrued: buyer is compensated for the lost coupon

    q0 = schedule.period_coordinate(settle)

    def flows_until(last_index: int, final_principal: float) -> Tuple[list, list, list]:
        amounts: List[float] = []
        times: List[float] = []
        pays: List[date] = []
        for j in range(k, last_index + 1):
            p = schedule.periods[j]
            amt = 0.0
            if not (j == k and ex):
                amt += p.coupon
            amt += final_principal if j == last_index else p.principal
            if amt <= 0.0:
                continue
            t = schedule.period_coordinate(p.accrual_end) - q0
            amounts.append(amt)
            times.append(t)
            pays.append(p.payment_date)
        return amounts, times, pays

    last = len(schedule.periods) - 1
    a, t, p = flows_until(last, schedule.periods[last].principal)
    workouts = [Workout("MATURITY", bond.maturity_date, tuple(a), tuple(t), tuple(p))]

    end_index = {per.accrual_end: i for i, per in enumerate(schedule.periods)}
    for call in bond.calls:
        if call.date <= settle:
            continue
        j = end_index[call.date]
        redemption = bond.outstanding_at(call.date) * call.price / 100.0
        # amortisation scheduled on the call date is still paid; the call redeems the rest
        redemption += schedule.periods[j].principal if j != last else 0.0
        a, t, p = flows_until(j, redemption)
        workouts.append(Workout(f"CALL@{call.date.isoformat()}", call.date, tuple(a), tuple(t), tuple(p)))

    for w in workouts:
        # A 30/360 basis can put a flow at t == 0 (settle on the 30th, coupon on the 31st);
        # that is fine as long as the workout carries some yield sensitivity.
        if not w.amounts or max(w.times) <= 0.0 or min(w.times) < 0.0:
            raise PricingError(f"{bond.bond_id}: yield undefined for {w.label} at settlement {settle}")

    return CompiledBond(
        bond_id=bond.bond_id, settle=settle, frequency=bond.frequency, accrued=accrued,
        ex_coupon=ex, last_period_simple=bond.last_period_simple, current_coupon=cur.coupon,
        workouts=tuple(workouts),
    )
