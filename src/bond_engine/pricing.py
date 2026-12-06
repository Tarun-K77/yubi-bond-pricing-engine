"""Scalar reference pricer: yield <-> price, risk, curve pricing, Z-spread.

Street (ICMA) convention:  P_dirty(y) = sum_i CF_i * (1 + y/f)^(-t_i)
where t_i is measured in coupon periods on the quasi-coupon grid. With
``last_period_simple`` and settlement in the final period, simple
discounting CF / (1 + t*y/f) is used (US corporate / money-market style).

Summation uses math.fsum (exactly rounded) so the result is independent of
cash-flow ordering - a determinism and precision guarantee.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Callable, Optional, Tuple

from .cashflows import CompiledBond, Workout
from .errors import ConvergenceError, PricingError

YIELD_FLOOR_FRACTION = 0.9   # yields must exceed -0.9 * f (base of compounding > 0.1)
PRICE_RTOL = 1e-13
MAX_ITER = 200


def _simple(w: Workout, simple: bool) -> bool:
    return simple and max(w.times) <= 1.0


def price_derivatives(w: Workout, y: float, f: int, simple: bool = False) -> Tuple[float, float, float]:
    """(P, dP/dy, d2P/dy2) of the dirty price per 100 face."""
    base = 1.0 + y / f
    if base <= 0.0:
        raise PricingError(f"yield {y} below -frequency")
    p, d1, d2 = [], [], []
    if _simple(w, simple):
        for a, t in zip(w.amounts, w.times):
            den = 1.0 + t * y / f
            if den <= 0.0:
                raise PricingError(f"yield {y} invalid for simple discounting")
            v = a / den
            p.append(v)
            d1.append(-v * (t / f) / den)
            d2.append(2.0 * v * (t / f) ** 2 / (den * den))
    else:
        for a, t in zip(w.amounts, w.times):
            try:
                v = a * base ** (-t)
            except OverflowError:
                v = math.inf
            p.append(v)
            d1.append(-v * t / (f * base))
            d2.append(v * t * (t + 1.0) / (f * f * base * base))
    return math.fsum(p), math.fsum(d1), math.fsum(d2)


def dirty_from_yield(w: Workout, y: float, f: int, simple: bool = False) -> float:
    return price_derivatives(w, y, f, simple)[0]


def solve_monotone(fn: Callable[[float], Tuple[float, float]], target: float,
                   lo: float, hi: float, x0: float, what: str) -> float:
    """Safeguarded Newton for a strictly DECREASING fn(x) = (value, derivative).

    Maintains a bracket [lo, hi] with fn(lo) > target > fn(hi); falls back to
    bisection whenever Newton leaves the bracket. Converges for every input
    the bracket admits; fixed iteration cap keeps runtime bounded.
    """
    v_lo = fn(lo)[0]
    if not (v_lo > target):
        raise ConvergenceError(f"{what}: target {target} above attainable maximum {v_lo}")
    hi_cap = hi * 1024
    while fn(hi)[0] > target:
        hi *= 2.0
        if hi > hi_cap:
            raise ConvergenceError(f"{what}: target {target} below attainable minimum")
    x = min(max(x0, lo), hi)
    if not (lo < x < hi):
        x = 0.5 * (lo + hi)
    tol = PRICE_RTOL * max(1.0, abs(target))
    for _ in range(MAX_ITER):
        v, dv = fn(x)
        diff = v - target
        if abs(diff) <= tol:
            return x
        if diff > 0:
            lo = x
        else:
            hi = x
        step_ok = dv < 0 and math.isfinite(dv) and math.isfinite(v)
        x_new = x - diff / dv if step_ok else math.nan
        if not (lo < x_new < hi):
            x_new = 0.5 * (lo + hi)
        if x_new == x or hi - lo <= 4 * math.ulp(max(abs(lo), abs(hi), 1e-300)):
            return x_new
        x = x_new
    raise ConvergenceError(f"{what}: no convergence in {MAX_ITER} iterations")  # pragma: no cover


def yield_from_dirty(w: Workout, dirty: float, f: int, simple: bool = False,
                     guess: float = 0.05) -> float:
    if not (math.isfinite(dirty) and dirty > 0):
        raise PricingError(f"dirty price must be positive and finite, got {dirty}")
    lo = -YIELD_FLOOR_FRACTION * f
    if _simple(w, simple):
        lo = max(lo, -f / max(w.times) * YIELD_FLOOR_FRACTION)
    return solve_monotone(lambda y: price_derivatives(w, y, f, simple)[:2],
                          dirty, lo, 1.0, guess, "yield")


@dataclass(frozen=True)
class RiskMeasures:
    dirty: float
    modified_duration: float     # years
    macaulay_duration: float     # years
    convexity: float             # years^2
    dv01: float                  # price change per 100 face for 1bp
    yield_elasticity: float      # (dP/P) / (dy/y)


def risk(w: Workout, y: float, f: int, simple: bool = False) -> RiskMeasures:
    p, d1, d2 = price_derivatives(w, y, f, simple)
    mod = -d1 / p
    return RiskMeasures(
        dirty=p, modified_duration=mod, macaulay_duration=mod * (1.0 + y / f),
        convexity=d2 / p, dv01=-d1 * 1e-4, yield_elasticity=d1 * y / p,
    )


# ------------------------------------------------------------------ bond-level helpers
def price_from_yield(cb: CompiledBond, y: float) -> Tuple[float, float, str]:
    """(clean, dirty, workout label) - callable bonds use price-to-worst."""
    best = None
    for w in cb.workouts:
        d = dirty_from_yield(w, y, cb.frequency, cb.last_period_simple)
        if best is None or d < best[0]:
            best = (d, w.label)
    dirty, label = best
    return dirty - cb.accrued, dirty, label


def yields_from_clean(cb: CompiledBond, clean: float) -> Tuple[float, float, str]:
    """(yield to maturity, yield to worst, worst workout label)."""
    dirty = clean + cb.accrued
    ytm = yield_from_dirty(cb.maturity, dirty, cb.frequency, cb.last_period_simple)
    ytw, label = ytm, "MATURITY"
    for w in cb.workouts[1:]:
        yc = yield_from_dirty(w, dirty, cb.frequency, cb.last_period_simple, guess=ytm)
        if yc < ytw:
            ytw, label = yc, w.label
    return ytm, ytw, label


# ------------------------------------------------------------------ curve pricing
def curve_dirty(w: Workout, curve, settle: date, z: float = 0.0) -> Tuple[float, float]:
    """Dirty price off a zero curve with continuous Z-spread z; returns (P, dP/dz).
    Discounting is forward from settlement: DF(t_pay)/DF(t_settle)."""
    ts = curve.time(settle)
    df_s = curve.df(ts)
    vals, ders = [], []
    for a, pd in zip(w.amounts, w.pay_dates):
        tp = curve.time(pd)
        tau = tp - ts
        v = a * curve.df(tp) / df_s * math.exp(-z * tau)
        vals.append(v)
        ders.append(-tau * v)
    return math.fsum(vals), math.fsum(ders)


def z_spread(w: Workout, curve, settle: date, dirty: float) -> float:
    if not (math.isfinite(dirty) and dirty > 0):
        raise PricingError("dirty price must be positive")
    return solve_monotone(lambda z: curve_dirty(w, curve, settle, z), dirty, -0.5, 1.0, 0.0, "z-spread")


def theoretical_dirty(cb: CompiledBond, curve, z: float = 0.0) -> float:
    return curve_dirty(cb.maturity, curve, cb.settle, z)[0]


def clean_from_dirty(cb: CompiledBond, dirty: Optional[float]) -> Optional[float]:
    return None if dirty is None else dirty - cb.accrued
