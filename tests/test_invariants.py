"""Property / invariant suite over a seeded random universe of term sheets.

Every invariant here must hold for EVERY generated bond (all day counts, stubs,
frequencies, amortisers, step-ups, callables, ex-coupon, simple last period,
holiday calendars). A single counter-example fails the build.
"""
import math
import random
from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pytest

from bond_engine import batch
from bond_engine.cashflows import compile_bond
from bond_engine.datagen import _attach_schedule_features, _bond
from bond_engine.errors import PricingError
from bond_engine.precision import dirty_from_yield_decimal
from bond_engine.pricing import dirty_from_yield, price_from_yield, risk, yield_from_dirty, yields_from_clean
from bond_engine.schedule import build_schedule
from bond_engine.termsheet import Bond

N_BONDS = 400
AS_OF = date(2026, 12, 4)


@pytest.fixture(scope="module")
def universe(cals):
    rng = random.Random(20261206)
    out = []
    for i in range(N_BONDS):
        d = _attach_schedule_features(rng, _bond(rng, i, AS_OF), cals)
        b = Bond.from_dict(d)
        s = build_schedule(b, cals)
        # random settlement anywhere in the bond's life, including period boundaries
        life = (b.maturity_date - b.issue_date).days
        settles = {b.issue_date + timedelta(days=rng.randrange(0, life)) for _ in range(3)}
        settles.add(s.periods[len(s.periods) // 2].accrual_start)
        for st in sorted(settles):
            out.append((b, s, compile_bond(s, st), rng.uniform(-0.01, 0.25)))
    return out


def test_schedule_contiguity_and_principal(universe):
    seen = set()
    for b, s, _, _ in universe:
        if b.bond_id in seen:
            continue
        seen.add(b.bond_id)
        ps = s.periods
        assert ps[0].accrual_start == b.issue_date and ps[-1].accrual_end == b.maturity_date
        for a, c in zip(ps, ps[1:]):
            assert a.accrual_end == c.accrual_start and a.accrual_start < a.accrual_end
            assert a.payment_date <= c.payment_date
        final = b.outstanding_at(b.maturity_date)
        # principal conservation: amortisation + final redemption == original face (scaled by redemption)
        assert math.fsum(p.principal for p in ps) == pytest.approx((100 - final) + final * b.redemption / 100, abs=1e-9)
        assert all(p.coupon >= 0 and p.outstanding > 0 for p in ps)


def test_accrued_bounds(universe):
    for b, s, cb, _ in universe:
        c = cb.current_coupon
        assert -c - 1e-12 <= cb.accrued <= c + 1e-12, b.bond_id
        if cb.ex_coupon:
            assert cb.accrued <= 0
        else:
            assert cb.accrued >= 0


def test_cashflows_future_and_positive(universe):
    for _, _, cb, _ in universe:
        for w in cb.workouts:
            assert all(a > 0 for a in w.amounts)
            assert all(t >= 0 for t in w.times) and max(w.times) > 0
            assert list(w.times) == sorted(w.times)
            assert all(pd >= cb.settle - timedelta(days=7) for pd in w.pay_dates)


def test_price_monotone_convex_and_roundtrip(universe):
    for b, _, cb, y in universe:
        w, f, sp = cb.maturity, cb.frequency, cb.last_period_simple
        p_lo, p, p_hi = (dirty_from_yield(w, y - 1e-3, f, sp), dirty_from_yield(w, y, f, sp),
                         dirty_from_yield(w, y + 1e-3, f, sp))
        assert p_lo > p > p_hi, b.bond_id
        assert p_lo + p_hi - 2 * p > -1e-9                     # convexity
        assert yield_from_dirty(w, p, f, sp) == pytest.approx(y, abs=1e-11), b.bond_id
        r = risk(w, y, f, sp)
        assert r.modified_duration > 0 and r.dv01 > 0


def test_clean_dirty_identity_and_ytw(universe):
    for b, _, cb, y in universe:
        clean, dirty, _ = price_from_yield(cb, y)
        assert dirty - clean == pytest.approx(cb.accrued, abs=1e-12)
        if clean > 0:
            ytm, ytw, _ = yields_from_clean(cb, clean)
            assert ytw <= ytm + 1e-12


def test_decimal_parity(universe):
    """binary64 + fsum path agrees with 50-digit decimal to < 1e-12 relative."""
    worst = 0.0
    for _, _, cb, y in universe:
        w = cb.maturity
        fast = dirty_from_yield(w, y, cb.frequency, cb.last_period_simple)
        ref = dirty_from_yield_decimal(w, y, cb.frequency, cb.last_period_simple)
        rel = abs(Decimal(fast) - ref) / ref
        worst = max(worst, float(rel))
    assert worst < 1e-12, worst


def test_batch_scalar_parity(universe):
    ws = [cb.maturity for _, _, cb, _ in universe]
    pk = batch.pack(ws, [cb.frequency for _, _, cb, _ in universe], [cb.last_period_simple for _, _, cb, _ in universe])
    ys = np.array([y for *_, y in universe])
    bp = batch.dirty_from_yield(pk, ys)
    sp = np.array([dirty_from_yield(cb.maturity, y, cb.frequency, cb.last_period_simple) for _, _, cb, y in universe])
    assert np.max(np.abs(bp - sp) / sp) < 1e-12
    yb = batch.yield_from_dirty(pk, sp)
    assert np.all(np.isfinite(yb))
    assert np.max(np.abs(yb - ys)) < 1e-11
    rk = batch.risk(pk, ys)
    for i, (_, _, cb, y) in enumerate(universe[:50]):
        r = risk(cb.maturity, y, cb.frequency, cb.last_period_simple)
        assert rk["modified_duration"][i] == pytest.approx(r.modified_duration, rel=1e-11)
        assert rk["convexity"][i] == pytest.approx(r.convexity, rel=1e-10)


def test_batch_curve_zspread_parity(universe):
    from bond_engine.curve import ZeroCurve
    from bond_engine.pricing import curve_dirty, z_spread
    curve = ZeroCurve.bootstrap_par(AS_OF, [0.25, 0.5, 1, 2, 5, 10, 30],
                                    [0.055, 0.056, 0.058, 0.06, 0.063, 0.066, 0.07], 2)
    sub = universe[:300]
    ws = [cb.maturity for _, _, cb, _ in sub]
    book = batch.pack_book(ws, [cb.frequency for _, _, cb, _ in sub], [False] * len(sub))
    cbook = batch.pack_curve_book(ws, [cb.settle for _, _, cb, _ in sub], curve, book)
    zs = np.array([rng_z for rng_z in np.linspace(-0.01, 0.05, len(sub))])
    scalar = np.array([curve_dirty(cb.maturity, curve, cb.settle, z)[0] for (_, _, cb, _), z in zip(sub, zs)])
    vec = batch.book_curve_dirty(cbook, book, zs)
    assert np.max(np.abs(vec - scalar) / scalar) < 1e-12
    z_hat = batch.book_zspread(cbook, book, scalar)
    assert np.max(np.abs(z_hat - zs)) < 1e-11
    for (_, _, cb, _), p, z in list(zip(sub, scalar, zs))[:40]:
        assert z_spread(cb.maturity, curve, cb.settle, p) == pytest.approx(z, abs=1e-11)


def test_bucketed_book_matches_dense(universe):
    ws = [cb.maturity for _, _, cb, _ in universe]
    fr = [cb.frequency for _, _, cb, _ in universe]
    sp = [cb.last_period_simple for _, _, cb, _ in universe]
    ys = np.array([y for *_, y in universe])
    dense, book = batch.pack(ws, fr, sp), batch.pack_book(ws, fr, sp)
    assert book.padded_cells < dense.amounts.size
    assert np.max(np.abs(batch.book_dirty_from_yield(book, ys) - batch.dirty_from_yield(dense, ys))) < 1e-10
    targets = batch.dirty_from_yield(dense, ys)
    assert np.max(np.abs(batch.book_yield_from_dirty(book, targets) - ys)) < 1e-11


def test_batch_invalid_lanes_are_nan_not_crash(universe):
    ws = [cb.maturity for _, _, cb, _ in universe[:6]]
    pk = batch.pack(ws, [cb.frequency for _, _, cb, _ in universe[:6]], [False] * 6)
    targets = np.array([100.0, -5.0, np.nan, np.inf, 1e300, 95.0])
    y = batch.yield_from_dirty(pk, targets)
    assert np.isfinite(y[0]) and np.isfinite(y[5])
    assert np.all(np.isnan(y[1:5]))


def test_determinism(universe, cals):
    """Recompiling from the term sheet reproduces bit-identical cash flows."""
    for b, s, cb, _ in universe[:120]:
        again = compile_bond(build_schedule(Bond.from_dict(b.to_dict()), cals), cb.settle)
        assert again == cb


def test_order_independence(universe):
    """fsum makes the price independent of cash-flow ordering (bit-exact)."""
    from bond_engine.cashflows import Workout
    for _, _, cb, y in universe[:150]:
        w = cb.maturity
        rev = Workout(w.label, w.workout_date, w.amounts[::-1], w.times[::-1], w.pay_dates[::-1])
        assert dirty_from_yield(w, y, cb.frequency) == dirty_from_yield(rev, y, cb.frequency)
