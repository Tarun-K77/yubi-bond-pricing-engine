"""Pricing, yield solving, risk measures, callable / ex-coupon / simple-period conventions, curve."""
import math
from datetime import date, timedelta

import pytest

from bond_engine.curve import ZeroCurve
from bond_engine.errors import MarketDataError, PricingError
from bond_engine.pricing import (curve_dirty, dirty_from_yield, price_from_yield, risk, yield_from_dirty,
                                 yields_from_clean, z_spread)

from conftest import compiled, make_bond

D = date


class TestTextbookValues:
    def test_par_bond_on_coupon_date(self):
        for dc in ("30/360", "ACT/ACT ICMA"):
            cb = compiled(make_bond(day_count=dc, fixed_regular_coupons=True), D(2025, 1, 15))
            assert cb.accrued == 0.0
            assert dirty_from_yield(cb.maturity, 0.06, 2) == pytest.approx(100.0, abs=1e-11)

    def test_discount_bond_closed_form(self):
        # 5y 6% semi-annual at 8%: 3*a(10, 4%) + 100*v^10
        cb = compiled(make_bond(maturity_date="2030-01-15", fixed_regular_coupons=True), D(2025, 1, 15))
        v = 1.04 ** -10
        expected = 3 * (1 - v) / 0.04 + 100 * v
        assert dirty_from_yield(cb.maturity, 0.08, 2) == pytest.approx(expected, abs=1e-11)
        assert round(expected, 4) == 91.8891

    def test_zero_coupon(self):
        cb = compiled(make_bond(coupon_rate=0.0, frequency=1, day_count="ACT/365F"), D(2025, 1, 15))
        assert cb.accrued == 0.0 and len(cb.maturity.amounts) == 1
        assert dirty_from_yield(cb.maturity, 0.07, 1) == pytest.approx(100 / 1.07 ** 5, abs=1e-11)
        r = risk(cb.maturity, 0.07, 1)
        assert r.macaulay_duration == pytest.approx(5.0, abs=1e-12)  # zero: Macaulay = maturity

    def test_mid_period_accrued_30360(self):
        cb = compiled(make_bond(coupon_rate=0.0718), D(2025, 4, 1))
        assert cb.accrued == pytest.approx(7.18 * 76 / 360, abs=1e-12)  # Jan-15 -> Apr-1: 3*30 + (1-15) = 76 days


class TestYieldSolver:
    @pytest.mark.parametrize("y", [-0.02, 0.0, 1e-9, 0.035, 0.12, 0.5, 3.0])
    def test_roundtrip(self, y):
        cb = compiled(make_bond(), D(2025, 4, 1))
        p = dirty_from_yield(cb.maturity, y, 2)
        assert yield_from_dirty(cb.maturity, p, 2) == pytest.approx(y, abs=1e-12)

    @pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
    def test_rejects_bad_prices(self, bad):
        cb = compiled(make_bond(), D(2025, 4, 1))
        with pytest.raises(PricingError):
            yield_from_dirty(cb.maturity, bad, 2)

    def test_unattainable_price(self):
        cb = compiled(make_bond(), D(2025, 4, 1))
        with pytest.raises(PricingError):
            yield_from_dirty(cb.maturity, 1e15, 2)   # needs yield below the -90%*f floor

    def test_price_strictly_decreasing_and_convex(self):
        cb = compiled(make_bond(), D(2025, 4, 1))
        ys = [i / 1000 for i in range(-50, 400, 7)]
        ps = [dirty_from_yield(cb.maturity, y, 2) for y in ys]
        assert all(a > b for a, b in zip(ps, ps[1:]))
        assert all(risk(cb.maturity, y, 2).convexity > 0 for y in ys)


class TestRisk:
    def test_analytic_vs_finite_difference(self):
        cb = compiled(make_bond(day_count="ACT/ACT ICMA"), D(2025, 4, 1))
        w, y, h = cb.maturity, 0.071, 1e-5
        r = risk(w, y, 2)
        up, dn, mid = dirty_from_yield(w, y + h, 2), dirty_from_yield(w, y - h, 2), dirty_from_yield(w, y, 2)
        assert r.modified_duration == pytest.approx(-(up - dn) / (2 * h) / mid, rel=1e-8)
        assert r.convexity == pytest.approx((up - 2 * mid + dn) / (h * h) / mid, rel=1e-4)
        assert r.dv01 == pytest.approx((dn - up) / 2 * (1e-4 / h), rel=1e-7)
        assert r.yield_elasticity == pytest.approx(-r.modified_duration * y, rel=1e-12)
        assert r.macaulay_duration > r.modified_duration > 0


class TestConventions:
    def test_accrued_continuity_to_coupon(self):
        b = make_bond(day_count="ACT/365F")
        before = compiled(b, D(2025, 7, 14))
        on = compiled(b, D(2025, 7, 15))
        assert on.accrued == 0.0
        assert before.accrued == pytest.approx(before.current_coupon * 180 / 181, rel=1e-12)

    def test_ex_coupon(self):
        b = make_bond(ex_coupon_days=15, day_count="ACT/365F")
        cum = compiled(b, D(2025, 6, 29))   # payment 2025-07-15, ex-date 2025-06-30
        ex = compiled(b, D(2025, 6, 30))
        assert not cum.ex_coupon and ex.ex_coupon
        assert ex.accrued < 0
        assert ex.accrued == pytest.approx(-ex.current_coupon * 15 / 181, rel=1e-12)
        assert len(ex.maturity.amounts) == len(cum.maturity.amounts) - 1
        # dirty price drops by ~ the PV of the lost coupon across the ex-date
        drop = dirty_from_yield(cum.maturity, 0.06, 2) - dirty_from_yield(ex.maturity, 0.06, 2)
        assert drop == pytest.approx(cum.current_coupon, rel=0.01)

    def test_last_period_simple(self):
        b = make_bond(last_period_simple=True, maturity_date="2025-07-15")
        cb = compiled(b, D(2025, 4, 1))
        t = cb.maturity.times[0]
        expected = cb.maturity.amounts[0] / (1 + t * 0.05 / 2)
        assert dirty_from_yield(cb.maturity, 0.05, 2, True) == pytest.approx(expected, abs=1e-12)
        y = yield_from_dirty(cb.maturity, expected, 2, True)
        assert y == pytest.approx(0.05, abs=1e-12)

    def test_settlement_bounds(self):
        b = make_bond()
        with pytest.raises(PricingError):
            compiled(b, D(2019, 12, 31))
        with pytest.raises(PricingError):
            compiled(b, D(2030, 1, 15))
        cb = compiled(b, D(2020, 1, 15))     # settle on issue date is allowed
        assert cb.accrued == 0.0

    def test_amortizing_price_par(self):
        b = make_bond(amortization=[{"date": "2025-01-15", "amount": 50}], fixed_regular_coupons=True)
        cb = compiled(b, D(2022, 1, 15))
        # a par-coupon amortiser still prices at par of outstanding
        assert dirty_from_yield(cb.maturity, 0.06, 2) == pytest.approx(100.0, abs=1e-10)
        cb2 = compiled(b, D(2026, 1, 15))
        assert dirty_from_yield(cb2.maturity, 0.06, 2) == pytest.approx(50.0, abs=1e-10)


class TestCallable:
    def _bond(self):
        return make_bond(coupon_rate=0.08, calls=[{"date": "2026-01-15", "price": 101},
                                                  {"date": "2028-01-15", "price": 100}],
                         fixed_regular_coupons=True)

    def test_premium_bond_worst_is_call(self):
        cb = compiled(self._bond(), D(2025, 1, 15))
        assert len(cb.workouts) == 3
        ytm, ytw, label = yields_from_clean(cb, 108.0)
        assert ytw < ytm and label.startswith("CALL@")

    def test_discount_bond_worst_is_maturity(self):
        cb = compiled(self._bond(), D(2025, 1, 15))
        ytm, ytw, label = yields_from_clean(cb, 92.0)
        assert ytw == ytm and label == "MATURITY"

    def test_price_to_worst(self):
        cb = compiled(self._bond(), D(2025, 1, 15))
        clean, dirty, label = price_from_yield(cb, 0.05)
        assert dirty <= dirty_from_yield(cb.maturity, 0.05, 2) + 1e-12
        assert label != "MATURITY"

    def test_expired_calls_ignored(self):
        cb = compiled(self._bond(), D(2027, 3, 1))
        assert [w.label for w in cb.workouts] == ["MATURITY", "CALL@2028-01-15"]


class TestCurve:
    def _curve(self):
        return ZeroCurve.bootstrap_par(D(2025, 1, 15), [0.25, 0.5, 1, 2, 5, 10, 30],
                                       [0.05, 0.052, 0.054, 0.056, 0.06, 0.063, 0.066], 2)

    def test_bootstrap_reprices_par_instruments(self):
        c = self._curve()
        for T, y in [(1, 0.054), (2, 0.056), (5, 0.06), (10, 0.063), (30, 0.066)]:
            n = int(T * 2)
            pv = sum(y / 2 * c.df(k / 2) for k in range(1, n + 1)) + c.df(T)
            assert pv == pytest.approx(1.0, abs=1e-12)
        assert c.df(0.25) == pytest.approx(1 / (1 + 0.05 * 0.25), abs=1e-15)

    def test_df_monotone_and_extrapolation(self):
        c = self._curve()
        ts = [i / 4 for i in range(1, 200)]
        dfs = [c.df(t) for t in ts]
        assert all(a > b for a, b in zip(dfs, dfs[1:]))
        assert c.df(0) == 1.0

    def test_zspread_roundtrip_and_shift_equivalence(self):
        c = self._curve()
        cb = compiled(make_bond(), D(2025, 1, 15))
        p30 = curve_dirty(cb.maturity, c, cb.settle, 0.003)[0]
        assert z_spread(cb.maturity, c, cb.settle, p30) == pytest.approx(0.003, abs=1e-12)
        # a 30bp continuous z-spread == pricing off the curve shifted by 30bp
        assert curve_dirty(cb.maturity, c.shifted(30), cb.settle)[0] == pytest.approx(p30, rel=1e-12)

    @pytest.mark.parametrize("times,rates", [((), ()), ((1, 1), (0.05, 0.05)), ((1, 2), (0.05, float("nan"))),
                                             ((-1,), (0.05,)), ((1,), (5.0,))])
    def test_invalid_curve(self, times, rates):
        with pytest.raises(MarketDataError):
            ZeroCurve(D(2025, 1, 1), tuple(times), tuple(rates))

    def test_bootstrap_rejects_bad_tenor(self):
        with pytest.raises(MarketDataError):
            ZeroCurve.bootstrap_par(D(2025, 1, 1), [0.7], [0.05], 2)
        with pytest.raises(MarketDataError):
            ZeroCurve.bootstrap_par(D(2025, 1, 1), [1, 1], [0.05, 0.05], 2)
