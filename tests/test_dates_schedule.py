"""Calendars, business-day conventions and coupon schedule generation."""
from datetime import date

import pytest

from bond_engine import CalendarRegistry, HolidayCalendar
from bond_engine.dates import BusinessDayConvention as BDC, add_months
from bond_engine.errors import TermSheetError
from bond_engine.schedule import build_schedule

from conftest import make_bond

D = date


class TestAddMonths:
    def test_leap_rules_match_stdlib(self):
        import calendar
        from bond_engine.dates import days_in_month, is_leap
        for y in range(1890, 2410):
            assert is_leap(y) == calendar.isleap(y)
            for m in range(1, 13):
                assert days_in_month(y, m) == calendar.monthrange(y, m)[1]

    def test_clip_and_eom(self):
        assert add_months(D(2026, 1, 31), 1) == D(2026, 2, 28)
        assert add_months(D(2024, 1, 31), 1) == D(2024, 2, 29)
        assert add_months(D(2023, 2, 28), 6, eom=True) == D(2023, 8, 31)
        assert add_months(D(2023, 2, 28), 6, eom=False) == D(2023, 8, 28)
        assert add_months(D(2024, 2, 29), 12) == D(2025, 2, 28)
        assert add_months(D(2026, 3, 15), -15) == D(2024, 12, 15)


class TestCalendar:
    def test_adjustments(self):
        cal = HolidayCalendar("X")
        sat_month_end = D(2026, 10, 31)          # Saturday
        assert cal.adjust(sat_month_end, BDC.FOLLOWING) == D(2026, 11, 2)
        assert cal.adjust(sat_month_end, BDC.MODIFIED_FOLLOWING) == D(2026, 10, 30)
        sun_month_start = D(2026, 11, 1)
        assert cal.adjust(sun_month_start, BDC.PRECEDING) == D(2026, 10, 30)
        assert cal.adjust(sun_month_start, BDC.MODIFIED_PRECEDING) == D(2026, 11, 2)
        assert cal.adjust(sat_month_end, BDC.UNADJUSTED) == sat_month_end
        assert cal.adjust(D(2026, 12, 4), BDC.FOLLOWING) == D(2026, 12, 4)  # business day untouched

    def test_holidays_from_data(self, cals):
        india = cals.get("IN")
        assert not india.is_business_day(D(2026, 1, 26))          # Republic Day (Monday)
        assert india.adjust(D(2026, 1, 26), BDC.FOLLOWING) == D(2026, 1, 27)
        # Thursday 2026-12-24 + 1 business day skips Christmas (Fri) and the weekend
        assert india.add_business_days(D(2026, 12, 24), 1) == D(2026, 12, 28)
        assert india.add_business_days(D(2026, 12, 5), 0) == D(2026, 12, 7)   # T+0 on Saturday rolls

    def test_bad_calendars(self):
        with pytest.raises(TermSheetError):
            HolidayCalendar("ALL", weekend=range(7))
        with pytest.raises(TermSheetError):
            CalendarRegistry().get("NOPE")
        with pytest.raises(ValueError):
            HolidayCalendar("X").add_business_days(D(2026, 1, 1), -1)


class TestSchedule:
    def test_regular_semiannual(self):
        b = make_bond(fixed_regular_coupons=True, coupon_rate=0.0718)
        s = build_schedule(b, CalendarRegistry())
        assert len(s.periods) == 20
        assert all(p.is_regular for p in s.periods)
        assert all(p.coupon == pytest.approx(3.59, abs=1e-12) for p in s.periods)
        assert s.periods[0].accrual_start == b.issue_date and s.periods[-1].accrual_end == b.maturity_date
        assert s.periods[-1].principal == 100.0

    def test_short_front_stub(self):
        b = make_bond(issue_date="2020-03-10", day_count="ACT/ACT ICMA")
        s = build_schedule(b, CalendarRegistry())
        first = s.periods[0]
        assert first.accrual_end == D(2020, 7, 15) and not first.is_regular
        assert first.year_fraction == pytest.approx(127 / 182 / 2, abs=1e-15)
        assert all(p.is_regular for p in s.periods[1:])

    def test_long_front_stub(self):
        b = make_bond(issue_date="2020-03-10", day_count="ACT/ACT ICMA", stub="LONG_FRONT")
        s = build_schedule(b, CalendarRegistry())
        first = s.periods[0]
        assert first.accrual_end == D(2021, 1, 15)
        assert first.year_fraction == pytest.approx(127 / 182 / 2 + 0.5, abs=1e-15)
        assert first.coupon > s.periods[1].coupon

    def test_first_coupon_date(self):
        b = make_bond(issue_date="2020-02-01", first_coupon_date="2020-07-15")
        s = build_schedule(b, CalendarRegistry())
        assert s.periods[0].accrual_end == D(2020, 7, 15)

    def test_eom_rule(self):
        b = make_bond(issue_date="2023-02-28", maturity_date="2026-02-28", eom=True)
        ends = [p.accrual_end for p in build_schedule(b, CalendarRegistry()).periods]
        assert D(2025, 8, 31) in ends and D(2024, 2, 29) in ends
        b2 = make_bond(issue_date="2023-02-28", maturity_date="2026-02-28", eom=False)
        ends2 = [p.accrual_end for p in build_schedule(b2, CalendarRegistry()).periods]
        assert D(2025, 8, 28) in ends2

    def test_payment_dates_adjusted_accruals_not(self):
        b = make_bond(issue_date="2020-01-31", maturity_date="2026-10-31", business_day_convention="MODIFIED_FOLLOWING")
        last = build_schedule(b, CalendarRegistry()).periods[-1]
        assert last.accrual_end == D(2026, 10, 31) and last.payment_date == D(2026, 10, 30)

    def test_amortization_and_step_up(self):
        b = make_bond(amortization=[{"date": "2025-01-15", "amount": 30}, {"date": "2027-07-15", "amount": 30}],
                      coupon_steps=[{"effective": "2026-01-15", "rate": 0.08}], fixed_regular_coupons=True)
        s = build_schedule(b, CalendarRegistry())
        total_principal = sum(p.principal for p in s.periods)
        assert total_principal == pytest.approx(100.0, abs=1e-12)
        by_start = {p.accrual_start: p for p in s.periods}
        assert by_start[D(2025, 1, 15)].outstanding == 70.0
        assert by_start[D(2024, 7, 15)].outstanding == 100.0
        assert by_start[D(2026, 1, 15)].rate == 0.08 and by_start[D(2025, 7, 15)].rate == 0.06
        assert by_start[D(2028, 1, 15)].coupon == pytest.approx(0.08 * 40 / 2)

    @pytest.mark.parametrize("kw", [
        {"amortization": [{"date": "2025-03-01", "amount": 10}]},
        {"calls": [{"date": "2025-03-01", "price": 100}]},
    ])
    def test_principal_events_must_be_coupon_dates(self, kw):
        with pytest.raises(TermSheetError):
            build_schedule(make_bond(**kw), CalendarRegistry())

    @pytest.mark.parametrize("kw", [
        {"maturity_date": "2019-01-01"},
        {"frequency": 5},
        {"coupon_rate": -0.01},
        {"coupon_rate": float("nan")},
        {"redemption": 0},
        {"first_coupon_date": "2031-01-01"},
        {"amortization": [{"date": "2025-01-15", "amount": 60}, {"date": "2026-01-15", "amount": 40}]},
        {"amortization": [{"date": "2026-01-15", "amount": 10}, {"date": "2025-01-15", "amount": 10}]},
        {"calls": [{"date": "2025-01-15", "price": -1}]},
        {"coupon_steps": [{"effective": "2026-01-15", "rate": 0.07}, {"effective": "2025-01-15", "rate": 0.08}]},
        {"settlement_days": -1},
        {"day_count": "XYZ"},
        {"issue_date": "not-a-date"},
    ])
    def test_invalid_term_sheets_rejected(self, kw):
        with pytest.raises(TermSheetError):
            build_schedule(make_bond(**kw), CalendarRegistry())

    def test_unknown_calendar(self):
        with pytest.raises(TermSheetError):
            build_schedule(make_bond(calendar="MARS"), CalendarRegistry())
