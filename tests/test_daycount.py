"""Day-count conventions against ISDA 2006 / ISDA ACT/ACT memo reference values."""
from datetime import date

import pytest

from bond_engine.daycount import DayCount, icma_fraction, thirty_days, year_fraction
from bond_engine.errors import TermSheetError

D = date


class TestActActFamily:
    # ISDA "ACT/ACT" memo, example 1: regular semi-annual period spanning a leap year
    def test_isda_memo_regular_period(self):
        d1, d2 = D(2003, 11, 1), D(2004, 5, 1)
        assert year_fraction(DayCount.ACT_ACT_ISDA, d1, d2) == pytest.approx(61 / 365 + 121 / 366, abs=1e-15)
        assert round(year_fraction(DayCount.ACT_ACT_ISDA, d1, d2), 5) == 0.49772
        assert year_fraction(DayCount.ACT_ACT_ICMA, d1, d2, grid=[d1, d2], frequency=2) == 0.5
        assert round(year_fraction(DayCount.ACT_ACT_AFB, d1, d2), 5) == 0.49727

    # example 2: short first period, annual
    def test_isda_memo_short_first(self):
        d1, d2 = D(1999, 2, 1), D(1999, 7, 1)
        grid = [D(1998, 7, 1), D(1999, 7, 1)]
        assert round(year_fraction(DayCount.ACT_ACT_ICMA, d1, d2, grid=grid, frequency=1), 5) == 0.41096
        assert round(year_fraction(DayCount.ACT_ACT_ISDA, d1, d2), 5) == 0.41096
        assert round(year_fraction(DayCount.ACT_ACT_AFB, d1, d2), 5) == 0.41096

    # example 3: long first period, semi-annual -> notional periods
    def test_isda_memo_long_first(self):
        d1, d2 = D(2002, 8, 15), D(2003, 7, 15)
        grid = [D(2002, 7, 15), D(2003, 1, 15), D(2003, 7, 15)]
        assert round(year_fraction(DayCount.ACT_ACT_ICMA, d1, d2, grid=grid, frequency=2), 5) == 0.91576
        assert round(year_fraction(DayCount.ACT_ACT_ISDA, d1, d2), 5) == 0.91507

    def test_afb_whole_years(self):
        assert year_fraction(DayCount.ACT_ACT_AFB, D(2023, 2, 28), D(2029, 2, 28)) == 6.0
        # leap-day end date counts back to Feb-28 => exactly one whole year
        assert year_fraction(DayCount.ACT_ACT_AFB, D(2027, 2, 28), D(2028, 2, 29)) == 1.0
        # sub-year period containing Feb-29 uses a 366 denominator
        assert year_fraction(DayCount.ACT_ACT_AFB, D(2027, 3, 1), D(2028, 2, 29)) == 365 / 366

    def test_isda_multi_year(self):
        yf = year_fraction(DayCount.ACT_ACT_ISDA, D(2019, 7, 1), D(2024, 7, 1))
        assert yf == pytest.approx(184 / 365 + 4 + 182 / 366, abs=1e-14)

    def test_icma_requires_grid(self):
        with pytest.raises(TermSheetError):
            year_fraction(DayCount.ACT_ACT_ICMA, D(2020, 1, 1), D(2020, 6, 1))

    def test_icma_grid_must_span(self):
        with pytest.raises(TermSheetError):
            icma_fraction(D(2019, 1, 1), D(2020, 6, 1), [D(2020, 1, 1), D(2020, 7, 1)], 2)


class TestThirty360:
    @pytest.mark.parametrize("d1,d2,bond,e,eisda", [
        (D(2007, 1, 31), D(2007, 2, 28), 28, 28, 30),
        (D(2007, 2, 28), D(2007, 8, 31), 183, 182, 180),
        (D(2007, 1, 30), D(2007, 3, 31), 60, 60, 60),
        (D(2007, 1, 15), D(2007, 3, 31), 76, 75, 75),
        (D(2008, 2, 29), D(2008, 8, 31), 182, 181, 180),
        (D(2007, 8, 31), D(2008, 2, 29), 179, 179, 180),
    ])
    def test_reference_days(self, d1, d2, bond, e, eisda):
        assert thirty_days(DayCount.THIRTY_360, d1, d2) == bond
        assert thirty_days(DayCount.THIRTY_E_360, d1, d2) == e
        assert thirty_days(DayCount.THIRTY_E_360_ISDA, d1, d2) == eisda

    def test_30e360_isda_maturity_feb_exception(self):
        # Feb month-end is NOT moved to 30 when it is the maturity date
        assert thirty_days(DayCount.THIRTY_E_360_ISDA, D(2027, 8, 31), D(2028, 2, 29), maturity=D(2028, 2, 29)) == 179
        assert thirty_days(DayCount.THIRTY_E_360_ISDA, D(2027, 8, 31), D(2028, 2, 29)) == 180


class TestSimpleBases:
    def test_act360_act365(self):
        assert year_fraction(DayCount.ACT_360, D(2026, 1, 1), D(2026, 7, 1)) == 181 / 360
        assert year_fraction(DayCount.ACT_365F, D(2024, 1, 1), D(2025, 1, 1)) == 366 / 365


@pytest.mark.parametrize("conv", [c for c in DayCount if c is not DayCount.ACT_ACT_ICMA])
def test_antisymmetry_and_zero(conv):
    a, b = D(2021, 3, 17), D(2024, 11, 2)
    assert year_fraction(conv, a, a) == 0.0
    assert year_fraction(conv, b, a) == -year_fraction(conv, a, b)
    assert year_fraction(conv, a, b) > 0


@pytest.mark.parametrize("conv", [DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA])
def test_additivity(conv):
    a, b, c = D(2019, 5, 20), D(2020, 2, 29), D(2023, 12, 31)
    assert year_fraction(conv, a, b) + year_fraction(conv, b, c) == pytest.approx(year_fraction(conv, a, c), abs=1e-14)


def test_parse_aliases():
    assert DayCount.parse("act/365") is DayCount.ACT_365F
    assert DayCount.parse("ACT_ACT") is DayCount.ACT_ACT_ICMA
    assert DayCount.parse("30/360 US") is DayCount.THIRTY_360
    assert DayCount.parse("30e/360 isda") is DayCount.THIRTY_E_360_ISDA
    with pytest.raises(TermSheetError):
        DayCount.parse("BUS/252")
