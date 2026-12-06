"""Arbitrary-precision reference pricer and publication rounding.

The production path runs in IEEE-754 binary64 with exactly-rounded summation.
This module re-prices in 50-significant-digit decimal arithmetic so the test
suite can PROVE the float path's error bound rather than assume it. It also
owns the single rounding policy for published numbers (banker's rounding on
the shortest round-trip decimal representation), so outputs are byte-stable.
"""
from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Optional

from .cashflows import Workout


def dirty_from_yield_decimal(w: Workout, y: float, f: int, simple: bool = False, prec: int = 50) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = prec
        yd = Decimal(y)          # exact binary value of the float input
        fd = Decimal(f)
        total = Decimal(0)
        use_simple = simple and max(w.times) <= 1.0
        for a, t in zip(w.amounts, w.times):
            ad, td = Decimal(a), Decimal(t)
            if use_simple:
                total += ad / (1 + td * yd / fd)
            else:
                total += ad * (1 + yd / fd) ** (-td)
        return +total


def round_half_even(x: Optional[float], dp: int) -> Optional[str]:
    """Publication rounding -> string. None/NaN stay empty (never silently 0)."""
    if x is None or x != x:
        return ""
    q = Decimal(1).scaleb(-dp)
    out = Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_EVEN)
    if out == 0:
        out = abs(out)  # no "-0.000000"
    return format(out, "f")
