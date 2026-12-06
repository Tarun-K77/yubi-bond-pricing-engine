"""Zero curve (continuously compounded, ACT/365F clock) with par-yield bootstrap.

Interpolation is log-linear in discount factors (piecewise-flat forwards):
it is local (a quote moves only adjacent segments), arbitrage-free for
positive forwards, and has a closed form - no global spline solve.
"""
from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, Sequence, Tuple

import numpy as np

from .errors import MarketDataError
from .pricing import solve_monotone


@dataclass(frozen=True)
class ZeroCurve:
    ref_date: date
    times: Tuple[float, ...]
    zero_rates: Tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.times) == 0 or len(self.times) != len(self.zero_rates):
            raise MarketDataError("curve needs equal, non-empty times and rates")
        prev = 0.0
        for t, r in zip(self.times, self.zero_rates):
            if not (math.isfinite(t) and math.isfinite(r)):
                raise MarketDataError("curve contains non-finite node")
            if t <= prev:
                raise MarketDataError("curve times must be strictly increasing and > 0")
            if not (-0.2 < r < 2.0):
                raise MarketDataError(f"curve zero rate {r} outside sane range (-20%, 200%)")
            prev = t

    def time(self, d: date) -> float:
        return (d - self.ref_date).days / 365.0

    def _log_df(self, t: float) -> float:
        ts, rs = self.times, self.zero_rates
        if t <= 0.0:
            # before reference: extrapolate with the first zero rate (flat)
            return -rs[0] * t
        if t <= ts[0]:
            return -rs[0] * t
        if t >= ts[-1]:
            if len(ts) == 1:
                return -rs[0] * t
            fwd = (rs[-1] * ts[-1] - rs[-2] * ts[-2]) / (ts[-1] - ts[-2])
            return -rs[-1] * ts[-1] - fwd * (t - ts[-1])
        i = bisect_right(ts, t) - 1
        t0, t1 = ts[i], ts[i + 1]
        l0, l1 = -rs[i] * t0, -rs[i + 1] * t1
        w = (t - t0) / (t1 - t0)
        return l0 + w * (l1 - l0)

    def log_df_array(self, t: np.ndarray) -> np.ndarray:
        """Vectorised _log_df (identical interpolation/extrapolation rules)."""
        ts = np.asarray(self.times)
        ls = -np.asarray(self.zero_rates) * ts
        t = np.asarray(t, dtype=np.float64)
        out = np.interp(t, np.concatenate(([0.0], ts)), np.concatenate(([0.0], ls)))
        out = np.where(t <= 0.0, -self.zero_rates[0] * t, out)
        if len(ts) == 1:
            out = np.where(t >= ts[-1], -self.zero_rates[0] * t, out)
        else:
            fwd = (ls[-2] - ls[-1]) / (ts[-1] - ts[-2])
            out = np.where(t >= ts[-1], ls[-1] - fwd * (t - ts[-1]), out)
        return out

    def df(self, t: float) -> float:
        return math.exp(self._log_df(t))

    def zero(self, t: float) -> float:
        return self.zero_rates[0] if t <= 0 else -self._log_df(t) / t

    def shifted(self, bp: float) -> "ZeroCurve":
        return ZeroCurve(self.ref_date, self.times, tuple(r + bp * 1e-4 for r in self.zero_rates))

    # ------------------------------------------------------------------ construction
    @classmethod
    def bootstrap_par(cls, ref_date: date, tenors: Sequence[float], par_yields: Sequence[float],
                      frequency: int = 2) -> "ZeroCurve":
        """Exact bootstrap from par yields. Tenors < 1/f are treated as simple-rate
        deposits; longer tenors as par bonds paying y/f at k/f (k*f must be integral)."""
        pairs = sorted(zip(tenors, par_yields))
        if not pairs:
            raise MarketDataError("no curve instruments")
        times, rates = [], []
        for T, y in pairs:
            if not (math.isfinite(T) and math.isfinite(y)) or T <= 0:
                raise MarketDataError(f"bad curve instrument tenor={T} yield={y}")
            if times and abs(T - times[-1]) < 1e-12:
                raise MarketDataError(f"duplicate curve tenor {T}")
            if T < 1.0 / frequency - 1e-12:
                df = 1.0 / (1.0 + y * T)
                if df <= 0:
                    raise MarketDataError(f"deposit rate {y} invalid")
                times.append(T)
                rates.append(-math.log(df) / T)
                continue
            n = T * frequency
            if abs(n - round(n)) > 1e-9:
                raise MarketDataError(f"tenor {T} is not a multiple of 1/{frequency}")
            n = int(round(n))
            c = y / frequency

            def value(r: float, T=T, n=n, c=c):
                trial = cls(ref_date, tuple(times + [T]), tuple(rates + [r]))
                pv = math.fsum(c * trial.df(k / frequency) for k in range(1, n + 1)) + trial.df(T)
                # derivative wrt r is dominated by the final node; numeric slope is
                # only used as a Newton hint (bisection safeguard guarantees convergence)
                h = 1e-7
                trial2 = cls(ref_date, tuple(times + [T]), tuple(rates + [r + h]))
                pv2 = math.fsum(c * trial2.df(k / frequency) for k in range(1, n + 1)) + trial2.df(T)
                return pv, (pv2 - pv) / h

            r = solve_monotone(value, 1.0, -0.19, 1.99, y, f"bootstrap T={T}")
            times.append(T)
            rates.append(r)
        return cls(ref_date, tuple(times), tuple(rates))

    @classmethod
    def from_dict(cls, d: Dict[str, Any], default_ref: date) -> "ZeroCurve":
        ref = date.fromisoformat(d["ref_date"]) if d.get("ref_date") else default_ref
        try:
            if "par_yields" in d:
                pts = d["par_yields"]
                return cls.bootstrap_par(ref, [float(p["tenor"]) for p in pts],
                                         [float(p["yield"]) for p in pts], int(d.get("frequency", 2)))
            pts = d["zero_rates"]
            return cls(ref, tuple(float(p["tenor"]) for p in pts), tuple(float(p["rate"]) for p in pts))
        except (KeyError, TypeError, ValueError) as exc:
            raise MarketDataError(f"malformed curve: {exc!r}") from None
