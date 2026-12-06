"""Vectorised (NumPy) yield/price kernel for high-throughput workloads.

Layout: workouts are grouped into BUCKETS by cash-flow count (power-of-two
widths) and each bucket is a dense zero-padded [n_b, width] matrix. Without
bucketing a single 30y monthly bond (360 flows) would force every row of a
mostly-semi-annual book to 360 columns (~20x wasted FLOPs); with it the padding
overhead is bounded by 2x per row.

Solver: the same safeguarded Newton as the scalar path, applied lane-wise, with
ACTIVE-LANE COMPACTION - converged lanes are dropped from the working set so
late iterations only touch the few slow lanes. Per-lane results agree with the
scalar reference to ~1e-12 relative (verified by the invariant suite).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np

from .cashflows import Workout
from .pricing import MAX_ITER, PRICE_RTOL, YIELD_FLOOR_FRACTION


@dataclass(frozen=True)
class Packed:
    amounts: np.ndarray   # [n, m]
    times: np.ndarray     # [n, m]
    freq: np.ndarray      # [n]
    simple: np.ndarray    # [n] bool

    @property
    def n(self) -> int:
        return self.amounts.shape[0]

    def take(self, idx: np.ndarray) -> "Packed":
        return Packed(self.amounts[idx], self.times[idx], self.freq[idx], self.simple[idx])


@dataclass(frozen=True)
class Book:
    """Length-bucketed collection of Packed blocks + scatter indices."""
    buckets: Tuple[Packed, ...]
    index: Tuple[np.ndarray, ...]
    n: int

    @property
    def padded_cells(self) -> int:
        return int(sum(b.amounts.size for b in self.buckets))


def _dense(workouts: Sequence[Workout], freqs, simple, width: int) -> Packed:
    n = len(workouts)
    A = np.zeros((n, width), dtype=np.float64)
    T = np.zeros((n, width), dtype=np.float64)
    for i, w in enumerate(workouts):
        k = len(w.amounts)
        A[i, :k] = w.amounts
        T[i, :k] = w.times
    f = np.asarray(freqs, dtype=np.float64)
    s = np.array([bool(sp) and max(w.times) <= 1.0 for w, sp in zip(workouts, simple)], dtype=bool)
    return Packed(A, T, f, s)


def pack(workouts: Sequence[Workout], freqs: Sequence[int], simple: Sequence[bool]) -> Packed:
    """Single dense block (used for small sets and as the unbucketed baseline)."""
    width = max((len(w.amounts) for w in workouts), default=1)
    return _dense(workouts, freqs, simple, width)


def pack_book(workouts: Sequence[Workout], freqs: Sequence[int], simple: Sequence[bool]) -> Book:
    lengths = np.array([max(1, len(w.amounts)) for w in workouts], dtype=np.int64)
    widths = 1 << np.ceil(np.log2(lengths)).astype(np.int64) if len(lengths) else lengths
    buckets, index = [], []
    for wd in np.unique(widths):
        idx = np.flatnonzero(widths == wd)
        buckets.append(_dense([workouts[i] for i in idx], [freqs[i] for i in idx],
                              [simple[i] for i in idx], int(wd)))
        index.append(idx)
    return Book(tuple(buckets), tuple(index), len(workouts))


# ------------------------------------------------------------------ single-block kernels
def price_derivatives(p: Packed, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    A, T = p.amounts, p.times
    f = p.freq[:, None]
    yy = y[:, None]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        base = 1.0 + yy / f
        comp = A * np.power(base, -T)
        d1c = -comp * T / (f * base)
        d2c = comp * T * (T + 1.0) / (f * f * base * base)
        if p.simple.any():
            den = 1.0 + T * yy / f
            simp = A / den
            d1s = -simp * (T / f) / den
            d2s = 2.0 * simp * (T / f) ** 2 / (den * den)
            mask = p.simple[:, None]
            comp = np.where(mask, simp, comp)
            d1c = np.where(mask, d1s, d1c)
            d2c = np.where(mask, d2s, d2c)
    return comp.sum(axis=1), d1c.sum(axis=1), d2c.sum(axis=1)


def _price_and_slope(p: Packed, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    A, T = p.amounts, p.times
    f = p.freq[:, None]
    yy = y[:, None]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        base = 1.0 + yy / f
        comp = A * np.power(base, -T)
        d1c = -comp * T / (f * base)
        if p.simple.any():
            den = 1.0 + T * yy / f
            simp = A / den
            mask = p.simple[:, None]
            comp = np.where(mask, simp, comp)
            d1c = np.where(mask, -simp * (T / f) / den, d1c)
    return comp.sum(axis=1), d1c.sum(axis=1)


def dirty_from_yield(p: Packed, y: np.ndarray) -> np.ndarray:
    A, T = p.amounts, p.times
    yv = np.asarray(y, dtype=np.float64)[:, None]
    f = p.freq[:, None]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        out = A * np.power(1.0 + yv / f, -T)
        if p.simple.any():
            out = np.where(p.simple[:, None], A / (1.0 + T * yv / f), out)
    return out.sum(axis=1)


def yield_from_dirty(p: Packed, target: np.ndarray) -> np.ndarray:
    """Lane-wise safeguarded Newton. Lanes without a solution return NaN."""
    target = np.asarray(target, dtype=np.float64)
    n = p.n
    lo = -YIELD_FLOOR_FRACTION * p.freq
    if p.simple.any():
        tmax = p.times.max(axis=1)
        lo = np.where(p.simple, np.maximum(lo, -p.freq / np.maximum(tmax, 1e-12) * YIELD_FLOOR_FRACTION), lo)
    hi = np.ones(n)
    valid = np.isfinite(target) & (target > 0)
    valid &= dirty_from_yield(p, lo) > target
    for _ in range(11):  # expand hi up to 1024
        need = valid & (dirty_from_yield(p, hi) > target)
        if not need.any():
            break
        hi = np.where(need, hi * 2.0, hi)
    valid &= dirty_from_yield(p, hi) <= target

    y0 = np.where((lo < 0.05) & (0.05 < hi), 0.05, 0.5 * (lo + hi))
    return _solve_lanes(p, _price_and_slope, target, lo, hi, y0, valid)


def _solve_lanes(state, fn, target, lo, hi, x0, valid) -> np.ndarray:
    """Generic lane-wise safeguarded Newton for strictly DECREASING fn(state, x)
    -> (value, slope), bracket lo/hi per lane. ``state.take(idx)`` must subset
    lanes; converged lanes are compacted out of the working set."""
    n = target.shape[0]
    result = np.full(n, np.nan)
    tol = PRICE_RTOL * np.maximum(1.0, np.abs(target))
    act = np.flatnonzero(valid)                 # global ids of the working set
    sub = state.take(act)
    s_y, s_lo, s_hi, s_t, s_tol = x0[act], lo[act], hi[act], target[act], tol[act]
    for _ in range(MAX_ITER):
        if act.size == 0:
            break
        P, dP = fn(sub, s_y)
        diff = P - s_t
        conv = np.abs(diff) <= s_tol
        s_lo = np.where(diff > 0, s_y, s_lo)
        s_hi = np.where(diff <= 0, s_y, s_hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = s_y - diff / dP
        bad = ~np.isfinite(newton) | (newton <= s_lo) | (newton >= s_hi) | (dP >= 0)
        y_new = np.where(bad, 0.5 * (s_lo + s_hi), newton)
        width_ok = s_hi - s_lo <= 4 * np.spacing(np.maximum(np.maximum(np.abs(s_lo), np.abs(s_hi)), 1e-300))
        stall = (y_new == s_y) | width_ok
        fin_y = np.where(conv, s_y, y_new)
        done = conv | stall
        if done.any():
            result[act[done]] = fin_y[done]
            keep = ~done
            act = act[keep]
            s_y, s_lo, s_hi, s_t, s_tol = y_new[keep], s_lo[keep], s_hi[keep], s_t[keep], s_tol[keep]
            sub = sub.take(np.flatnonzero(keep))
        else:
            s_y = y_new
    return result


def risk(p: Packed, y: np.ndarray) -> Dict[str, np.ndarray]:
    P, d1, d2 = price_derivatives(p, y)
    mod = -d1 / P
    return {
        "dirty": P,
        "modified_duration": mod,
        "macaulay_duration": mod * (1.0 + y / p.freq),
        "convexity": d2 / P,
        "dv01": -d1 * 1e-4,
        "yield_elasticity": d1 * y / P,
    }


# ------------------------------------------------------------------ curve / Z-spread lanes
@dataclass(frozen=True)
class CurvePacked:
    """Per-lane forward-discounted amounts D = CF * DF(t_pay)/DF(t_settle) and
    accrual horizons tau = t_pay - t_settle (ACT/365F), zero padded."""
    disc: np.ndarray
    tau: np.ndarray

    def take(self, idx: np.ndarray) -> "CurvePacked":
        return CurvePacked(self.disc[idx], self.tau[idx])


def _curve_price_and_slope(c: CurvePacked, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    with np.errstate(over="ignore", invalid="ignore"):
        v = c.disc * np.exp(-z[:, None] * c.tau)
    return v.sum(axis=1), (-c.tau * v).sum(axis=1)


def pack_curve_book(workouts: Sequence[Workout], settles, curve, book: "Book") -> Tuple[CurvePacked, ...]:
    out = []
    ref = curve.ref_date
    for b, idx in zip(book.buckets, book.index):
        width = b.amounts.shape[1]
        tp = np.zeros((len(idx), width))
        ts = np.empty(len(idx))
        for r, i in enumerate(idx):
            w = workouts[i]
            tp[r, :len(w.pay_dates)] = [(d - ref).days / 365.0 for d in w.pay_dates]
            ts[r] = (settles[i] - ref).days / 365.0
        mask = b.amounts != 0.0
        tau = np.where(mask, tp - ts[:, None], 0.0)
        logdf = curve.log_df_array(tp) - curve.log_df_array(ts)[:, None]
        disc = np.where(mask, b.amounts * np.exp(logdf), 0.0)
        out.append(CurvePacked(disc, tau))
    return tuple(out)


def book_curve_dirty(cbook: Tuple[CurvePacked, ...], book: "Book", z: np.ndarray) -> np.ndarray:
    out = np.empty(book.n)
    for c, idx in zip(cbook, book.index):
        out[idx] = _curve_price_and_slope(c, np.asarray(z, dtype=np.float64)[idx])[0]
    return out


def book_zspread(cbook: Tuple[CurvePacked, ...], book: "Book", target: np.ndarray) -> np.ndarray:
    target = np.asarray(target, dtype=np.float64)
    out = np.empty(book.n)
    for c, idx in zip(cbook, book.index):
        t = target[idx]
        m = len(idx)
        lo, hi = np.full(m, -0.5), np.ones(m)
        valid = np.isfinite(t) & (t > 0) & (_curve_price_and_slope(c, lo)[0] > t)
        for _ in range(4):
            need = valid & (_curve_price_and_slope(c, hi)[0] > t)
            if not need.any():
                break
            hi = np.where(need, hi * 2.0, hi)
        valid &= _curve_price_and_slope(c, hi)[0] <= t
        out[idx] = _solve_lanes(c, _curve_price_and_slope, t, lo, hi, np.zeros(m), valid)
    return out


# ------------------------------------------------------------------ book-level (bucketed) API
def book_dirty_from_yield(book: Book, y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    out = np.empty(book.n)
    for b, idx in zip(book.buckets, book.index):
        out[idx] = dirty_from_yield(b, y[idx])
    return out


def book_yield_from_dirty(book: Book, target: np.ndarray) -> np.ndarray:
    target = np.asarray(target, dtype=np.float64)
    out = np.empty(book.n)
    for b, idx in zip(book.buckets, book.index):
        out[idx] = yield_from_dirty(b, target[idx])
    return out


def book_risk(book: Book, y: np.ndarray) -> Dict[str, np.ndarray]:
    y = np.asarray(y, dtype=np.float64)
    keys = ("dirty", "modified_duration", "macaulay_duration", "convexity", "dv01", "yield_elasticity")
    out = {k: np.empty(book.n) for k in keys}
    for b, idx in zip(book.buckets, book.index):
        r = risk(b, y[idx])
        for k in keys:
            out[k][idx] = r[k]
    return out
