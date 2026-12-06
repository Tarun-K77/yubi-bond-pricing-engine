"""Pricing engine: orchestrates term sheets + market data into analytics.

Pipeline (per snapshot):
  1. compile  - schedule + settlement cash flows per bond (memoised, immutable)
  2. target   - every quote is converted to target dirty prices (bid/mid/ask)
  3. solve    - ONE vectorised Newton solve for all yields (batch kernel)
  4. risk     - vectorised duration / convexity / DV01 / elasticity
  5. enrich   - scalar extras: yield-to-worst, Z-spread, demand-optimal offer
Each quote is fault-isolated: a bad bond yields an ERROR row, never a crash.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import batch
from .cashflows import CompiledBond, compile_bond
from .curve import ZeroCurve
from .dates import CalendarRegistry
from .elasticity import DemandModel
from .errors import BondEngineError, PricingError
from .marketdata import Quote, QuoteType
from .precision import round_half_even
from .pricing import curve_dirty, price_from_yield, yields_from_clean
from .schedule import Schedule, build_schedule
from .termsheet import Bond

RESULT_COLUMNS = [
    "bond_id", "status", "message", "quote_type", "trade_date", "settle_date",
    "accrued", "ex_coupon",
    "bid_clean", "mid_clean", "ask_clean", "mid_dirty",
    "bid_ytm", "mid_ytm", "ask_ytm", "ytw", "worst_workout",
    "z_spread_bp", "curve_dirty",
    "modified_duration", "macaulay_duration", "convexity", "dv01", "yield_elasticity",
    "demand_beta", "demand_price_elasticity", "demand_source",
    "offer_clean", "offer_yield", "markup_bp", "markup_binding", "expected_demand_ratio",
]


@dataclass(frozen=True)
class EngineConfig:
    min_markup: float = 0.0          # fraction of dirty price
    max_markup: float = 0.0050       # 50bp of price: policy ceiling
    compile_cache_size: int = 100_000


@dataclass
class _Work:
    quote: Quote
    cb: Optional[CompiledBond] = None
    targets: Tuple[float, float, float] = (math.nan, math.nan, math.nan)
    row: Dict[str, object] = field(default_factory=dict)
    error: Optional[str] = None


class PricingEngine:
    def __init__(self, bonds: Dict[str, Bond], calendars: CalendarRegistry,
                 curve: Optional[ZeroCurve] = None, demand: Optional[DemandModel] = None,
                 config: EngineConfig = EngineConfig()) -> None:
        self.bonds = dict(bonds)
        self.calendars = calendars
        self.curve = curve
        self.demand = demand
        self.config = config
        self._schedules: Dict[str, Schedule] = {}
        self._compiled: "OrderedDict[Tuple[str, date], CompiledBond]" = OrderedDict()

    # ------------------------------------------------------------------ compile layer
    def schedule(self, bond_id: str) -> Schedule:
        s = self._schedules.get(bond_id)
        if s is None:
            if bond_id not in self.bonds:
                raise PricingError(f"unknown bond {bond_id}")
            s = build_schedule(self.bonds[bond_id], self.calendars)
            self._schedules[bond_id] = s
        return s

    def settlement(self, bond_id: str, trade_date: date) -> date:
        b = self.bonds[bond_id]
        return self.calendars.get(b.calendar).add_business_days(trade_date, b.settlement_days)

    def compile(self, bond_id: str, settle: date) -> CompiledBond:
        key = (bond_id, settle)
        cb = self._compiled.get(key)
        if cb is not None:
            self._compiled.move_to_end(key)
            return cb
        cb = compile_bond(self.schedule(bond_id), settle)
        self._compiled[key] = cb
        if len(self._compiled) > self.config.compile_cache_size:
            self._compiled.popitem(last=False)
        return cb

    # ------------------------------------------------------------------ public API
    def analytics_from_yield(self, bond_id: str, settle: date, y: float) -> Dict[str, float]:
        cb = self.compile(bond_id, settle)
        clean, dirty, label = price_from_yield(cb, y)
        return {"clean": clean, "dirty": dirty, "accrued": cb.accrued, "workout": label}

    def analytics_from_clean(self, bond_id: str, settle: date, clean: float) -> Dict[str, float]:
        cb = self.compile(bond_id, settle)
        ytm, ytw, label = yields_from_clean(cb, clean)
        return {"ytm": ytm, "ytw": ytw, "workout": label, "accrued": cb.accrued}

    def price_quotes(self, quotes: Sequence[Quote], trade_date: date) -> List[Dict[str, str]]:
        work = [self._prepare(q, trade_date) for q in quotes]
        live = [w for w in work if w.error is None]
        if live:
            self._solve_batch(live)
        for w in live:
            if w.error is None:
                self._enrich(w)
        return [self._format(w, trade_date) for w in work]

    # ------------------------------------------------------------------ stages
    def _prepare(self, q: Quote, trade_date: date) -> _Work:
        w = _Work(q)
        try:
            settle = self.settlement(q.bond_id, trade_date)
            cb = self.compile(q.bond_id, settle)
            w.cb = cb
            sides = (q.bid, q.mid, q.ask)
            if q.quote_type is QuoteType.CLEAN_PRICE:
                w.targets = tuple(math.nan if v is None else v + cb.accrued for v in sides)  # type: ignore
            elif q.quote_type is QuoteType.YIELD:
                w.targets = tuple(math.nan if v is None else price_from_yield(cb, v)[1] for v in sides)  # type: ignore
            else:
                if self.curve is None:
                    raise PricingError("ZSPREAD quote but no curve loaded")
                w.targets = tuple(math.nan if v is None else
                                  curve_dirty(cb.maturity, self.curve, cb.settle, v * 1e-4)[0]
                                  for v in sides)  # type: ignore
            if not (math.isfinite(w.targets[1]) and w.targets[1] > 0):
                raise PricingError(f"non-positive dirty price {w.targets[1]:.6f}")
        except BondEngineError as exc:
            w.error = str(exc)
        except Exception as exc:  # fault isolation: never let one bond kill the batch
            w.error = f"INTERNAL: {type(exc).__name__}: {exc}"
        return w

    def _solve_batch(self, live: List[_Work]) -> None:
        book = batch.pack_book([w.cb.maturity for w in live], [w.cb.frequency for w in live],
                               [w.cb.last_period_simple for w in live])
        tg = np.array([w.targets for w in live], dtype=np.float64).reshape(-1, 3)
        ys = np.column_stack([batch.book_yield_from_dirty(book, tg[:, k]) for k in range(3)])
        mid_y = ys[:, 1]
        safe_y = np.where(np.isfinite(mid_y), mid_y, 0.0)
        rk = batch.book_risk(book, safe_y)
        for i, w in enumerate(live):
            if not math.isfinite(mid_y[i]):
                w.error = "NO_YIELD_SOLUTION: price outside attainable range"
                continue
            cb = w.cb
            w.row.update({
                "bid_ytm": ys[i, 0], "mid_ytm": ys[i, 1], "ask_ytm": ys[i, 2],
                "bid_clean": w.targets[0] - cb.accrued, "mid_clean": w.targets[1] - cb.accrued,
                "ask_clean": w.targets[2] - cb.accrued, "mid_dirty": w.targets[1],
                "modified_duration": rk["modified_duration"][i],
                "macaulay_duration": rk["macaulay_duration"][i],
                "convexity": rk["convexity"][i], "dv01": rk["dv01"][i],
                "yield_elasticity": rk["yield_elasticity"][i],
            })

        # ---- curve analytics: theoretical price + Z-spread, all lanes at once
        if self.curve is not None:
            cbook = batch.pack_curve_book([w.cb.maturity for w in live], [w.cb.settle for w in live],
                                          self.curve, book)
            theo = batch.book_curve_dirty(cbook, book, np.zeros(len(live)))
            zs = batch.book_zspread(cbook, book, tg[:, 1])
            for i, w in enumerate(live):
                if w.error is None:
                    w.row["curve_dirty"] = theo[i]
                    if math.isfinite(zs[i]):
                        w.row["z_spread_bp"] = zs[i] * 1e4
                    else:
                        w.row["message"] = "PARTIAL: z-spread outside [-50%, +1600%]"

        # ---- demand-optimal offer: scalar policy decision, vectorised offer-yield solve
        if self.demand is not None:
            offer = np.full(len(live), np.nan)
            for i, w in enumerate(live):
                if w.error is not None:
                    continue
                d = self.demand.decide_markup(w.cb.bond_id, w.targets[1], float(rk["modified_duration"][i]),
                                              self.config.min_markup, self.config.max_markup)
                offer[i] = d.offer_dirty
                w.row.update({
                    "demand_beta": d.beta, "demand_price_elasticity": d.price_elasticity,
                    "demand_source": d.source, "offer_clean": d.offer_dirty - w.cb.accrued,
                    "markup_bp": d.markup_fraction * 1e4, "markup_binding": d.binding,
                    "expected_demand_ratio": d.expected_demand_ratio,
                })
            offer_y = batch.book_yield_from_dirty(book, offer)
            for i, w in enumerate(live):
                if w.error is None and math.isfinite(offer_y[i]):
                    w.row["offer_yield"] = offer_y[i]

    def _enrich(self, w: _Work) -> None:
        """Scalar-only extras: yield-to-worst over call workouts (few bonds are callable)."""
        cb, row = w.cb, w.row
        try:
            if len(cb.workouts) > 1:
                _, ytw, label = yields_from_clean(cb, float(row["mid_clean"]))
            else:
                ytw, label = float(row["mid_ytm"]), "MATURITY"
            row["ytw"], row["worst_workout"] = ytw, label
        except BondEngineError as exc:
            row["message"] = f"PARTIAL: {exc}"

    def _format(self, w: _Work, trade_date: date) -> Dict[str, str]:
        q = w.quote
        out = {c: "" for c in RESULT_COLUMNS}
        out.update({"bond_id": q.bond_id, "quote_type": q.quote_type.value,
                    "trade_date": trade_date.isoformat()})
        if w.cb is not None:
            out["settle_date"] = w.cb.settle.isoformat()
            out["accrued"] = round_half_even(w.cb.accrued, 8)
            out["ex_coupon"] = str(w.cb.ex_coupon).upper()
        if w.error is not None:
            out["status"], out["message"] = "ERROR", w.error
            return out
        out["status"] = "OK"
        dp = {"bid_ytm": 10, "mid_ytm": 10, "ask_ytm": 10, "ytw": 10, "offer_yield": 10,
              "z_spread_bp": 4, "markup_bp": 4, "dv01": 8, "demand_beta": 4}
        for k, v in w.row.items():
            if isinstance(v, str):
                out[k] = v
            elif isinstance(v, (float, int, np.floating)):
                out[k] = round_half_even(float(v), dp.get(k, 8))
        return out


def load_bonds(raw: Sequence[dict]) -> Tuple[Dict[str, Bond], List[Tuple[str, str]]]:
    """Validates every term sheet; invalid or duplicate ids are rejected, not fatal."""
    bonds: Dict[str, Bond] = {}
    rejected: List[Tuple[str, str]] = []
    seen = set()
    for d in raw:
        bid = str(d.get("bond_id", "?")) if isinstance(d, dict) else "?"
        try:
            if not isinstance(d, dict):
                raise BondEngineError("term sheet is not an object")
            if bid in seen:
                raise BondEngineError(f"{bid}: duplicate bond_id")
            seen.add(bid)
            bonds[bid] = Bond.from_dict(d)
        except BondEngineError as exc:
            rejected.append((bid, str(exc)))
    return bonds, rejected
