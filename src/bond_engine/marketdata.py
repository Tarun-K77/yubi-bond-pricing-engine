"""Market-data ingestion with a strict, explainable validation gate.

Bad ticks never reach the pricer: each rejected row is returned with a
machine-readable reason code so operations can triage feeds.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


class QuoteType(str, Enum):
    CLEAN_PRICE = "CLEAN_PRICE"   # per 100 face
    YIELD = "YIELD"               # decimal, bond's compounding frequency
    ZSPREAD = "ZSPREAD"           # basis points over the zero curve


@dataclass(frozen=True)
class Quote:
    bond_id: str
    timestamp: datetime
    quote_type: QuoteType
    bid: Optional[float]
    ask: Optional[float]
    size: float
    seq: int

    @property
    def mid(self) -> float:
        if self.bid is not None and self.ask is not None:
            return 0.5 * (self.bid + self.ask)
        return self.bid if self.bid is not None else self.ask  # type: ignore[return-value]


@dataclass(frozen=True)
class Rejection:
    row: int
    bond_id: str
    reason: str
    detail: str


@dataclass(frozen=True)
class ValidationLimits:
    max_age: timedelta = timedelta(days=3)
    price_bounds: Tuple[float, float] = (0.01, 1000.0)
    yield_bounds: Tuple[float, float] = (-0.10, 1.00)
    spread_bounds_bp: Tuple[float, float] = (-500.0, 5000.0)
    max_rel_spread: float = 0.10   # (ask-bid)/mid for price quotes; fat-finger guard


def _num(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    s = raw.strip()
    if s == "":
        return None
    return float(s)  # may raise ValueError -> PARSE_ERROR; may yield nan/inf -> NON_FINITE


def read_quotes_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


def validate_quotes(rows: Iterable[Dict[str, str]], known_ids: Iterable[str], as_of: datetime,
                    limits: ValidationLimits = ValidationLimits()) -> Tuple[List[Quote], List[Rejection]]:
    """Returns (accepted latest quote per (bond, type) sorted deterministically, rejections)."""
    known = set(known_ids)
    rejected: List[Rejection] = []
    latest: Dict[Tuple[str, str], Quote] = {}

    for i, row in enumerate(rows, start=1):
        bid_id = (row.get("bond_id") or "").strip()

        def rej(reason: str, detail: str = "") -> None:
            rejected.append(Rejection(i, bid_id, reason, detail))

        try:
            ts = datetime.fromisoformat((row.get("timestamp") or "").strip())
            qt = QuoteType((row.get("quote_type") or "").strip().upper())
            bid = _num(row.get("bid"))
            ask = _num(row.get("ask"))
            size = _num(row.get("size")) or 0.0
            seq = int((row.get("seq") or str(i)).strip())
        except (ValueError, TypeError) as exc:
            rej("PARSE_ERROR", str(exc))
            continue
        if ts.tzinfo is not None:
            ts = ts.replace(tzinfo=None) - (ts.utcoffset() or timedelta(0))
        if bid_id not in known:
            rej("UNKNOWN_BOND")
            continue
        if bid is None and ask is None:
            rej("EMPTY_QUOTE")
            continue
        if any(v is not None and not math.isfinite(v) for v in (bid, ask, size)):
            rej("NON_FINITE")
            continue
        if size < 0:
            rej("NEGATIVE_SIZE")
            continue
        if ts > as_of:
            rej("FUTURE_TIMESTAMP", f"{ts} > as_of {as_of}")
            continue
        if as_of - ts > limits.max_age:
            rej("STALE", f"age {as_of - ts}")
            continue
        lo, hi = {
            QuoteType.CLEAN_PRICE: limits.price_bounds,
            QuoteType.YIELD: limits.yield_bounds,
            QuoteType.ZSPREAD: limits.spread_bounds_bp,
        }[qt]
        if any(v is not None and not (lo <= v <= hi) for v in (bid, ask)):
            rej("OUT_OF_BOUNDS", f"[{lo}, {hi}]")
            continue
        if bid is not None and ask is not None:
            # prices: bid <= ask. yields/spreads: bid (buyer's) yield >= ask yield.
            crossed = bid > ask if qt is QuoteType.CLEAN_PRICE else bid < ask
            if crossed:
                rej("CROSSED", f"bid={bid} ask={ask}")
                continue
            if qt is QuoteType.CLEAN_PRICE and (ask - bid) / (0.5 * (ask + bid)) > limits.max_rel_spread:
                rej("WIDE_MARKET", f"bid={bid} ask={ask}")
                continue
        q = Quote(bid_id, ts, qt, bid, ask, size, seq)
        key = (bid_id, qt.value)
        prev = latest.get(key)
        if prev is None or (q.timestamp, q.seq) > (prev.timestamp, prev.seq):
            if prev is not None:
                rejected.append(Rejection(-1, bid_id, "SUPERSEDED", f"seq {prev.seq} replaced by {q.seq}"))
            latest[key] = q
        else:
            rej("SUPERSEDED", f"older than seq {prev.seq}")

    # One quote per bond: CLEAN_PRICE > YIELD > ZSPREAD precedence (most direct observable first).
    precedence = {QuoteType.CLEAN_PRICE: 0, QuoteType.YIELD: 1, QuoteType.ZSPREAD: 2}
    best: Dict[str, Quote] = {}
    for q in latest.values():
        cur = best.get(q.bond_id)
        if cur is None or precedence[q.quote_type] < precedence[cur.quote_type]:
            best[q.bond_id] = q
    accepted = sorted(best.values(), key=lambda q: q.bond_id)
    rejected.sort(key=lambda r: (r.bond_id, r.row, r.reason))
    return accepted, rejected
