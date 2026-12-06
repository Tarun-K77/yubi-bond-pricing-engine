"""Seeded synthetic universe generator for stress / out-of-sample evaluation.

Produces term sheets spanning every supported convention, internally
consistent quotes (priced by the engine from a hidden "true" yield) plus a
controlled fraction of corrupt ticks, a par curve, and demand (RFQ) data
drawn from a known elasticity so the estimator can be checked for recovery.
Same seed => byte-identical files.
"""
from __future__ import annotations

import csv
import json
import math
import random
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List

from .dates import CalendarRegistry, add_months
from .daycount import DayCount
from .errors import BondEngineError
from .pricing import price_from_yield
from .schedule import build_schedule
from .cashflows import compile_bond
from .termsheet import Bond

DAY_COUNTS = [d.value for d in DayCount]
BDCS = ["FOLLOWING", "MODIFIED_FOLLOWING", "PRECEDING", "MODIFIED_PRECEDING", "UNADJUSTED"]


def _bond(rng: random.Random, i: int, as_of: date) -> Dict:
    freq = rng.choice([1, 2, 2, 2, 4, 12])
    months = 12 // freq
    tenor_m = rng.choice([6, 12, 24, 36, 60, 84, 120, 180, 360])
    age_m = rng.randint(0, max(1, tenor_m - 2))
    issue = as_of - timedelta(days=int(age_m * 30.4) + rng.randint(0, 20))
    maturity = add_months(issue, tenor_m) + timedelta(days=rng.choice([0, 0, 0, 3, 17]))
    if maturity <= as_of + timedelta(days=10):
        maturity = as_of + timedelta(days=40 + rng.randint(0, 400))
    zero = rng.random() < 0.08
    d: Dict = {
        "bond_id": f"SYN{i:06d}",
        "issue_date": issue.isoformat(),
        "maturity_date": maturity.isoformat(),
        "coupon_rate": 0.0 if zero else round(rng.uniform(0.005, 0.13), 4),
        "frequency": freq,
        "day_count": rng.choice(DAY_COUNTS),
        "stub": rng.choice(["SHORT_FRONT", "SHORT_FRONT", "LONG_FRONT"]),
        "eom": rng.random() < 0.7,
        "calendar": rng.choice(["WEEKENDS", "IN"]),
        "business_day_convention": rng.choice(BDCS),
        "settlement_days": rng.choice([0, 1, 1, 2]),
        "ex_coupon_days": rng.choice([0, 0, 0, 7, 15]),
        "fixed_regular_coupons": rng.random() < 0.3,
        "last_period_simple": rng.random() < 0.2,
    }
    if not zero and rng.random() < 0.15:
        d["coupon_steps"] = [{"effective": add_months(issue, max(months, tenor_m // 2)).isoformat(),
                              "rate": round(d["coupon_rate"] + rng.choice([0.005, 0.01, -0.0025]), 4)}]
    return d


def _attach_schedule_features(rng: random.Random, d: Dict, cals: CalendarRegistry) -> Dict:
    """Amortisation / calls must sit on coupon dates: derive them from the schedule."""
    try:
        s = build_schedule(Bond.from_dict(d), cals)
    except BondEngineError:
        return d
    ends = [p.accrual_end for p in s.periods[:-1]]
    if len(ends) >= 4 and rng.random() < 0.15:
        picks = ends[len(ends) // 2::max(1, len(ends) // 4)][:3]
        d["amortization"] = [{"date": e.isoformat(), "amount": 20.0} for e in picks]
    if len(ends) >= 3 and rng.random() < 0.2:
        cd = ends[-max(1, len(ends) // 3):][:3]
        d["calls"] = [{"date": e.isoformat(), "price": round(101.0 - k * 0.5, 2)} for k, e in enumerate(cd)]
    return d


def generate(out_dir: Path, n_bonds: int = 500, seed: int = 7, as_of: str = "2026-12-04T16:00:00",
             bad_quote_rate: float = 0.05, rfq_per_bond: int = 12, holidays_dir: Path = None) -> Dict:
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    asof_dt = datetime.fromisoformat(as_of)
    asof_d = asof_dt.date()
    cals = CalendarRegistry.from_directory(holidays_dir)
    if "IN" not in cals.names():
        cals = CalendarRegistry()
        from .dates import HolidayCalendar
        cals.register(HolidayCalendar("IN", []))

    bonds = [_attach_schedule_features(rng, _bond(rng, i, asof_d), cals) for i in range(n_bonds)]
    with open(out_dir / "bonds.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(bonds, fh, indent=1, sort_keys=True)

    curve = {"ref_date": asof_d.isoformat(), "frequency": 2, "par_yields": [
        {"tenor": t, "yield": round(0.062 + 0.006 * math.log1p(t) + rng.uniform(-5e-4, 5e-4), 6)}
        for t in (0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30)]}
    with open(out_dir / "curve.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(curve, fh, indent=1, sort_keys=True)

    true_beta = 1500.0   # dlnQ/dy: +10bp pick-up => +16% demand
    qrows: List[Dict] = []
    rrows: List[Dict] = []
    seq = 0
    for d in bonds:
        b = Bond.from_dict(d)
        y_true = round(0.065 + rng.uniform(-0.02, 0.05), 6)
        try:
            s = build_schedule(b, cals)
            settle = cals.get(b.calendar).add_business_days(asof_d, b.settlement_days)
            cb = compile_bond(s, settle)
            clean = price_from_yield(cb, y_true)[0]
        except BondEngineError:
            clean = 100.0
        half = rng.uniform(0.02, 0.25)
        kind = rng.random()
        ts = asof_dt - timedelta(minutes=rng.randint(1, 600))
        seq += 1
        if kind < 0.6:
            row = {"quote_type": "CLEAN_PRICE", "bid": round(clean - half, 6), "ask": round(clean + half, 6)}
        elif kind < 0.85:
            hy = half / 1e3
            row = {"quote_type": "YIELD", "bid": round(y_true + hy, 8), "ask": round(y_true - hy, 8)}
        else:
            z = rng.uniform(20, 300)
            row = {"quote_type": "ZSPREAD", "bid": round(z + 2, 4), "ask": round(z - 2, 4)}
        row.update({"bond_id": b.bond_id, "timestamp": ts.isoformat(), "size": rng.choice([1, 5, 10, 25]),
                    "seq": seq})
        qrows.append(row)
        # demand observations around fair value with known beta and bond fixed effect
        alpha = rng.uniform(1.0, 4.0)
        for _ in range(rfq_per_bond):
            pick = rng.uniform(-0.0015, 0.0025)
            q = math.exp(alpha + true_beta * pick + rng.gauss(0, 0.35))
            rrows.append({"bond_id": b.bond_id, "fair_yield": y_true, "offered_yield": round(y_true + pick, 8),
                          "quantity": round(q, 6)})

    # adversarial ticks
    n_bad = int(len(qrows) * bad_quote_rate)
    ids = [r["bond_id"] for r in qrows]
    for k in range(n_bad):
        seq += 1
        base = {"bond_id": rng.choice(ids), "timestamp": (asof_dt - timedelta(minutes=5)).isoformat(),
                "size": 1, "seq": seq, "quote_type": "CLEAN_PRICE", "bid": 99.0, "ask": 99.5}
        mode = k % 7
        if mode == 0:
            base.update(bid=101.0, ask=100.0)                                # crossed
        elif mode == 1:
            base.update(bid="nan", ask="")                                   # non-finite
        elif mode == 2:
            base.update(timestamp=(asof_dt - timedelta(days=30)).isoformat())  # stale
        elif mode == 3:
            base.update(bond_id="GHOST-" + str(k))                           # unknown
        elif mode == 4:
            base.update(bid=-5.0, ask=1.0)                                   # out of bounds
        elif mode == 5:
            base.update(timestamp=(asof_dt + timedelta(hours=1)).isoformat())  # look-ahead
        else:
            base.update(bid="abc")                                           # parse error
        qrows.append(base)
    rng.shuffle(qrows)

    fields = ["bond_id", "timestamp", "quote_type", "bid", "ask", "size", "seq"]
    with open(out_dir / "quotes.csv", "w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        wr.writeheader()
        for r in qrows:
            wr.writerow({k: r.get(k, "") for k in fields})
    with open(out_dir / "rfq.csv", "w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["bond_id", "offered_yield", "fair_yield", "quantity"],
                            lineterminator="\n")
        wr.writeheader()
        wr.writerows(rrows)
    return {"bonds": len(bonds), "quotes": len(qrows), "bad_quotes": n_bad, "rfq": len(rrows),
            "true_beta": true_beta, "as_of": as_of}
