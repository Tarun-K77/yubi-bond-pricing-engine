"""End-to-end snapshot run: load -> validate -> price -> publish (+ audit summary)."""
from __future__ import annotations

import csv
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from .curve import ZeroCurve
from .dates import CalendarRegistry
from .elasticity import DemandModel, read_demand_csv
from .engine import RESULT_COLUMNS, EngineConfig, PricingEngine, load_bonds
from .errors import BondEngineError
from .marketdata import ValidationLimits, read_quotes_csv, validate_quotes


def run_snapshot(data_dir: Path, out_dir: Path, as_of: datetime,
                 calendars_dir: Optional[Path] = None, config: EngineConfig = EngineConfig()) -> Dict:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    cal_dir = calendars_dir or (data_dir / "calendars")
    calendars = CalendarRegistry.from_directory(cal_dir)

    with open(data_dir / "bonds.json", encoding="utf-8") as fh:
        raw_bonds = json.load(fh)
    bonds, bond_rejects = load_bonds(raw_bonds if isinstance(raw_bonds, list) else [])

    curve = None
    curve_error = None
    if (data_dir / "curve.json").exists():
        try:
            with open(data_dir / "curve.json", encoding="utf-8") as fh:
                curve = ZeroCurve.from_dict(json.load(fh), as_of.date())
        except (BondEngineError, ValueError) as exc:
            curve_error = str(exc)

    demand = None
    if (data_dir / "rfq.csv").exists():
        demand = DemandModel().fit(read_demand_csv(data_dir / "rfq.csv"))

    engine = PricingEngine(bonds, calendars, curve, demand, config)
    # schedule-level validation (needs calendars) before any quote is priced
    for bid in sorted(bonds):
        try:
            engine.schedule(bid)
        except BondEngineError as exc:
            bond_rejects.append((bid, str(exc)))
            del engine.bonds[bid]
    t_load = time.perf_counter()

    quotes, quote_rejects = validate_quotes(read_quotes_csv(data_dir / "quotes.csv"),
                                            engine.bonds.keys(), as_of, ValidationLimits())
    rows = engine.price_quotes(quotes, as_of.date())
    t_price = time.perf_counter()

    res_path = out_dir / "results.csv"
    with open(res_path, "w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=RESULT_COLUMNS, lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    with open(out_dir / "rejections.csv", "w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["kind", "row", "bond_id", "reason", "detail"])
        for bid, msg in sorted(bond_rejects):
            wr.writerow(["TERM_SHEET", "", bid, "INVALID_TERM_SHEET", msg])
        for r in quote_rejects:
            wr.writerow(["QUOTE", r.row, r.bond_id, r.reason, r.detail])

    digest = hashlib.sha256(res_path.read_bytes()).hexdigest()
    ok = sum(1 for r in rows if r["status"] == "OK")
    reasons: Dict[str, int] = {}
    for r in quote_rejects:
        reasons[r.reason] = reasons.get(r.reason, 0) + 1
    pooled = demand.pooled if demand else None
    summary = {
        "as_of": as_of.isoformat(),
        "bonds_loaded": len(engine.bonds),
        "term_sheets_rejected": len(bond_rejects),
        "quotes_priced": len(rows),
        "quotes_ok": ok,
        "quotes_error": len(rows) - ok,
        "quote_rejections_by_reason": dict(sorted(reasons.items())),
        "curve": None if curve is None else {"nodes": len(curve.times), "ref_date": curve.ref_date.isoformat()},
        "curve_error": curve_error,
        "demand_pooled_beta": None if pooled is None else round(pooled.beta, 4),
        "demand_pooled_se": None if pooled is None else round(pooled.std_err, 4),
        "demand_observations": None if pooled is None else pooled.n,
        "results_sha256": digest,
        "timing_ms": {"load_validate": round((t_load - t0) * 1e3, 2),
                      "price": round((t_price - t_load) * 1e3, 2)},
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2)
    return summary
