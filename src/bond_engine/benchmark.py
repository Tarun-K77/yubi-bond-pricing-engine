"""Micro/macro benchmarks: compile throughput, scalar latency percentiles,
vectorised throughput and batch-vs-scalar speed-up. Results are JSON so CI
can diff them run-over-run."""
from __future__ import annotations

import json
import math
import os
import platform
import random
import statistics
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np

from . import batch
from .cashflows import compile_bond
from .dates import CalendarRegistry, HolidayCalendar
from .datagen import generate
from .engine import load_bonds
from .errors import BondEngineError
from .pricing import dirty_from_yield, yield_from_dirty
from .schedule import build_schedule


def _pct(xs: List[float], p: float) -> float:
    s = sorted(xs)
    k = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return s[k]


def run_benchmark(n_bonds: int = 5000, seed: int = 11, repeats: int = 5) -> Dict:
    as_of = "2026-12-04T16:00:00"
    with tempfile.TemporaryDirectory() as td:
        generate(Path(td), n_bonds=n_bonds, seed=seed, as_of=as_of, rfq_per_bond=1)
        with open(Path(td) / "bonds.json", encoding="utf-8") as fh:
            raw = json.load(fh)
    bonds, _ = load_bonds(raw)
    cals = CalendarRegistry()
    cals.register(HolidayCalendar("IN", []))
    settle_base = datetime.fromisoformat(as_of).date()

    t0 = time.perf_counter()
    compiled = []
    for b in bonds.values():
        try:
            s = build_schedule(b, cals)
            settle = cals.get(b.calendar).add_business_days(settle_base, b.settlement_days)
            compiled.append(compile_bond(s, settle))
        except BondEngineError:
            pass
    t_compile = time.perf_counter() - t0

    rng = random.Random(seed)
    ys = np.array([rng.uniform(0.02, 0.14) for _ in compiled])
    ws = [c.maturity for c in compiled]
    freqs = [c.frequency for c in compiled]
    simp = [c.last_period_simple for c in compiled]
    packed = batch.pack(ws, freqs, simp)          # naive single dense block (baseline)
    book = batch.pack_book(ws, freqs, simp)       # length-bucketed production layout

    # scalar latency (per call)
    lat_p, lat_y = [], []
    targets = []
    for w, c, y in zip(ws, compiled, ys):
        t = time.perf_counter()
        d = dirty_from_yield(w, float(y), c.frequency, c.last_period_simple)
        lat_p.append(time.perf_counter() - t)
        targets.append(d)
        t = time.perf_counter()
        yield_from_dirty(w, d, c.frequency, c.last_period_simple)
        lat_y.append(time.perf_counter() - t)
    targets_np = np.array(targets)

    # batch throughput (best of repeats to suppress scheduler noise)
    bp, by, naive_p, naive_y = [], [], [], []
    for _ in range(repeats):
        t = time.perf_counter()
        batch.book_dirty_from_yield(book, ys)
        bp.append(time.perf_counter() - t)
        t = time.perf_counter()
        y_hat = batch.book_yield_from_dirty(book, targets_np)
        by.append(time.perf_counter() - t)
    for _ in range(2):
        t = time.perf_counter()
        batch.dirty_from_yield(packed, ys)
        naive_p.append(time.perf_counter() - t)
        t = time.perf_counter()
        batch.yield_from_dirty(packed, targets_np)
        naive_y.append(time.perf_counter() - t)
    max_err = float(np.nanmax(np.abs(y_hat - ys)))
    max_price_rel = float(np.max(np.abs(batch.book_dirty_from_yield(book, ys) - targets_np) / targets_np))
    n = len(compiled)
    return {
        "environment": {
            "python": sys.version.split()[0], "numpy": np.__version__,
            "platform": platform.platform(), "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "universe": {"bonds_generated": n_bonds, "bonds_compiled": n,
                     "avg_cashflows": round(float((packed.amounts > 0).sum(axis=1).mean()), 2),
                     "max_cashflows": int(packed.amounts.shape[1]), "seed": seed},
        "compile": {"total_ms": round(t_compile * 1e3, 2), "bonds_per_sec": round(n / t_compile, 1)},
        "scalar_price_from_yield_us": {"p50": round(_pct(lat_p, 50) * 1e6, 2), "p99": round(_pct(lat_p, 99) * 1e6, 2),
                                       "mean": round(statistics.fmean(lat_p) * 1e6, 2)},
        "scalar_yield_from_price_us": {"p50": round(_pct(lat_y, 50) * 1e6, 2), "p99": round(_pct(lat_y, 99) * 1e6, 2),
                                       "mean": round(statistics.fmean(lat_y) * 1e6, 2)},
        "batch_price_from_yield": {"best_ms": round(min(bp) * 1e3, 3), "prices_per_sec": round(n / min(bp), 0)},
        "batch_yield_from_price": {"best_ms": round(min(by) * 1e3, 3), "solves_per_sec": round(n / min(by), 0)},
        "speedup_vs_scalar_loop": {"price": round(sum(lat_p) / min(bp), 2), "yield": round(sum(lat_y) / min(by), 2)},
        "naive_dense_layout": {"padded_cells": int(packed.amounts.size), "bucketed_cells": book.padded_cells,
                               "price_ms": round(min(naive_p) * 1e3, 3), "yield_ms": round(min(naive_y) * 1e3, 3),
                               "bucketing_speedup_yield": round(min(naive_y) / min(by), 2)},
        "roundtrip_max_abs_yield_error": max_err,
        "batch_vs_scalar_max_rel_price_diff": max_price_rel,
    }
