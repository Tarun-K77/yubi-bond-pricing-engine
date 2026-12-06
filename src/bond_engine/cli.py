"""Command line: ``python -m bond_engine {run,generate,bench,demo}``."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from .benchmark import run_benchmark
from .datagen import generate
from .pipeline import run_snapshot

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "src" / "data"


def _print(obj) -> None:
    print(json.dumps(obj, indent=2))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bond_engine", description="High-precision bond pricing engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="price a market-data snapshot")
    r.add_argument("--data", type=Path, default=DATA / "sample")
    r.add_argument("--out", type=Path, default=REPO / "output" / "sample")
    r.add_argument("--as-of", default="2026-12-04T16:00:00")
    r.add_argument("--calendars", type=Path, default=DATA / "calendars")

    g = sub.add_parser("generate", help="write a seeded synthetic universe")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--n", type=int, default=500)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--as-of", default="2026-12-04T16:00:00")

    b = sub.add_parser("bench", help="throughput / latency benchmark")
    b.add_argument("--n", type=int, default=5000)
    b.add_argument("--out", type=Path, default=REPO / "output" / "benchmark.json")

    d = sub.add_parser("demo", help="end-to-end: sample run + stress universe + benchmark")
    d.add_argument("--n", type=int, default=5000)

    a = ap.parse_args(argv)
    if a.cmd == "run":
        _print(run_snapshot(a.data, a.out, datetime.fromisoformat(a.as_of), a.calendars))
    elif a.cmd == "generate":
        _print(generate(a.out, a.n, a.seed, a.as_of, holidays_dir=DATA / "calendars"))
    elif a.cmd == "bench":
        res = run_benchmark(a.n)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        _print(res)
    else:
        cal = DATA / "calendars"
        out = REPO / "output"
        print("== 1/3 sample snapshot ==")
        _print(run_snapshot(DATA / "sample", out / "sample",
                            datetime.fromisoformat("2026-12-04T16:00:00"), cal))
        print("== 2/3 out-of-sample stress universe (seed 2026, 5% corrupt ticks) ==")
        _print(generate(out / "stress_data", a.n, 2026, holidays_dir=cal))
        _print(run_snapshot(out / "stress_data", out / "stress",
                            datetime.fromisoformat("2026-12-04T16:00:00"), cal))
        print("== 3/3 benchmark ==")
        res = run_benchmark(a.n)
        (out / "benchmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        _print(res)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
