"""End-to-end: sample snapshot, determinism, fault isolation, out-of-sample stress."""
import csv
import json
from datetime import datetime
from pathlib import Path

import pytest

from bond_engine.cli import main
from bond_engine.datagen import generate
from bond_engine.engine import RESULT_COLUMNS
from bond_engine.pipeline import run_snapshot

AS_OF = datetime(2026, 12, 4, 16, 0, 0)


def _rows(p: Path):
    with open(p, newline="", encoding="utf-8") as fh:
        return {r["bond_id"]: r for r in csv.DictReader(fh)}


@pytest.fixture(scope="module")
def sample(root, tmp_path_factory):
    out = tmp_path_factory.mktemp("sample")
    summary = run_snapshot(root / "src" / "data" / "sample", out, AS_OF, root / "src" / "data" / "calendars")
    return summary, _rows(out / "results.csv"), out


def test_sample_summary(sample):
    s, rows, out = sample
    assert s["term_sheets_rejected"] == 3                      # BAD-DATES, BAD-AMORT, BAD-FREQ
    assert s["quotes_error"] == 1 and rows["MATURED-2026"]["status"] == "ERROR"
    assert "matured" in rows["MATURED-2026"]["message"]
    assert set(s["quote_rejections_by_reason"]) >= {"CROSSED", "STALE", "UNKNOWN_BOND", "FUTURE_TIMESTAMP",
                                                    "NON_FINITE", "PARSE_ERROR", "OUT_OF_BOUNDS", "WIDE_MARKET",
                                                    "SUPERSEDED", "EMPTY_QUOTE"}
    with open(out / "results.csv", encoding="utf-8") as fh:
        assert fh.readline().strip().split(",") == RESULT_COLUMNS


def test_sample_values(sample):
    _, rows, _ = sample
    g = rows["IN-GSEC-718-2034"]
    assert g["settle_date"] == "2026-12-07" and g["accrued"] == "2.65261111"   # 133 30/360 days
    assert g["mid_clean"] == "100.44500000"                                   # latest valid quote (seq 1)
    ncd = rows["IN-NCD-875-2029"]
    assert ncd["mid_ytm"] == "0.0840000000"                                   # yield quote round-trips
    assert float(ncd["bid_ytm"]) > float(ncd["ask_ytm"])
    c = rows["IN-CALL-810-2032"]
    assert c["worst_workout"] == "CALL@2027-06-30" and float(c["ytw"]) < float(c["mid_ytm"])
    assert rows["EUR-300-2031"]["z_spread_bp"] == "60.0000"                   # z-spread quote round-trips
    for r in rows.values():
        if r["status"] == "OK":
            assert float(r["bid_clean"]) <= float(r["mid_clean"]) <= float(r["ask_clean"])
            assert 0 <= float(r["markup_bp"]) <= 50
            assert float(r["offer_clean"]) >= float(r["mid_clean"])
            assert float(r["offer_yield"]) <= float(r["mid_ytm"]) + 1e-12


def test_determinism_byte_identical(root, tmp_path):
    a = run_snapshot(root / "src" / "data" / "sample", tmp_path / "a", AS_OF, root / "src" / "data" / "calendars")
    b = run_snapshot(root / "src" / "data" / "sample", tmp_path / "b", AS_OF, root / "src" / "data" / "calendars")
    assert a["results_sha256"] == b["results_sha256"]
    assert (tmp_path / "a" / "rejections.csv").read_bytes() == (tmp_path / "b" / "rejections.csv").read_bytes()


def test_out_of_sample_stress_universe(root, tmp_path):
    info = generate(tmp_path / "d", n_bonds=600, seed=99, holidays_dir=root / "src" / "data" / "calendars")
    s = run_snapshot(tmp_path / "d", tmp_path / "o", AS_OF, root / "src" / "data" / "calendars")
    rows = _rows(tmp_path / "o" / "results.csv")
    assert s["bonds_loaded"] + s["term_sheets_rejected"] == 600
    assert sum(s["quote_rejections_by_reason"].values()) >= info["bad_quotes"]
    bad = [r for r in rows.values() if r["status"] != "OK"]
    assert len(bad) / len(rows) < 0.02, bad[:3]
    assert all(r["message"] for r in bad)                      # every failure is explained
    assert abs(s["demand_pooled_beta"] - info["true_beta"]) < 4 * s["demand_pooled_se"]


def test_garbage_inputs_do_not_crash(tmp_path, root):
    d = tmp_path / "g"
    d.mkdir()
    (d / "bonds.json").write_text(json.dumps([{"bond_id": "X"}, 5, {"bond_id": "Y", "issue_date": "2020-01-01",
                                                                    "maturity_date": "2030-01-01"}]))
    (d / "quotes.csv").write_text("bond_id,timestamp,quote_type,bid,ask,size,seq\n"
                                  "Y,2026-12-04T10:00:00,CLEAN_PRICE,1e-300,,1,1\n"
                                  "Y,2026-12-04T10:00:00,YIELD,0.9,0.8,1,2\n")
    (d / "curve.json").write_text('{"par_yields": [{"tenor": 0.7, "yield": 0.05}]}')
    s = run_snapshot(d, tmp_path / "o", AS_OF, root / "src" / "data" / "calendars")
    assert s["term_sheets_rejected"] == 2 and s["curve_error"]
    rows = _rows(tmp_path / "o" / "results.csv")
    assert rows["Y"]["status"] in ("OK", "ERROR")


def test_cli_run(root, tmp_path, capsys):
    assert main(["run", "--data", str(root / "src" / "data" / "sample"), "--out", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["quotes_ok"] == 13
