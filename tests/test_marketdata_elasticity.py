"""Market-data validation gate and demand-elasticity estimator."""
import math
import random
from datetime import datetime

import pytest

from bond_engine.elasticity import DemandModel, DemandObservation
from bond_engine.marketdata import QuoteType, validate_quotes
from bond_engine.precision import round_half_even

AS_OF = datetime(2026, 12, 4, 16, 0, 0)


def row(**kw):
    base = {"bond_id": "A", "timestamp": "2026-12-04T15:00:00", "quote_type": "CLEAN_PRICE",
            "bid": "99.0", "ask": "99.5", "size": "10", "seq": "1"}
    base.update({k: str(v) for k, v in kw.items()})
    return base


class TestQuoteValidation:
    @pytest.mark.parametrize("kw,reason", [
        ({"bond_id": "ZZZ"}, "UNKNOWN_BOND"),
        ({"bid": "", "ask": ""}, "EMPTY_QUOTE"),
        ({"bid": "nan"}, "NON_FINITE"),
        ({"ask": "inf"}, "NON_FINITE"),
        ({"bid": "x"}, "PARSE_ERROR"),
        ({"timestamp": "yesterday"}, "PARSE_ERROR"),
        ({"quote_type": "VOL"}, "PARSE_ERROR"),
        ({"timestamp": "2026-12-04T16:00:01"}, "FUTURE_TIMESTAMP"),
        ({"timestamp": "2026-11-01T10:00:00"}, "STALE"),
        ({"bid": "-1"}, "OUT_OF_BOUNDS"),
        ({"bid": "100", "ask": "99"}, "CROSSED"),
        ({"quote_type": "YIELD", "bid": "0.05", "ask": "0.06"}, "CROSSED"),
        ({"quote_type": "YIELD", "bid": "3.0", "ask": "0.06"}, "OUT_OF_BOUNDS"),
        ({"bid": "50", "ask": "99"}, "WIDE_MARKET"),
        ({"size": "-3"}, "NEGATIVE_SIZE"),
    ])
    def test_rejections(self, kw, reason):
        acc, rej = validate_quotes([row(**kw)], ["A"], AS_OF)
        assert acc == [] and [r.reason for r in rej] == [reason]

    def test_locked_and_one_sided_accepted(self):
        acc, rej = validate_quotes([row(bid="99", ask="99")], ["A"], AS_OF)
        assert len(acc) == 1 and acc[0].mid == 99.0 and not rej
        acc, _ = validate_quotes([row(bid="", ask="99.2")], ["A"], AS_OF)
        assert acc[0].mid == 99.2

    def test_latest_wins_regardless_of_file_order(self):
        rows = [row(seq=5, timestamp="2026-12-04T15:10:00", bid="98", ask="98.5"),
                row(seq=3, timestamp="2026-12-04T15:20:00", bid="99", ask="99.5"),
                row(seq=4, timestamp="2026-12-04T15:20:00", bid="99.1", ask="99.6")]
        for order in (rows, rows[::-1]):
            acc, rej = validate_quotes(order, ["A"], AS_OF)
            assert acc[0].seq == 4 and sum(r.reason == "SUPERSEDED" for r in rej) == 2

    def test_precedence_and_timezone(self):
        rows = [row(quote_type="YIELD", bid="0.07", ask="0.069"),
                row(quote_type="CLEAN_PRICE", timestamp="2026-12-04T20:00:00+05:30")]  # = 14:30 UTC
        acc, rej = validate_quotes(rows, ["A"], AS_OF)
        assert acc[0].quote_type is QuoteType.CLEAN_PRICE and not rej


def _obs(rng, beta, n_bonds=40, per=25, correlated=False):
    out = []
    for b in range(n_bonds):
        alpha = rng.uniform(0, 4)
        center = (alpha - 2) * 0.001 if correlated else 0.0   # confounder: big-demand bonds offered wider
        for _ in range(per):
            pick = center + rng.uniform(-0.0015, 0.0025)
            q = math.exp(alpha + beta * pick + rng.gauss(0, 0.3))
            out.append(DemandObservation(f"B{b}", 0.07 + pick, 0.07, q))
    return out


class TestDemand:
    def test_recovers_true_beta(self):
        m = DemandModel().fit(_obs(random.Random(1), 1500.0))
        assert abs(m.pooled.beta - 1500.0) < 3 * m.pooled.std_err
        assert m.pooled.t_stat > 10

    def test_fixed_effects_remove_confounding(self):
        obs = _obs(random.Random(2), 1500.0, correlated=True)
        m = DemandModel().fit(obs)
        assert abs(m.pooled.beta - 1500.0) < 3 * m.pooled.std_err
        # naive pooled OLS (no fixed effects) is biased upward by the confounder
        xs = [o.pickup for o in obs]
        ys = [math.log(o.quantity) for o in obs]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        naive = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        assert naive > m.pooled.beta + 200

    def test_shrinkage_and_order_independence(self):
        rng = random.Random(3)
        obs = _obs(rng, 1500.0)
        obs += [DemandObservation("THIN", 0.07 + p, 0.07, math.exp(1 + 5000 * p)) for p in (0.0, 0.001, 0.002)]
        m1 = DemandModel(shrinkage_k=30).fit(obs)
        m2 = DemandModel(shrinkage_k=30).fit(list(reversed(obs)))
        b1, src = m1.beta_for("THIN")
        assert src == "SHRUNK" and m1.pooled.beta < b1 < 5000
        assert b1 == m2.beta_for("THIN")[0] and m1.pooled.beta == m2.pooled.beta
        assert m1.beta_for("NEVER-SEEN") == (m1.pooled.beta, "POOLED")

    def test_markup_policy_invariants(self):
        m = DemandModel().fit(_obs(random.Random(4), 1500.0))
        prev = 0.0
        for dur in (0.5, 1, 2, 4, 6, 8):
            d = m.decide_markup("B0", 100.0, dur, 0.0, 0.0050)
            assert 0.0 <= d.markup_fraction <= 0.0050                    # hard policy band
            assert d.offer_dirty >= 100.0                                # never sell below fair
            assert d.markup_fraction >= prev                             # longer duration -> less elastic
            assert d.price_elasticity == pytest.approx(-d.beta / dur)
            prev = d.markup_fraction
        assert m.decide_markup("B0", 100.0, 50.0, 0.0, 0.0050).binding == "CAP"

    def test_no_signal_falls_back_to_floor(self):
        rng = random.Random(5)
        noise = [DemandObservation(f"N{b}", 0.07 + rng.uniform(-0.001, 0.001), 0.07, math.exp(rng.gauss(2, 1)))
                 for b in range(3) for _ in range(5)]
        m = DemandModel().fit(noise)
        d = m.decide_markup("N0", 100.0, 3.0, 0.0002, 0.005)
        assert d.binding == "NO_SIGNAL" and d.markup_fraction == 0.0002
        perverse = DemandModel().fit(_obs(random.Random(6), -1500.0))
        assert perverse.decide_markup("B0", 100.0, 3.0).binding == "NO_SIGNAL"

    def test_bad_observations_dropped(self):
        obs = _obs(random.Random(7), 1500.0, n_bonds=5)
        obs += [DemandObservation("X", math.nan, 0.07, 10), DemandObservation("X", 0.07, 0.07, -1),
                DemandObservation("X", 0.07, 0.07, 0)]
        m = DemandModel().fit(obs)
        assert m.rejected == 3 and "X" not in m.per_bond


@pytest.mark.parametrize("x,dp,out", [(0.125, 2, "0.12"), (0.375, 2, "0.38"), (2.675, 2, "2.68"),
                                      (-1e-12, 6, "0.000000"), (None, 2, ""), (float("nan"), 2, ""),
                                      (100.0, 4, "100.0000")])
def test_round_half_even(x, dp, out):
    assert round_half_even(x, dp) == out
