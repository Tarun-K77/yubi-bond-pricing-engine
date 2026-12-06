**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Tarun Koteru

**Institution & Roll Identifier:** Vellore Institute of Technology (VIT) | 23BDS0103

**GitHub Repository Link:** https://github.com/Tarun-K77/yubi-bond-pricing-engine

**Target Commit Hash:** 644a8eece8b9191958a04656e21958d8b0194840

## 1. Problem Definition
Turn term sheets and noisy market data into exact, reproducible prices, yields and risk. One wrong day-count or stub rule misprices every trade. The engine also models how investor demand responds to price, to recommend offer levels.

## 2. Solution Approach with Use Case
1. **Ingest:** term sheets (JSON), quotes (price, yield or Z-spread), par curve, RFQ history, holiday calendars (data, not code).
2. **Gate:** invalid term sheets and bad ticks (10 reason codes) are rejected with explanations before pricing.
3. **Compile:** schedule → settlement → accrued interest → cash flows for maturity and every call (memoised).
4. **Solve:** one vectorised pass computes bid/mid/ask YTM, duration, convexity, DV01, Z-spread and the demand-optimal offer.
5. **Publish:** `results.csv`, `rejections.csv`, and `summary.json` with a SHA-256 of the results.

*Use case:* a desk prices 5,000 bonds in 0.8 s, ops sees which feed broke, and sales gets an offer bounded by policy.

*Trade-off:* binary64 with exactly-rounded `fsum`, proven against a 50-digit decimal reference, instead of slow decimal arithmetic in production.

## 3. User Interface
A CLI (`run | generate | bench | demo`). Every output row carries `status`/`message`; nothing fails silently.

## 4. System Architecture & Technical Approach
- **Price:** `P(y) = Σ CFᵢ(1+y/f)^(−tᵢ)`, where tᵢ counts coupon periods on a quasi-coupon grid using DSC/E of the bond's basis. Optional simple discounting in the final period.
- **Conventions:** 8 day counts (ACT/360, ACT/365F, ACT/ACT ISDA/ICMA/AFB, 30/360, 30E/360, 30E/360 ISDA), ICMA stubs, end-of-month rule, 5 business-day conventions, ex-coupon, amortisation, step-ups, calls (YTW).
- **Solver:** safeguarded Newton (bisects when a step leaves the bracket). It always converges within a bounded number of iterations.
- **Throughput:** workouts are bucketed by cash-flow count (≤2× padding); vectorised Newton drops converged lanes.
- **Curve:** exact par bootstrap with log-linear discount factors; Z-spread is vectorised.
- **Demand elasticity:** `ln Q = αᵢ + β(y_offer − y_fair)`, fitted by fixed-effects OLS. Then ε_P = −β/D_mod, and the Lerner-optimal markup is `m* = D_mod/β`, clamped to a policy band. Per-bond β is shrunk towards the pooled β.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed and tested over 400 random bonds × 4 settlement dates:
- price strictly falls as yield rises, with positive convexity
- yield→price→yield round-trip error < 1e-11
- principal is conserved; the schedule is contiguous
- accrued interest lies within ±coupon and is negative only when ex-coupon
- dirty = clean + accrued
- YTW ≤ YTM
- float vs 50-digit decimal, and batch vs scalar: relative error < 1e-12
- order-independent; output byte-identical (SHA-256 matches across Python 3.10 and 3.12)
- offer ≥ fair price; markup ≤ cap

Edge cases: leap days, Feb end-of-month, settlement on a coupon date, on issue, or after maturity, zero-coupon, negative and 300% yields, unattainable prices, NaN/inf, crossed, stale, look-ahead, timezone-shifted and fat-finger quotes, corrupt term sheets and curves, and missing or perverse demand signals. Compiled objects are immutable, so they are safe to share across threads.

## 6. Empirical Benchmarks
Windows 11, 16 CPUs, CPython 3.12.10, NumPy 2.2.6, single thread; seeded 5,000 bonds (15.8 average, 357 maximum cash flows).

| Metric | Result |
|---|---|
| Scalar price / yield latency, p50 (p99) | 2.0 µs (46 µs) / 13 µs (368 µs) |
| Batch price-from-yield | 4.45 M/s (20× scalar loop) |
| Batch yield solve | 375 K/s (12× scalar loop) |
| Bucketing vs naive dense layout | 1.79 M → 110 K cells; 40.7× faster |
| Full pipeline, 5,000 quotes (15 K yield solves + Z + offers) | 0.81 s |
| Max round-trip yield error | 7.5e-13 |
| Demand β recovery (truth 1500, 60 K observations) | 1500.06 ± 1.29 |
| Corrupt ticks rejected / pricing errors | 250/250 / 0 |

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** buckets spend ≤2× memory for SIMD throughput; immutable caches trade RAM for zero recomputation; one process keeps output deterministic.
- **At 10×:** pure-Python schedule compilation (about 12 s for 50 K bonds) becomes the bottleneck. Fix: cache schedules by term-sheet hash (they don't depend on settlement date), compile in a process pool, and persist compiled cash flows. The NumPy kernel is single-threaded; shard buckets across cores or port it to Rust with a fixed reduction order. Scalar YTW becomes extra batch lanes.

## 8. AI Assistance Audit Log
_Tools:_ Claude (Anthropic) via Claude Code.
1. **Non-deterministic estimator:** OLS moments were summed in dict-insertion order, so reversed input changed β̂ in the last bit (`…349 ≠ …3486`). The order-independence test caught it. *Fix:* sorted keys plus `math.fsum`.
2. **"Vectorised" path 5× slower than scalar:** every bond was padded to 357 columns; the benchmark exposed it. *Fix:* length bucketing and lane compaction (40×).
3. **Wrong hand calculation:** the AI "corrected" a 30/360 test expectation from 76 to 46 days; the engine was right ((4−1)·30 + (1−15) = 76). *Lesson:* derive expected values from the spec, not the code.
