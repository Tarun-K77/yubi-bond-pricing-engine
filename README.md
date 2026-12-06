# Yubi Challenge – Problem 1: High-Precision Bond Pricing Engine

**Candidate:** Tarun Koteru · VIT · 23BDS0103 · [github.com/Tarun-K77/yubi-bond-pricing-engine](https://github.com/Tarun-K77/yubi-bond-pricing-engine)

A deterministic, high-throughput bond pricing engine. It handles market data validation, complex term-sheet conventions, all major day-count fractions, cash-flow schedules with stubs, amortisation and calls, a bootstrapped curve with Z-spreads, and a **price elasticity of demand** model that turns RFQ history into policy-bounded offer prices.

* **139 automated tests** (unit, edge-case, property/invariant) run in about 3 s.
* **Byte-identical output.** The SHA-256 of `results.csv` matches across runs and across Python 3.10 and 3.12.
* **4.45 M prices/s and 375 K yield solves/s** on one core. A full 5,000-quote snapshot prices in 0.8 s.

---

## 1. One-command run

```bash
docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine
```
This builds an image with every dependency pinned and then:
1. runs the full test suite (it fails fast if any invariant breaks),
2. prices the hand-built **sample snapshot** in `src/data/sample/`,
3. generates and prices an **out-of-sample stress universe** of 5,000 random term sheets with 5% corrupt ticks,
4. runs the **benchmark** and prints JSON.

Total runtime is about 10–20 s, well inside the 3-minute limit. To keep the result files, mount a folder:
`docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/output:/app/output" yubi-bond-engine`.

### Repository layout (as required by the challenge)
```
yubi-bond-pricing-engine/
├── README.md          # this file: execution flow and run commands
├── SUBMISSION.md      # technical write-up (challenge template, ≤800 words)
├── Dockerfile         # production container, pinned interpreter + dependencies
├── pyproject.toml     # pinned dependency manifest
├── src/
│   ├── bond_engine/   # the engine (modules listed in section 2)
│   └── data/          # sample evaluation data + holiday calendars
└── tests/             # unit, edge-case and invariant suites
```

### Without Docker (CPython 3.10–3.13)
```bash
python -m venv .venv
.venv/bin/pip install --no-deps numpy==2.2.6 pytest==8.3.4 iniconfig==2.0.0 packaging==24.2 pluggy==1.5.0
PYTHONPATH=src .venv/bin/python -m pytest -q
PYTHONPATH=src .venv/bin/python -m bond_engine demo
```
On Windows PowerShell, use `.venv\Scripts\...` and `$env:PYTHONPATH="src"`.

Individual commands (with `PYTHONPATH=src`):
```bash
python -m bond_engine run --data src/data/sample --out output/sample --as-of 2026-12-04T16:00:00
python -m bond_engine generate --out /tmp/universe --n 20000 --seed 42
python -m bond_engine run --data /tmp/universe --out /tmp/out
python -m bond_engine bench --n 20000
python -m pytest -q
```

---

## 2. Architectural execution flow

```
 bonds.json ──► Term-sheet validation ──► Schedule builder ──────────┐  (memoised per bond)
               (termsheet.py)             (schedule.py: backward     │
                                          generation, quasi-coupon   │
 calendars/*.csv ──► CalendarRegistry ──► grid, stubs, BDC, amort,   │
                     (dates.py)           calls)                     ▼
                                                           Settlement compiler (cashflows.py)
 quotes.csv ──► Market-data gate ──► latest valid quote    accrued / ex-coupon / workouts
               (marketdata.py:        per bond             (maturity + each call), t_i in
               10 reason codes)            │               coupon periods, pay dates
                                           ▼                         │
 curve.json ──► ZeroCurve.bootstrap ─► target dirty prices ◄─────────┘
               (curve.py)              (clean+AI | yield→price | curve+Z)
                                           │
                                           ▼
                        Vectorised kernel (batch.py): length-bucketed book,
                        lane-wise safeguarded Newton → bid/mid/ask YTM,
                        duration, convexity, DV01, yield-elasticity, Z-spread
                                           │
 rfq.csv ──► DemandModel (elasticity.py) ──┤ fixed-effects β, shrinkage,
                                           │ Lerner markup m* = D/β ∈ [floor, cap]
                                           ▼
                        Scalar extras: yield-to-worst across call workouts
                                           │
                                           ▼
               results.csv · rejections.csv · summary.json (+ SHA-256 of results)
```

Design principles:
* **One source of conventions.** Both pricers, scalar and batch, consume the same immutable `CompiledBond`, so they cannot disagree about a day count.
* **Fault isolation.** A bad term sheet, quote or curve produces an explained `ERROR`/`PARTIAL` row or a rejection. It never crashes the batch.
* **Determinism.** Every sum uses exactly-rounded `math.fsum`, so results don't depend on order. Published numbers use banker's rounding on the shortest round-trip decimal. No wall-clock time, randomness or hash-order dependence appears in the pricing path (`PYTHONHASHSEED=0` in the image as an extra guard).

### Module map (`src/bond_engine/`)
| Module | Responsibility |
|---|---|
| `dates.py` | month arithmetic with the end-of-month rule; business-day calendars loaded from data; FOLLOWING / MODIFIED_FOLLOWING / PRECEDING / MODIFIED_PRECEDING / UNADJUSTED; T+n |
| `daycount.py` | ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA (notional periods), ACT/ACT AFB, 30/360 Bond Basis, 30E/360, 30E/360 ISDA |
| `termsheet.py` | immutable `Bond` model with exhaustive validation (all errors reported at once) |
| `schedule.py` | backward schedule generation, short/long front stubs, explicit first coupon, quasi-coupon grid, fractional period clock |
| `cashflows.py` | settlement compile: accrued (incl. negative ex-coupon), future flows per workout |
| `pricing.py` | scalar reference: price↔yield, risk, price-to-worst / YTW, curve price, Z-spread |
| `batch.py` | NumPy kernel: bucketed book, vectorised price / yield / risk / Z-spread |
| `curve.py` | zero curve, log-linear discount-factor interpolation, exact par bootstrap |
| `marketdata.py` | quote validation gate and de-duplication |
| `elasticity.py` | demand model: fixed-effects OLS, shrinkage, markup policy |
| `precision.py` | 50-digit decimal reference pricer; publication rounding |
| `engine.py`, `pipeline.py` | orchestration, snapshot I/O, audit summary |
| `datagen.py`, `benchmark.py`, `cli.py` | seeded stress universes, benchmarks, CLI |

---

## 3. Financial formulation

**Accrued interest:** `AI = rate × outstanding × YF(last coupon, settle)`, using the bond's day count (ICMA uses notional periods). With `fixed_regular_coupons`, the regular coupon is `rate/f` and AI is pro-rated. In the ex-coupon window (`settle ≥ payment − ex_coupon_days`) the coupon goes to the previous holder, so AI is negative.

**Yield (street / ICMA convention):**
`P_dirty(y) = Σ CF_i · (1 + y/f)^(−t_i)`. Here `t_i` is the distance in coupon periods on the quasi-coupon grid (generated backward from maturity), and the fraction inside a period is DSC/E in the bond's own basis. With `last_period_simple`, the final period uses `CF/(1 + t·y/f)`.

**Solver:** `P(y)` is strictly decreasing and convex for positive cash flows, so the root is unique. The solver keeps a bracket `[−0.9f, 1024]` and takes Newton steps, falling back to bisection whenever a step leaves the bracket. That gives guaranteed convergence with an iteration cap, and the tolerance is `1e-13 × price`.

**Risk:**
* modified duration `−P′/P`; Macaulay `D_mod(1+y/f)`
* convexity `P″/P`; DV01 `−P′ × 1bp`
* yield-elasticity of price `P′ · y / P`

**Callables:** each future call date is a workout. YTW is the minimum yield over workouts, and price-to-worst is the minimum price. Analytics are reported to maturity alongside the YTW and the worst workout.

**Curve:** par instruments are bootstrapped exactly (deposits under one period are simple-rate) with log-linear discount factors, i.e. piecewise-flat forwards, extrapolated at the flat last forward. Z-spread `z` solves `P = Σ CF · DF(t_pay)/DF(t_settle) · e^(−z·τ)`.

**Price elasticity of demand.** Investors react to the yield they are offered, so demand is modelled as
`ln Q_ij = α_i + β (y_offer − y_fair)_ij + ε`. This is estimated with **bond fixed effects** (within-OLS), which removes bias when popular bonds are systematically offered wider; a test demonstrates the naive estimator's bias. Since `dy/dP = −1/(D_mod·P)`, the **price elasticity** is `ε_P = −β / D_mod`, so long bonds are less price-elastic. Revenue-optimal markup over fair value is `m* = D_mod/β = −1/ε_P` (Lerner), clamped to `[min_markup, max_markup]` (default cap 50 bp of price). Per-bond β is shrunk to the pooled β with weight `n/(n+k)`. A missing, insignificant or wrong-signed β triggers `NO_SIGNAL`, and the floor markup is used.

---

## 4. Data formats

**`bonds.json`:** a list of term sheets. All amounts are per 100 of original face; rates are decimals.
```json
{"bond_id": "IN-NCD-875-2029", "issue_date": "2024-03-15", "maturity_date": "2029-03-15",
 "coupon_rate": 0.0875, "frequency": 1, "day_count": "ACT/365F", "calendar": "IN",
 "business_day_convention": "FOLLOWING", "settlement_days": 1, "ex_coupon_days": 15,
 "first_coupon_date": null, "stub": "SHORT_FRONT", "eom": true, "redemption": 100,
 "fixed_regular_coupons": false, "last_period_simple": false,
 "coupon_steps": [{"effective": "2027-03-15", "rate": 0.09}],
 "amortization": [{"date": "2028-03-15", "amount": 25}],
 "calls": [{"date": "2027-03-15", "price": 101}]}
```
**`quotes.csv`:** `bond_id,timestamp,quote_type,bid,ask,size,seq`. `quote_type` is one of `CLEAN_PRICE | YIELD | ZSPREAD` (bp). Timestamps are ISO 8601; time-zone offsets are normalised to UTC.
**`curve.json`:** `{"ref_date", "frequency", "par_yields": [{"tenor", "yield"}]}` or `"zero_rates": [{"tenor","rate"}]` (continuous).
**`rfq.csv`:** `bond_id,offered_yield,fair_yield,quantity`.
**`calendars/<NAME>.csv`:** a `date` column. The bundled `IN.csv` is an illustrative 2026–27 list; replace it with the exchange's official calendar in production.

**Outputs:**
* `results.csv`: one row per bond. Columns: status/message, settle date, accrued, ex-coupon flag, bid/mid/ask clean and YTM, YTW and worst workout, Z-spread, curve price, duration, convexity, DV01, yield-elasticity, demand β, price elasticity, recommended offer clean/yield, markup and binding constraint.
* `rejections.csv`: every rejected term sheet or quote, with a reason code.
* `summary.json`: counts, rejection histogram, demand-fit diagnostics, timings, results SHA-256.

Quote rejection codes: `PARSE_ERROR, UNKNOWN_BOND, EMPTY_QUOTE, NON_FINITE, NEGATIVE_SIZE, FUTURE_TIMESTAMP` (look-ahead), `STALE, OUT_OF_BOUNDS, CROSSED, WIDE_MARKET` (fat-finger), `SUPERSEDED` (latest wins by `(timestamp, seq)`, independent of file order). When a bond has several valid quote types, the order of precedence is `CLEAN_PRICE > YIELD > ZSPREAD`.

---

## 5. Test suite (`tests/`)
| File | Covers |
|---|---|
| `test_daycount.py` | ISDA ACT/ACT memo reference values (regular, short and long first periods), 30/360-family reference day counts incl. Feb/leap/maturity exceptions, antisymmetry, additivity, aliases |
| `test_dates_schedule.py` | leap rules vs stdlib (1890–2410), end-of-month rolls, every business-day convention, holidays, T+n, stubs, first coupon, amortisation/step-ups, 13 malformed-term-sheet cases |
| `test_pricing.py` | closed-form par/discount/zero prices, solver round-trip from −2% to 300%, bad/unattainable prices, monotonicity and convexity, analytic vs finite-difference risk, ex-coupon, simple last period, settlement bounds, callables, curve bootstrap and Z-spread |
| `test_invariants.py` | **property suite over 400 random bonds × 4 settlement dates:** contiguity, principal conservation, accrued bounds, monotone/convex price, round-trip, clean+AI=dirty, YTW ≤ YTM, **decimal parity < 1e-12**, **batch/scalar parity**, curve-batch parity, bucketed = dense, NaN lanes, bit-identical recompile, order independence |
| `test_marketdata_elasticity.py` | every rejection code, latest-wins, time zones, β recovery, fixed effects vs confounding, shrinkage, markup-policy invariants, no-signal fallback, rounding |
| `test_engine_e2e.py` | sample snapshot values, byte-identical determinism, 600-bond out-of-sample stress, garbage inputs, CLI |

---

## 6. Assumptions and known limits
* Fixed-rate instruments only. Floating-rate, inflation-linked and sinking-fund-by-lottery bonds would plug in as new cash-flow generators at the `CompiledBond` boundary.
* Calls are discrete, on coupon dates (European/Bermudan schedule). Make-whole and continuous call windows are not modelled.
* Settlement before the issue date (when-issued trading) is rejected explicitly rather than guessed.
* The sample uses a single INR par curve for all bonds, including the USD/EUR-style examples, purely to demonstrate Z-spreads; in production the curve is chosen per currency.
* Byte-level determinism is guaranteed for a fixed platform and NumPy build, which the Docker image pins. Published values are rounded (yields to 1e-10, prices to 1e-8), far above cross-platform ulp noise.
