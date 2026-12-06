"""Price elasticity of demand for bonds.

Investors respond to the yield they are offered, not to the price level, so
demand is modelled as semi-log in the yield pick-up over fair value:

    ln Q_ij = a_i + beta * (y_offer_ij - y_fair_ij) + e_ij

estimated with bond fixed effects a_i (within / demeaned OLS) so that bonds
with structurally larger demand do not bias the slope. Converting to price:

    dy/dP = -1 / (D_mod * P)   =>   eps_P = dlnQ/dlnP = -beta / D_mod

so long-duration bonds are LESS price-elastic. The revenue-optimal dealer
markup over fair price for exponential demand Q ~ exp(-(beta/D) * m) is

    m* = D_mod / beta   (= -1/eps_P, the Lerner index)

clamped to [min_markup, max_markup] (a hard pricing-policy invariant).
Per-bond slopes are shrunk to the pooled slope with weight n/(n + k).
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class DemandObservation:
    bond_id: str
    offered_yield: float
    fair_yield: float
    quantity: float

    @property
    def pickup(self) -> float:
        return self.offered_yield - self.fair_yield


@dataclass(frozen=True)
class SlopeFit:
    beta: float
    std_err: float
    n: int
    r2: float

    @property
    def t_stat(self) -> float:
        return self.beta / self.std_err if self.std_err > 0 else math.inf


@dataclass(frozen=True)
class MarkupDecision:
    beta: float
    price_elasticity: float
    markup_fraction: float
    offer_dirty: float
    expected_demand_ratio: float   # Q(offer) / Q(fair)
    binding: str                   # NONE | CAP | FLOOR | NO_SIGNAL
    source: str                    # BOND | SHRUNK | POOLED | NONE


def _within_ols(groups: Dict[str, List[Tuple[float, float]]]) -> Optional[SlopeFit]:
    # Accumulate in sorted key order with exactly-rounded sums: the estimate must
    # not depend (even in the last bit) on the order rows arrived in.
    cxx, cxy, cyy = [], [], []
    n = 0
    dof_groups = 0
    for key in sorted(groups):
        pts = sorted(groups[key])
        if len(pts) < 2:
            continue
        mx = math.fsum(p[0] for p in pts) / len(pts)
        my = math.fsum(p[1] for p in pts) / len(pts)
        cxx.extend((x - mx) ** 2 for x, _ in pts)
        cxy.extend((x - mx) * (y - my) for x, y in pts)
        cyy.extend((y - my) ** 2 for _, y in pts)
        n += len(pts)
        dof_groups += 1
    sxx, sxy, syy = math.fsum(cxx), math.fsum(cxy), math.fsum(cyy)
    dof = n - dof_groups - 1
    if n == 0 or sxx <= 1e-18 or dof <= 0:
        return None
    beta = sxy / sxx
    sse = max(syy - beta * sxy, 0.0)
    se = math.sqrt(sse / dof / sxx)
    r2 = 1.0 - sse / syy if syy > 0 else 0.0
    return SlopeFit(beta, se, n, r2)


class DemandModel:
    def __init__(self, shrinkage_k: float = 30.0, min_t_stat: float = 2.0) -> None:
        self.shrinkage_k = shrinkage_k
        self.min_t_stat = min_t_stat
        self.pooled: Optional[SlopeFit] = None
        self.per_bond: Dict[str, SlopeFit] = {}
        self.rejected = 0

    def fit(self, observations: Iterable[DemandObservation]) -> "DemandModel":
        groups: Dict[str, List[Tuple[float, float]]] = {}
        for o in observations:
            if not (math.isfinite(o.offered_yield) and math.isfinite(o.fair_yield)
                    and math.isfinite(o.quantity)) or o.quantity <= 0:
                self.rejected += 1
                continue
            groups.setdefault(o.bond_id, []).append((o.pickup, math.log(o.quantity)))
        for k in groups:
            groups[k].sort()   # order-independence => determinism
        self.pooled = _within_ols(groups)
        self.per_bond = {}
        for bid in sorted(groups):
            fit = _within_ols({bid: groups[bid]})
            if fit is not None:
                self.per_bond[bid] = fit
        return self

    def beta_for(self, bond_id: str) -> Tuple[Optional[float], str]:
        pooled = self.pooled if self.pooled and self.pooled.t_stat >= self.min_t_stat else None
        own = self.per_bond.get(bond_id)
        if own is not None and pooled is not None:
            w = own.n / (own.n + self.shrinkage_k)
            return w * own.beta + (1 - w) * pooled.beta, "SHRUNK"
        if own is not None and own.t_stat >= self.min_t_stat:
            return own.beta, "BOND"
        if pooled is not None:
            return pooled.beta, "POOLED"
        return None, "NONE"

    def decide_markup(self, bond_id: str, fair_dirty: float, modified_duration: float,
                      min_markup: float = 0.0, max_markup: float = 0.01) -> MarkupDecision:
        beta, source = self.beta_for(bond_id)
        if beta is None or beta <= 0 or modified_duration <= 0:
            # No reliable demand signal (or perverse sign): never extract more than the floor.
            return MarkupDecision(beta or 0.0, 0.0, min_markup, fair_dirty * (1 + min_markup),
                                  1.0, "NO_SIGNAL", source)
        eps = -beta / modified_duration
        m = modified_duration / beta
        binding = "NONE"
        if m > max_markup:
            m, binding = max_markup, "CAP"
        elif m < min_markup:
            m, binding = min_markup, "FLOOR"
        ratio = math.exp(-beta * m / modified_duration)
        return MarkupDecision(beta, eps, m, fair_dirty * (1 + m), ratio, binding, source)


def read_demand_csv(path: Path) -> List[DemandObservation]:
    out: List[DemandObservation] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                out.append(DemandObservation(row["bond_id"].strip(), float(row["offered_yield"]),
                                             float(row["fair_yield"]), float(row["quantity"])))
            except (KeyError, ValueError, AttributeError):
                out.append(DemandObservation(str(row.get("bond_id")), math.nan, math.nan, math.nan))
    return out
