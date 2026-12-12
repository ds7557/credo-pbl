from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .ledger import Outcome
from .statistics import Vector, aligned, binary, probability, vector, wilson


@dataclass(frozen=True)
class RiskSet:
    time: float
    exposed: int
    failures: int
    competing: int
    censored: int
    survival: float
    censor_survival: float
    incidence: float
    other_incidence: float


def product_limit(outcomes: Sequence[Outcome]) -> list[RiskSet]:
    if not outcomes:
        raise ValueError("empty follow-up")
    grouped: dict[float, list[Outcome]] = {}
    for row in outcomes:
        grouped.setdefault(row.time, []).append(row)
    risk = len(outcomes)
    survival = 1.0
    censor_survival = 1.0
    incidence = 0.0
    other = 0.0
    table = []
    for time, items in sorted(grouped.items()):
        events = sum(row.event for row in items)
        competing = sum(row.cause == "competing" for row in items)
        lost = len(items) - events - competing
        incidence += survival * events / risk
        other += survival * competing / risk
        survival *= 1 - (events + competing) / risk
        censor_survival *= 1 - lost / risk
        table.append(
            RiskSet(
                time,
                risk,
                events,
                competing,
                lost,
                survival,
                censor_survival,
                incidence,
                other,
            )
        )
        risk -= len(items)
    return table


def censor_weights(outcomes: Sequence[Outcome]) -> Vector:
    table = product_limit(outcomes)
    before = {}
    survival = 1.0
    for row in table:
        before[row.time] = survival
        survival = row.censor_survival
    return np.array([1 / before[r.time] for r in outcomes])


def dynamic_auc(outcomes: Sequence[Outcome], risk: Vector, horizon: float) -> float:
    aligned(outcomes, risk)
    if horizon <= 0:
        raise ValueError("nonpositive horizon")
    scores = probability(risk)
    case = np.array([o.event and o.time <= horizon for o in outcomes])
    control = np.array(
        [
            o.time > horizon or (o.time == horizon and o.cause == "censor")
            for o in outcomes
        ]
    )
    if not case.any() or not control.any():
        raise ValueError("no comparable pairs")
    controls = np.sort(scores[control])
    left = np.searchsorted(controls, scores[case], "left")
    right = np.searchsorted(controls, scores[case], "right")
    concordant = (left + right) / 2
    weights = censor_weights(outcomes)[case]
    return float(np.average(concordant, weights=weights) / len(controls))


def horizons(
    outcomes: Sequence[Outcome], risks: Vector
) -> dict[int, dict[str, float | None]]:
    if risks.shape != (len(outcomes), 8) or np.any(np.diff(risks, axis=1) < 0):
        raise ValueError("eight ordered cumulative incidences required")
    table = product_limit(outcomes)
    result: dict[int, dict[str, float | None]] = {}
    for month in (6, 12, 18, 24):
        observed = [row for row in table if row.time <= month]
        incidence = observed[-1].incidence if observed else 0.0
        other = observed[-1].other_incidence if observed else 0.0
        try:
            value: float | None = dynamic_auc(outcomes, risks[:, month // 3 - 1], month)
        except ValueError:
            value = None
        result[month] = dict(
            auc=value, cumulative_incidence=incidence, competing_incidence=other
        )
    return result


@dataclass(frozen=True)
class Contrast:
    hazard_ratio: float
    lower: float
    upper: float
    failures: int


class PartialLikelihood:
    def __init__(self, times: Vector, events: Vector, covariates: Vector) -> None:
        aligned(times, events, covariates)
        if covariates.ndim != 2 or not np.isfinite(covariates).all():
            raise ValueError("expected covariate matrix")
        times = vector(times)
        events = binary(events)
        if not events.any() or np.any(times <= 0):
            raise ValueError("no valid event times")
        self.failures = int(events.sum())
        self.scale = covariates.std(0)
        if (self.scale < 1e-10).any():
            raise ValueError("constant covariate")
        self.x = (covariates - covariates.mean(0)) / self.scale
        self.groups = []
        for t in np.unique(times[events == 1]):
            failures = (times == t) & (events == 1)
            exposed = times >= t
            self.groups.append(
                (self.x[failures].sum(0), int(failures.sum()), self.x[exposed])
            )

    def evaluate(self, beta: Vector) -> tuple[float, Vector]:
        value = 0.0
        gradient = np.zeros_like(beta)
        for total, n, risk in self.groups:
            eta = risk @ beta
            denominator = logsumexp(eta)
            weights = np.exp(eta - denominator)
            value += n * denominator - total @ beta
            gradient += n * (weights @ risk) - total
        return float(value), gradient

    def information(self, beta: Vector) -> Vector:
        matrix = np.zeros((len(beta), len(beta)))
        for _, n, risk in self.groups:
            eta = risk @ beta
            weights = np.exp(eta - logsumexp(eta))
            residual = risk - weights @ risk
            matrix += n * residual.T @ (residual * weights[:, None])
        return matrix

    def estimate(self, column: int = 0) -> Contrast:
        fit = minimize(
            self.evaluate, np.zeros(len(self.scale)), method="BFGS", jac=True
        )
        if not fit.success and np.linalg.norm(fit.jac) > 1e-4:
            raise ValueError("partial likelihood failed")
        info = self.information(fit.x)
        if np.linalg.eigvalsh(info).min() < 1e-7:
            raise ValueError("singular partial likelihood")
        error = np.sqrt(np.linalg.inv(info)[column, column]) / self.scale[column]
        effect = fit.x[column] / self.scale[column]
        return Contrast(
            float(np.exp(effect)),
            float(np.exp(effect - 1.96 * error)),
            float(np.exp(effect + 1.96 * error)),
            self.failures,
        )


@dataclass(frozen=True)
class Phenotype:
    outcome: Outcome
    rankl: float
    opg: float
    trajectory: float
    age: float
    sex: int
    smoking: int
    periodontitis: int
    mucosa: float
    prosthesis: str

    def __post_init__(self) -> None:
        if self.opg <= 0 or self.rankl < 0 or self.mucosa < 0 or self.age <= 0:
            raise ValueError("invalid phenotype measures")
        binary([self.sex, self.smoking, self.periodontitis])
        probability([self.trajectory])
        vector([self.rankl, self.opg, self.mucosa, self.age])

    @property
    def high(self) -> bool:
        return self.rankl / self.opg >= 2.4


def strata(rows: Sequence[Phenotype]) -> dict[str, Any]:
    if not rows:
        raise ValueError("no phenotype data")
    levels = sorted({row.prosthesis for row in rows})
    design = []
    for row in rows:
        design.append(
            [
                row.high,
                row.age,
                row.sex,
                row.smoking,
                row.periodontitis,
                row.mucosa,
                *[row.prosthesis == level for level in levels[1:]],
            ]
        )
    times = np.array([min(24, r.outcome.time) for r in rows])
    events = np.array([r.outcome.label(24) == 1 for r in rows], dtype=float)
    result = {}
    for high, name in ((True, "high"), (False, "low")):
        labels = [r.outcome.label(24) for r in rows if r.high == high]
        valid = [x for x in labels if x is not None]
        result[name] = dict(
            n=len(labels),
            progressed=sum(valid),
            unknown=labels.count(None),
            rate=wilson(sum(valid), len(valid)) if valid else None,
        )
    model = PartialLikelihood(times, events, np.array(design, dtype=float))
    return dict(groups=result, adjusted=model.estimate())


def phenotype_table(rows: Sequence[Phenotype]) -> dict[str, Any]:
    return dict(
        all=strata(rows), quiet=strata([row for row in rows if row.trajectory < 0.18])
    )
