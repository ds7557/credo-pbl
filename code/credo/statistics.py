from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata

Vector = NDArray[np.float64]
Indices = NDArray[np.int64]
Statistic = Callable[[Indices], float]


def vector(x: Any) -> Vector:
    data = np.asarray(x, dtype=np.float64)
    if data.ndim != 1 or not data.size or not np.isfinite(data).all():
        raise ValueError("expected finite vector")
    return data


def probability(x: Any) -> Vector:
    values = vector(x)
    if np.any((values < 0) | (values > 1)):
        raise ValueError("probability outside unit interval")
    return values


def binary(x: Any) -> Vector:
    values = probability(x)
    if np.any(values != np.floor(values)):
        raise ValueError("binary values required")
    return values


def aligned(*arrays: Any) -> None:
    if len({len(x) for x in arrays}) != 1:
        raise ValueError("unaligned samples")


def auc(target: Vector, score: Vector) -> float:
    aligned(target, score)
    truth = binary(target)
    ranks = rankdata(vector(score))
    cases = int(truth.sum())
    controls = len(truth) - cases
    if not cases or not controls:
        raise ValueError("both classes required")
    return float(
        (ranks[truth == 1].sum() - cases * (cases + 1) / 2) / (cases * controls)
    )


@dataclass(frozen=True)
class Interval:
    estimate: float
    lower: float
    upper: float
    draws: int


def wilson(count: int, total: int, alpha: float = 0.05) -> Interval:
    if not 0 <= count <= total or total == 0 or not 0 < alpha < 1:
        raise ValueError("invalid binomial parameters")
    z = NormalDist().inv_cdf(1 - alpha / 2)
    p = count / total
    denominator = 1 + z * z / total
    middle = (p + z * z / (2 * total)) / denominator
    distance = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / denominator
    return Interval(p, max(0.0, middle - distance), min(1.0, middle + distance), 0)


class Clusters:
    def __init__(self, patients: Sequence[str], sites: Sequence[str]) -> None:
        aligned(patients, sites)
        owners: dict[str, str] = {}
        groups: dict[str, dict[str, list[int]]] = {}
        for i, (patient, site) in enumerate(zip(patients, sites)):
            if owners.setdefault(patient, site) != site:
                raise ValueError("patient spans strata")
            groups.setdefault(site, {}).setdefault(patient, []).append(i)
        if not groups:
            raise ValueError("missing clusters")
        self.size = len(patients)
        self.blocks = [
            [np.asarray(indices, dtype=np.int64) for indices in stratum.values()]
            for stratum in groups.values()
        ]

    def sample(self, rng: np.random.Generator) -> Indices:
        chunks: list[Indices] = []
        for group in self.blocks:
            picks = rng.integers(len(group), size=len(group))
            chunks.extend(group[j] for j in picks)
        return np.concatenate(chunks)

    def bootstrap(self, stat: Statistic, seed: int, draws: int = 2000) -> Interval:
        if draws < 2:
            raise ValueError("insufficient bootstrap draws")
        point = stat(np.arange(self.size, dtype=np.int64))
        if not math.isfinite(point):
            raise ValueError("undefined observed statistic")
        rng = np.random.default_rng(seed)
        estimates = []
        for _ in range(draws * 10):
            value = stat(self.sample(rng))
            if math.isfinite(value):
                estimates.append(value)
            if len(estimates) == draws:
                break
        if len(estimates) < draws:
            raise ValueError("too many undefined bootstrap replicates")
        lower, upper = np.quantile(estimates, [0.025, 0.975])
        return Interval(point, float(lower), float(upper), len(estimates))


def paired_stat(
    truth: Vector, score: Vector, reference: Vector | None = None
) -> Statistic:
    binary(truth)
    aligned(truth, score)
    if reference is not None:
        aligned(reference, truth)

    def statistic(indices: Indices) -> float:
        y = truth[indices]
        if np.ptp(y) == 0:
            return math.nan
        result = auc(y, score[indices])
        if reference is not None:
            result -= auc(y, reference[indices])
        return result

    return statistic


def log_odds(score: Vector) -> Vector:
    return np.asarray(logit(np.clip(probability(score), 1e-8, 1 - 1e-8)), dtype=float)


@dataclass(frozen=True)
class Calibration:
    intercept: float
    slope: float

    def transform(self, p: Vector) -> Vector:
        return np.asarray(expit(self.intercept + self.slope * log_odds(p)), dtype=float)


def mle(x: Vector, y: Vector, weight: Vector | None = None) -> Calibration:
    y = binary(y)
    x = vector(x)
    w = np.ones_like(x) if weight is None else vector(weight)
    aligned(x, y, w)
    if np.any(w <= 0) or np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError("unidentifiable calibration")
    design = np.column_stack((np.ones_like(x), x))

    def evaluate(theta: Vector) -> tuple[float, Vector]:
        eta = design @ theta
        cost = float(w @ (np.logaddexp(0, eta) - y * eta))
        gradient = design.T @ (w * (expit(eta) - y))
        return cost, gradient

    fit = minimize(evaluate, [0.0, 1.0], jac=True, method="BFGS", tol=1e-7)
    if not fit.success and np.linalg.norm(fit.jac) > 1e-5:
        raise ValueError("calibration fit failed")
    eta = design @ fit.x
    p = expit(eta)
    info = design.T @ ((w * p * (1 - p))[:, None] * design)
    if np.linalg.eigvalsh(info).min() < 1e-7:
        raise ValueError("singular calibration fit")
    return Calibration(*map(float, fit.x))


@dataclass(frozen=True)
class Reliability:
    size: int
    predicted: float
    observed: float
    lower: float
    upper: float


def reliability(truth: Vector, score: Vector, bins: int = 10) -> list[Reliability]:
    y = binary(truth)
    p = probability(score)
    aligned(y, p)
    if bins < 1:
        raise ValueError("empty grid")
    result = []
    for group in np.array_split(np.argsort(p, kind="stable"), min(bins, len(y))):
        ci = wilson(int(y[group].sum()), len(group))
        result.append(
            Reliability(
                len(group), float(p[group].mean()), ci.estimate, ci.lower, ci.upper
            )
        )
    return result


def brier(truth: Vector, score: Vector) -> float:
    aligned(truth, score)
    return float(np.mean((binary(truth) - probability(score)) ** 2))


def ece(truth: Vector, score: Vector) -> float:
    groups = reliability(truth, score)
    return sum(row.size * abs(row.predicted - row.observed) for row in groups) / len(
        truth
    )


@dataclass(frozen=True)
class Confusion:
    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def sensitivity(self) -> float | None:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None

    @property
    def specificity(self) -> float | None:
        return self.tn / (self.tn + self.fp) if self.tn + self.fp else None

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    def utility(self, threshold: float) -> float:
        if not 0 < threshold < 1:
            raise ValueError("decision threshold must be internal")
        return (self.tp - self.fp * threshold / (1 - threshold)) / self.total


def confusion(y: Vector, positive: Vector) -> Confusion:
    aligned(y, positive)
    truth = binary(y).astype(bool)
    flags = binary(positive).astype(bool)
    return Confusion(
        int((truth & flags).sum()),
        int((~truth & flags).sum()),
        int((~truth & ~flags).sum()),
        int((truth & ~flags).sum()),
    )


def decision_curve(
    truth: Vector, scores: dict[str, Vector], grid: Vector
) -> list[dict[str, float]]:
    y = binary(truth)
    if set(scores).intersection({"threshold", "all", "none"}):
        raise ValueError("reserved strategy")
    for score in scores.values():
        probability(score)
        aligned(score, y)
    everyone = confusion(y, np.ones_like(y))
    results = []
    for t in vector(grid):
        row = {"threshold": float(t), "all": everyone.utility(float(t)), "none": 0.0}
        for name, p in scores.items():
            row[name] = confusion(y, (p >= t).astype(float)).utility(float(t))
        results.append(row)
    return results


def calibration_intervals(
    y: Vector, p: Vector, clusters: Clusters, seed: int, draws: int = 2000
) -> dict[str, Interval]:
    x = log_odds(p)

    def estimate(idx: Indices) -> Calibration:
        try:
            return mle(x[idx], y[idx])
        except ValueError:
            return Calibration(math.nan, math.nan)

    return {
        "intercept": clusters.bootstrap(lambda i: estimate(i).intercept, seed, draws),
        "slope": clusters.bootstrap(lambda i: estimate(i).slope, seed, draws),
    }


def interaction(
    y: Vector,
    p: Vector,
    ref: Vector,
    group: Vector,
    clusters: Clusters,
    seed: int,
    draws: int = 2000,
) -> dict[str, Any]:
    flag = binary(group).astype(bool)
    aligned(y, flag)
    gain = paired_stat(y, p, ref)

    def difference(i: Indices) -> float:
        if flag[i].all() or not flag[i].any():
            return math.nan
        return gain(i[flag[i]]) - gain(i[~flag[i]])

    obs = difference(np.arange(len(y)))
    if not math.isfinite(obs):
        raise ValueError("insufficient subgroup outcomes")
    rng = np.random.default_rng(seed)
    valid = 0
    extreme = 0
    for _ in range(draws * 10):
        delta = difference(clusters.sample(rng))
        if math.isfinite(delta):
            valid += 1
            extreme += int(abs(delta - obs) >= abs(obs))
        if valid == draws:
            break
    if valid < draws:
        raise ValueError("unstable subgroup contrast")
    return dict(
        present=int(flag.sum()),
        absent=int((~flag).sum()),
        auc_present=auc(y[flag], p[flag]),
        auc_absent=auc(y[~flag], p[~flag]),
        gain_present=gain(np.flatnonzero(flag)),
        gain_absent=gain(np.flatnonzero(~flag)),
        contrast=obs,
        p_interaction=(extreme + 1) / (valid + 1),
    )
