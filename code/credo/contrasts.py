from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.stats import chi2

from .analysis import PanelScores
from .statistics import (
    Indices,
    Interval,
    Vector,
    aligned,
    auc,
    confusion,
    decision_curve,
    log_odds,
    mle,
    paired_stat,
    probability,
)


@dataclass(frozen=True)
class SiteVariation:
    fixed_effect: float
    q: float
    df: int
    p: float
    i_squared: float
    tau_squared: float
    random_effect: float


def heterogeneity(effects: Vector, errors: Vector) -> SiteVariation:
    aligned(effects, errors)
    if (
        len(effects) < 2
        or not np.isfinite(effects).all()
        or not np.isfinite(errors).all()
        or np.any(errors <= 0)
    ):
        raise ValueError("multiple finite estimates and positive errors required")
    weights = 1 / errors**2
    mean = float(np.average(effects, weights=weights))
    q = float(weights @ ((effects - mean) ** 2))
    df = len(weights) - 1
    c = weights.sum() - weights @ weights / weights.sum()
    tau = max(0.0, float((q - df) / c))
    i2 = max(0.0, (q - df) / q) if q else 0.0
    random = float(np.average(effects, weights=1 / (errors**2 + tau)))
    return SiteVariation(mean, q, df, float(chi2.sf(q, df)), i2, tau, random)


def clustered_errors(truth: Vector, score: Vector, patients: Sequence[str]) -> float:
    aligned(truth, score, patients)
    owners: dict[str, list[int]] = {}
    for index, patient in enumerate(patients):
        owners.setdefault(patient, []).append(index)
    if len(owners) < 3:
        raise ValueError("at least three patients required")
    cases = score[truth == 1]
    controls = score[truth == 0]
    if not len(cases) or not len(controls):
        raise ValueError("both outcome classes required")
    positive = np.sort(cases)
    negative = np.sort(controls)

    def wins(values: Vector, reference: Vector) -> Vector:
        below = np.searchsorted(reference, values, side="left")
        through = np.searchsorted(reference, values, side="right")
        return np.asarray((below + through) / 2, dtype=float)

    case_wins = wins(score, negative)
    control_losses = len(positive) - wins(score, positive)
    total = float(case_wins[truth == 1].sum())
    jackknife = []
    for group in owners.values():
        pos = [i for i in group if truth[i] == 1]
        neg = [i for i in group if truth[i] == 0]
        pairs = (len(cases) - len(pos)) * (len(controls) - len(neg))
        if pairs == 0:
            raise ValueError("single patient contains entire class")
        removed = case_wins[pos].sum() + control_losses[neg].sum()
        if pos and neg:
            removed -= wins(score[pos], np.sort(score[neg])).sum()
        jackknife.append((total - removed) / pairs)
    return float(np.std(jackknife) * math.sqrt(len(jackknife) - 1))


def site_concordance(scores: PanelScores) -> dict[str, Any]:
    result: dict[str, Any] = {}
    estimates = []
    errors = []
    for site in sorted(set(scores.sites)):
        mask = np.array([s == site for s in scores.sites])
        y = scores.truth[mask]
        p = scores.score[mask]
        patients = [name for name, flag in zip(scores.patients, mask) if flag]
        if np.ptp(y) == 0:
            result[site] = dict(n=len(y), auc=None)
            continue
        estimate = auc(y, p)
        try:
            error = clustered_errors(y, p, patients)
        except ValueError:
            error = math.nan
        result[site] = dict(
            n=len(y), auc=estimate, error=error if math.isfinite(error) else None
        )
        if error > 0:
            estimates.append(estimate)
            errors.append(error)
    variation = (
        heterogeneity(np.array(estimates), np.array(errors))
        if len(estimates) > 1
        else None
    )
    return dict(sites=result, heterogeneity=variation)


def joint_effect(
    scores: PanelScores,
    without_film: Vector,
    without_history: Vector,
    neither: Vector,
    seed: int,
    draws: int = 2000,
) -> Interval:
    full = paired_stat(scores.truth, scores.score, without_film)
    subset = paired_stat(scores.truth, without_history, neither)

    def contrast(indices: Indices) -> float:
        return full(indices) - subset(indices)

    return scores.clusters.bootstrap(contrast, seed, draws)


def operating_point(y: Vector, p: Vector, specificity: float) -> dict[str, float]:
    probability([specificity])
    probability(p)
    aligned(y, p)
    negatives = p[y == 0]
    positives = p[y == 1]
    if not len(negatives) or not len(positives):
        raise ValueError("undefined operating point")
    permitted = math.floor((1 - specificity) * len(negatives) + 1e-12)
    if permitted == len(negatives):
        cutoff = 0.0
    else:
        largest = np.sort(negatives)[::-1]
        cutoff = float(np.nextafter(largest[permitted], np.inf))
    selected = p >= cutoff
    return dict(
        cutoff=cutoff,
        specificity=float((~selected[y == 0]).mean()),
        sensitivity=float(selected[y == 1].mean()),
        alerts=float(selected.mean() * 100),
    )


def paired_tables(
    scores: PanelScores, others: dict[str, Vector], seed: int, draws: int = 2000
) -> dict[str, Any]:
    variants = scores.comparison(others, seed, draws)
    strategies = dict(full=scores.score, **others)
    truth = scores.truth
    slopes: dict[str, float | None] = {}
    workload = {}
    for key, p in strategies.items():
        try:
            slopes[key] = mle(log_odds(p), truth).slope
        except ValueError:
            slopes[key] = None
        workload[key] = float(np.mean(p >= 0.34) * 100)
    grid = decision_curve(truth, strategies, np.arange(1, 51) / 100)
    benefits = {key: grid[19]["full"] - grid[19][key] for key in others}
    result: dict[str, Any] = dict(
        refits=variants,
        net_benefit=grid,
        increment_at_point_two=benefits,
        calibration_slopes=slopes,
        act_per_hundred=workload,
        sites=site_concordance(scores),
    )
    if {"no_film", "last", "record_last"} <= others.keys():
        result["interaction"] = joint_effect(
            scores,
            others["no_film"],
            others["last"],
            others["record_last"],
            seed,
            draws,
        )
    if "recall" in others:
        baseline = confusion(truth, (others["recall"] >= 0.5).astype(float))
        if baseline.specificity is not None:
            result["matched_specificity"] = operating_point(
                truth, scores.score, baseline.specificity
            )
        gain = variants["recall"]["change"]
        result["mcid"] = dict(point=-gain.estimate >= 0.05, lower=-gain.upper >= 0.05)
    return result
