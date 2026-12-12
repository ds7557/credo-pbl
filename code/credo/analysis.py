from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .fit import Prediction
from .followup import horizons
from .ledger import SITES
from .rounds import Conformal
from .statistics import (
    Calibration,
    Clusters,
    Vector,
    auc,
    binary,
    brier,
    calibration_intervals,
    confusion,
    decision_curve,
    ece,
    interaction,
    log_odds,
    mle,
    paired_stat,
    probability,
    reliability,
)


def mature(rows: Sequence[Prediction]) -> list[Prediction]:
    return [row for row in rows if row.cycle.outcome.label(12) is not None]


def development_calibration(rows: Sequence[Prediction]) -> dict[str, Calibration]:
    if any(
        x.cycle.site not in SITES or x.cycle.window != "retrospective" for x in rows
    ):
        raise ValueError("development calibration required")
    result = {}
    for site in SITES:
        group = [p for p in mature(rows) if p.cycle.site == site]
        if not group:
            continue
        y = binary([p.cycle.outcome.label(12) for p in group])
        x = log_odds(probability([p.annual for p in group]))
        if np.ptp(y) == 0 or np.ptp(x) == 0:
            continue
        try:
            result[site] = mle(x, y)
        except ValueError:
            continue
    return result


def quarter_pairs(rows: Sequence[Prediction]) -> tuple[Vector, Vector]:
    eligible = [
        p for p in rows if p.cycle.outcome.label(3) is not None and len(p.hazards) == 8
    ]
    p = np.array([x.hazards[0] for x in eligible])
    y = np.array([x.cycle.outcome.label(3) for x in eligible], dtype=float)
    return p, y


def conformal_audit(
    calibration: Sequence[Prediction], held: Sequence[Prediction]
) -> dict[str, float] | None:
    if any(x.cycle.site not in SITES for x in calibration):
        raise ValueError("out-of-scope conformal observations")
    if {x.cycle.patient for x in calibration}.intersection(
        x.cycle.patient for x in held
    ):
        raise ValueError("overlapping conformal sets")
    fit, y = quarter_pairs(calibration)
    test, truth = quarter_pairs(held)
    if not len(fit) or not len(test):
        return None
    gate = Conformal.fit(fit, y)
    return dict(cutoff=gate.cutoff, **gate.summary(test, truth))


@dataclass
class PanelScores:
    truth: Vector
    score: Vector
    patients: list[str]
    sites: list[str]

    @classmethod
    def from_predictions(
        cls, rows: Sequence[Prediction], calibration: dict[str, Calibration]
    ) -> PanelScores:
        valid = mature(rows)
        y = binary([r.cycle.outcome.label(12) for r in valid])
        score = probability([r.annual for r in valid])
        sites = [r.cycle.site for r in valid]
        for site, params in calibration.items():
            if site not in SITES:
                raise ValueError("forbidden site calibration")
            mask = np.array([name == site for name in sites])
            if mask.any():
                score[mask] = params.transform(score[mask])
        return cls(y, score, [r.cycle.patient for r in valid], sites)

    @property
    def clusters(self) -> Clusters:
        return Clusters(self.patients, self.sites)

    def metrics(self, seed: int, draws: int = 2000) -> dict[str, Any]:
        y, p = self.truth, self.score
        counts = confusion(y, (p >= 0.34).astype(float))
        result: dict[str, Any] = dict(
            n=len(y),
            events=int(y.sum()),
            brier=brier(y, p),
            ece=ece(y, p),
            reliability=reliability(y, p),
            sensitivity=counts.sensitivity,
            specificity=counts.specificity,
            act_per_100=100 * (counts.tp + counts.fp) / counts.total,
            watch_per_100=float(100 * np.mean((p >= 0.18) & (p < 0.34))),
            curve=decision_curve(y, {"model": p}, np.arange(1, 51) / 100),
        )
        if np.ptp(y) == 0:
            result["auc"] = None
            return result
        clusters = self.clusters
        result["auc"] = clusters.bootstrap(paired_stat(y, p), seed, draws)
        try:
            result["calibration"] = calibration_intervals(y, p, clusters, seed, draws)
        except ValueError as exc:
            result["calibration_unavailable"] = str(exc)
        return result

    def comparison(
        self, scores: dict[str, Vector], seed: int, draws: int = 2000
    ) -> dict[str, Any]:
        result = {}
        for name, other in scores.items():
            delta = paired_stat(self.truth, probability(other), self.score)
            result[name] = dict(
                auc=auc(self.truth, other),
                change=self.clusters.bootstrap(delta, seed, draws),
            )
        return result

    def strata(
        self, reference: Vector, groups: dict[str, Vector], seed: int, draws: int = 2000
    ) -> dict[str, Any]:
        return {
            key: interaction(
                self.truth, self.score, reference, flags, self.clusters, seed, draws
            )
            for key, flags in groups.items()
        }


def fold_summary(
    rows: Sequence[Prediction], calibration: Sequence[Prediction], variant: str
) -> tuple[PanelScores, dict[str, Any]]:
    coefficients = {} if variant == "slow" else development_calibration(calibration)
    scores = PanelScores.from_predictions(rows, coefficients)
    report: dict[str, Any] = dict(
        calibration=coefficients,
        raw_sites=sorted(set(scores.sites) - set(coefficients)),
    )
    if variant != "ungated":
        report["conformal"] = conformal_audit(calibration, rows)
    return scores, report


def pool(parts: list[PanelScores]) -> PanelScores:
    seen: set[str] = set()
    for item in parts:
        if seen.intersection(item.patients):
            raise ValueError("patient in multiple held folds")
        seen.update(item.patients)
    return PanelScores(
        np.concatenate([p.truth for p in parts]),
        np.concatenate([p.score for p in parts]),
        [v for p in parts for v in p.patients],
        [v for p in parts for v in p.sites],
    )


def evaluate(
    parts: list[PanelScores], rows: list[Prediction], seed: int, draws: int = 2000
) -> dict[str, Any]:
    pooled = pool(parts)
    result: dict[str, Any] = {"pooled": pooled.metrics(seed, draws)}
    for site in sorted(set(pooled.sites)):
        mask = np.array([s == site for s in pooled.sites])
        patients = [name for name, keep in zip(pooled.patients, mask) if keep]
        subset = PanelScores(
            pooled.truth[mask], pooled.score[mask], patients, [site] * len(patients)
        )
        result[site] = subset.metrics(seed, draws)
    if all(len(row.risks) == 8 for row in rows):
        result["time"] = horizons(
            [p.cycle.outcome for p in rows], np.array([p.risks for p in rows])
        )
    return result
