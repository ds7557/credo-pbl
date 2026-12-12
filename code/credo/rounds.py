from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .ledger import SITES
from .statistics import Calibration, Vector, aligned, binary, log_odds, mle, probability


@dataclass(frozen=True)
class Delayed:
    site: str
    start: int
    observed: int
    event: bool
    hazards: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.site not in SITES:
            raise ValueError("external observations cannot fit calibration")
        if not 0 <= self.observed <= 8 or len(self.hazards) != 8:
            raise ValueError("invalid risk intervals")
        if self.event and not self.observed:
            raise ValueError("invalid event interval")
        probability(self.hazards)

    def known(self, cycle: int, lag: int) -> list[tuple[float, int]]:
        elapsed = cycle - self.start
        if elapsed <= 0:
            return []
        available = min(elapsed, self.observed)
        if self.event and elapsed < self.observed + lag:
            available = min(available, self.observed - 1)
        return [
            (self.hazards[j], int(self.event and j + 1 == self.observed))
            for j in range(available)
        ]


def hazard_fit(
    history: Sequence[Delayed], site: str, cycle: int, lag: int
) -> Calibration:
    if lag < 0 or site not in SITES:
        raise ValueError("invalid development cycle")
    known = [
        value
        for observation in history
        if observation.site == site
        for value in observation.known(cycle, lag)
    ]
    if not known:
        raise ValueError("no elapsed intervals")
    risk, y = zip(*known)
    return mle(log_odds(probability(risk)), binary(y))


def set_quantile(values: Vector, alpha: float = 0.10) -> float:
    scores = probability(values)
    if not 0 < alpha < 1:
        raise ValueError("invalid miscoverage")
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    if rank > len(scores):
        return 1.0
    return float(np.partition(scores, rank - 1)[rank - 1])


@dataclass(frozen=True)
class Conformal:
    cutoff: float

    @classmethod
    def fit(cls, risk: Vector, events: Vector, alpha: float = 0.10) -> Conformal:
        aligned(risk, events)
        residual = np.abs(binary(events) - probability(risk))
        return cls(set_quantile(residual, alpha))

    def membership(self, risk: Vector) -> tuple[Vector, Vector]:
        p = probability(risk)
        return (p <= self.cutoff).astype(float), ((1 - p) <= self.cutoff).astype(float)

    def summary(self, risk: Vector, events: Vector) -> dict[str, float]:
        y = binary(events)
        aligned(y, risk)
        zero, one = self.membership(risk)
        sizes = zero + one
        included = zero * (1 - y) + one * y
        return dict(
            coverage=float(included.mean()),
            abstention=float((sizes != 1).mean()),
            empty=float((sizes == 0).mean()),
            both=float((sizes == 2).mean()),
        )


def stability(reference: Vector, current: Vector, bins: int = 10) -> dict[str, float]:
    base = probability(reference)
    observed = probability(current)
    if bins < 2:
        raise ValueError("need at least two bins")
    edges = np.linspace(0, 1, bins + 1)

    def distribution(values: Vector) -> Vector:
        counts = np.histogram(values, bins=edges)[0].astype(float)
        return (counts + 1e-6) / (len(values) + bins * 1e-6)

    expected = distribution(base)
    actual = distribution(observed)
    delta = actual - expected
    return dict(
        psi=float(delta @ np.log(actual / expected)),
        total_variation=float(np.abs(delta).sum() / 2),
    )


@dataclass(frozen=True)
class Monitoring:
    slope: float
    previous: float
    psi: float
    alerts_per_hundred: float

    def breaches(self) -> tuple[str, ...]:
        if not all(
            map(
                math.isfinite,
                (self.slope, self.previous, self.psi, self.alerts_per_hundred),
            )
        ):
            raise ValueError("nonfinite monitoring signal")
        if self.psi < 0 or not 0 <= self.alerts_per_hundred <= 100:
            raise ValueError("invalid monitoring signal")
        flags = []
        if abs(self.slope - self.previous) > 0.15 + 1e-12:
            flags.append("slope")
        if self.psi > 0.25:
            flags.append("stability")
        if not 2 <= self.alerts_per_hundred <= 9:
            flags.append("volume")
        return tuple(flags)


@dataclass(frozen=True)
class Review:
    round_index: int
    selected: int
    reasons: tuple[str, ...]
    floor: float


def compare_round(
    index: int,
    incumbent: int,
    previous_auc: float,
    candidate_auc: float,
    monitor: Monitoring | None,
    enabled: bool = True,
    previous_floor: float = 0.10,
) -> Review:
    probability([previous_auc, candidate_auc, previous_floor])
    if index <= incumbent:
        raise ValueError("non-increasing round")
    reasons = []
    if previous_auc - candidate_auc > 0.02 + 1e-12:
        reasons.append("development_auc")
    signals = monitor.breaches() if enabled and monitor else ()
    reasons.extend(signals)
    floor = max(0.18, previous_floor) if signals else previous_floor
    return Review(index, incumbent if reasons else index, tuple(reasons), floor)


def criteria(
    auc: float, slope: float, sensitivity: float, rate: float
) -> dict[str, bool]:
    probability([auc, sensitivity])
    if not 0 <= rate <= 100 or not math.isfinite(slope):
        raise ValueError("invalid audit inputs")
    return dict(
        discrimination=auc >= 0.80,
        calibration=0.80 <= slope <= 1.25,
        sensitivity=sensitivity > 0.35,
        burden=rate < 9,
    )
