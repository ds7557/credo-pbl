from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .ledger import SITES, tag
from .rounds import Conformal, Delayed, Monitoring, compare_round, hazard_fit, stability
from .statistics import (
    Clusters,
    Indices,
    Vector,
    auc,
    binary,
    log_odds,
    mle,
    paired_stat,
    probability,
)


@dataclass(frozen=True)
class RoundEntry:
    quarter: int
    site: str
    patient: str
    implant: str
    outcome: int
    previous: float
    candidate: float

    def __post_init__(self) -> None:
        tag(self.patient)
        tag(self.implant)
        if self.site not in SITES:
            raise ValueError("round includes non-development data")
        if type(self.quarter) is not int or self.quarter < 1:
            raise ValueError("invalid round number")
        binary([self.outcome])
        probability([self.previous, self.candidate])


def signals(rows: Sequence[RoundEntry]) -> dict[str, Any]:
    y = binary([r.outcome for r in rows])
    old = probability([r.previous for r in rows])
    new = probability([r.candidate for r in rows])
    previous = mle(log_odds(old), y)
    candidate = mle(log_odds(new), y)
    shift = stability(old, new)
    monitoring = Monitoring(
        candidate.slope, previous.slope, shift["psi"], float(100 * np.mean(new >= 0.34))
    )
    return dict(
        monitor=monitoring, previous=previous, candidate=candidate, stability=shift
    )


def round_history(
    rows: Sequence[RoundEntry], seed: int, variant: str, draws: int = 2000
) -> list[dict[str, Any]]:
    if not rows:
        raise ValueError("empty round history")
    grouped: dict[int, list[RoundEntry]] = {}
    seen: set[tuple[str, int]] = set()
    owners: dict[str, tuple[str, str]] = {}
    for row in rows:
        key = row.implant, row.quarter
        if key in seen:
            raise ValueError("duplicate assessment in quarter")
        seen.add(key)
        owner = row.patient, row.site
        if owners.setdefault(row.implant, owner) != owner:
            raise ValueError("inconsistent round ownership")
        grouped.setdefault(row.quarter, []).append(row)
    if sorted(grouped) != list(range(1, len(grouped) + 1)):
        raise ValueError("missing assessment round")
    selected = 0
    floor = 0.1
    result = []
    for index, group in sorted(grouped.items()):
        clusters = Clusters([x.patient for x in group], [x.site for x in group])
        y = binary([x.outcome for x in group])
        current = probability([x.previous for x in group])
        proposal = probability([x.candidate for x in group])
        old = auc(y, current)
        new = auc(y, proposal)
        change = clusters.bootstrap(
            paired_stat(y, proposal, current), seed + index, draws
        )
        per_site = {}
        for site in SITES:
            subset = [x for x in group if x.site == site]
            if subset:
                per_site[site] = signals(subset)
        reasons = {
            site: value["monitor"].breaches() for site, value in per_site.items()
        }
        review = compare_round(index, selected, old, new, None, previous_floor=floor)
        blocked = any(reasons.values()) and variant != "unguarded"
        if blocked:
            floor = max(floor, 0.18)
        else:
            selected = review.selected
        result.append(
            dict(
                quarter=index,
                incumbent_auc=old,
                candidate_auc=new,
                gain=change,
                selected=selected,
                development_flags=review.reasons,
                site_flags=reasons,
                monitoring=per_site,
                floor=floor,
            )
        )
    return result


def empirical_delay(
    history: Sequence[Delayed], lag: int, through: int
) -> dict[str, list[dict[str, Any]]]:
    if not history or through < 1 or lag < 0:
        raise ValueError("invalid observation period")
    output: dict[str, list[dict[str, Any]]] = {}
    for site in SITES:
        subset = [r for r in history if r.site == site]
        if not subset:
            continue
        site_history = []
        for now in range(1, through + 1):
            observed = [pair for r in subset for pair in r.known(now, lag)]
            events = sum(y for _, y in observed)
            item: dict[str, Any] = dict(
                cycle=now, intervals=len(observed), events=events
            )
            try:
                item["coefficients"] = hazard_fit(subset, site, now, lag)
            except ValueError as error:
                item["unavailable"] = str(error)
            site_history.append(item)
        output[site] = site_history
    return output


@dataclass(frozen=True)
class TemporalPair:
    patient: str
    site: str
    phase: str
    event: int
    score: float

    def __post_init__(self) -> None:
        tag(self.patient)
        if self.phase not in ("early", "late") or self.site not in SITES:
            raise ValueError("invalid temporal contrast")
        binary([self.event])
        probability([self.score])


def temporal_change(
    pairs: Sequence[TemporalPair], seed: int, draws: int = 2000
) -> dict[str, Any]:
    groups = Clusters([p.patient for p in pairs], [p.site for p in pairs])
    late = np.array([p.phase == "late" for p in pairs])
    if late.all() or not late.any():
        raise ValueError("two assessment periods required")
    y = binary([p.event for p in pairs])
    p = probability([x.score for x in pairs])

    def change(indices: Indices) -> float:
        a = indices[~late[indices]]
        b = indices[late[indices]]
        if not len(a) or not len(b) or np.ptp(y[a]) == 0 or np.ptp(y[b]) == 0:
            return math.nan
        return auc(y[b], p[b]) - auc(y[a], p[a])

    early = mle(log_odds(p[~late]), y[~late])
    final = mle(log_odds(p[late]), y[late])
    return dict(
        change=groups.bootstrap(change, seed, draws),
        slope_change=final.slope - early.slope,
        shift=stability(p[~late], p[late]),
    )


def rolling_coverage(
    rows: Sequence[Delayed], through: int, alpha: float = 0.10, lag: int = 4
) -> dict[str, Any]:
    if not rows or through < 1:
        raise ValueError("missing temporal observations")
    results = {}
    for site in SITES:
        local = [r for r in rows if r.site == site and r.observed > 0]
        if not local:
            continue
        history = []
        for cutoff in range(1, through + 1):
            fit = [r for r in rows if r.start + lag < cutoff and r.observed > 0]
            test = [r for r in local if r.start == cutoff]
            if not fit or not test:
                continue

            def pairs(samples: list[Delayed]) -> tuple[Vector, Vector]:
                risks = probability([r.hazards[0] for r in samples])
                events = binary([r.observed == 1 and r.event for r in samples])
                return risks, events

            model = Conformal.fit(*pairs(fit), alpha)
            report = model.summary(*pairs(test))
            history.append(
                dict(
                    quarter=cutoff,
                    calibration=len(fit),
                    held=len(test),
                    cutoff=model.cutoff,
                    **report,
                )
            )
        results[site] = history
    return results
