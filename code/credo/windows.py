from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .ledger import SITES, number, tag
from .statistics import (
    Clusters,
    binary,
    paired_stat,
    probability,
    vector,
    wilson,
)

UNSCORED = ("outdated", "missing_fields", "unsupported")
MISSES = ("visible", "treatment", "unsupported", "outdated", "early")


@dataclass(frozen=True)
class Encounter:
    patient: str
    implant: str
    site: str
    window: str
    week: int
    risk: float | None
    reason: str | None
    abstained: bool
    event: bool
    changed: bool
    workup: bool
    added: bool
    avoided: bool
    latency: float | None = None
    review_hours: float | None = None
    reading_minutes: float | None = None
    decision_days: float | None = None
    image_days: float | None = None
    interval: float | None = None
    lead: float | None = None
    miss: str | None = None

    def __post_init__(self) -> None:
        tag(self.patient)
        tag(self.implant)
        if self.site not in SITES or self.window not in ("silent", "open"):
            raise ValueError("unexpected prospective cohort")
        if type(self.week) is not int or not 1 <= self.week <= 26:
            raise ValueError("week outside follow-up")
        if any(
            type(flag) is not bool
            for flag in (
                self.abstained,
                self.event,
                self.changed,
                self.workup,
                self.added,
                self.avoided,
            )
        ):
            raise ValueError("invalid workflow flag")
        if self.risk is None:
            if self.reason not in UNSCORED or self.abstained:
                raise ValueError("missing exclusion reason or invalid abstention")
        else:
            probability([self.risk])
            if self.reason is not None:
                raise ValueError("scored encounter marked ineligible")
        if self.added and self.tier != "act" or self.avoided and self.tier != "watch":
            raise ValueError("imaging attribution inconsistent")
        if self.miss and (self.miss not in MISSES or not self.event):
            raise ValueError("invalid miss cause")
        for value in (
            self.latency,
            self.review_hours,
            self.reading_minutes,
            self.decision_days,
            self.image_days,
            self.interval,
            self.lead,
        ):
            if value is not None:
                number(value, "elapsed duration")

    @property
    def tier(self) -> str:
        if self.risk is None:
            return "unscored"
        if self.abstained:
            return "abstain"
        if self.risk >= 0.34:
            return "act"
        if self.risk >= 0.18:
            return "watch"
        return "routine"


def distribution(values: Sequence[float | None]) -> dict[str, float] | None:
    measured = [x for x in values if x is not None]
    if not measured:
        return None
    lower, middle, upper, p95 = np.quantile(vector(measured), [0.25, 0.5, 0.75, 0.95])
    return dict(
        n=len(measured),
        q1=float(lower),
        median=float(middle),
        q3=float(upper),
        p95=float(p95),
    )


def impact(rows: Sequence[Encounter]) -> dict[str, Any]:
    scored = [x for x in rows if x.risk is not None]
    n = len(scored)
    if not rows:
        raise ValueError("no workflow records")
    output: dict[str, Any] = dict(
        eligible=len(rows),
        coverage=wilson(n, len(rows)),
        excluded=dict(Counter(x.reason for x in rows if x.reason)),
    )
    if not n:
        return output
    act = [x for x in scored if x.tier == "act"]
    watch = [x for x in scored if x.tier == "watch"]
    added = sum(x.added for x in scored)
    avoided = sum(x.avoided for x in scored)
    reads = distribution([x.reading_minutes for x in act])
    output.update(
        scored=n,
        act_per_100=100 * len(act) / n,
        watch_per_100=100 * len(watch) / n,
        alert_interval=wilson(len(act), n),
        abstention=wilson(sum(r.abstained for r in scored), n),
        workup_per_100=100 * sum(x.workup for x in scored) / n,
        added_per_100=100 * added / n,
        avoided_per_100=100 * avoided / n,
        net_per_100=100 * (added - avoided) / n,
        reading=reads,
        minutes_per_100=100 * len(act) * reads["median"] / n if reads else None,
        latency=distribution([x.latency for x in scored]),
        review=distribution([x.review_hours for x in act]),
        decision=distribution([x.decision_days for x in act]),
    )
    if act:
        output["management"] = wilson(sum(x.changed for x in act), len(act))
        output["image_30d"] = wilson(
            sum(x.image_days is not None and x.image_days <= 30 for x in act), len(act)
        )
    return output


def by_implant(rows: Sequence[Encounter]) -> dict[str, list[Encounter]]:
    groups: dict[str, list[Encounter]] = defaultdict(list)
    for row in rows:
        groups[row.implant].append(row)
    for group in groups.values():
        if len({(x.patient, x.site, x.event, x.window) for x in group}) != 1:
            raise ValueError("inconsistent implant window")
        group.sort(key=lambda x: x.week)
    return groups


def captures(rows: Sequence[Encounter]) -> dict[str, Any]:
    groups = by_implant(rows)
    counts: Counter[str] = Counter()
    causes: Counter[str] = Counter()
    longer = []
    six = []
    for items in groups.values():
        if not items[0].event:
            continue
        reviews = [item for item in items if item.tier == "act"]
        if reviews:
            counts["act"] += 1
            first = reviews[0]
            if first.interval == 6:
                six.append(first.lead)
            elif first.interval and first.interval > 6:
                longer.append(first.lead)
        else:
            counts["watch" if any(r.tier == "watch" for r in items) else "missed"] += 1
            reasons = {x.miss for x in items if x.miss}
            if len(reasons) > 1:
                raise ValueError("multiple causes for one miss")
            causes.update(reasons or {"unknown"})
    total = sum(counts.values())
    return dict(
        events=total,
        capture=dict(counts),
        sensitivity=wilson(counts["act"], total) if total else None,
        miss_log=dict(causes),
        lead_six=distribution(six),
        lead_long=distribution(longer),
    )


def prospective(
    rows: Sequence[Encounter], seed: int, draws: int = 2000
) -> dict[str, Any]:
    by_implant(rows)
    result = {}
    for window in ("silent", "open"):
        groups = {}
        for site in (*SITES, "pooled"):
            subset = [
                r
                for r in rows
                if r.window == window and (site == "pooled" or r.site == site)
            ]
            if not subset:
                continue
            stats = impact(subset)
            stats.update(captures(subset))
            groups[site] = stats
            scored = [r for r in subset if r.risk is not None]
            first = [visits[0] for visits in by_implant(scored).values()]
            stats["implants"] = len(first)
            if len({r.event for r in first}) < 2:
                stats["auc"] = None
                continue
            y = binary([r.event for r in first])
            p = probability([r.risk for r in first])
            clusters = Clusters([r.patient for r in first], [r.site for r in first])
            stats["auc"] = clusters.bootstrap(paired_stat(y, p), seed, draws)
        result[window] = groups
    return result


@dataclass(frozen=True)
class Decision:
    patient: str
    site: str
    event: bool
    solo: float
    system: float
    joint: float
    solo_ok: bool
    system_ok: bool
    joint_ok: bool
    disagree: bool
    followed: bool
    extra_minutes: float

    def __post_init__(self) -> None:
        if self.site not in SITES or self.followed and not self.disagree:
            raise ValueError("invalid decision audit")
        tag(self.patient)
        probability([self.solo, self.system, self.joint])
        binary(
            [
                self.event,
                self.solo_ok,
                self.system_ok,
                self.joint_ok,
                self.disagree,
                self.followed,
            ]
        )
        number(self.extra_minutes, "time", None)


def decisions(rows: Sequence[Decision], seed: int, draws: int = 2000) -> dict[str, Any]:
    clusters = Clusters([x.patient for x in rows], [x.site for x in rows])
    y = binary([x.event for x in rows])
    scores = {
        arm: probability([getattr(r, arm) for r in rows])
        for arm in ("solo", "system", "joint")
    }
    quality = {arm: binary([getattr(r, arm + "_ok") for r in rows]) for arm in scores}
    result: dict[str, Any] = {}
    for arm, score in scores.items():
        result[arm] = dict(
            auc=clusters.bootstrap(paired_stat(y, score), seed, draws),
            appropriate=wilson(int(quality[arm].sum()), len(rows)),
        )
        if arm != "joint":
            delta = quality["joint"] - quality[arm]
            result[arm]["joint_gain"] = clusters.bootstrap(
                paired_stat(y, scores["joint"], score), seed, draws
            )
            result[arm]["quality_gain"] = clusters.bootstrap(
                lambda i: float(delta[i].mean()), seed, draws
            )
    discordant = sum(r.disagree for r in rows)
    result["followed"] = (
        wilson(sum(x.followed for x in rows), discordant) if discordant else None
    )
    result["time"] = distribution([r.extra_minutes for r in rows])
    return result
