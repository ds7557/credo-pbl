from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from .ledger import (
    CATEGORIES,
    DYNAMIC,
    STATIC,
    Cycle,
    Visit,
    composition,
    first_indices,
    study_indices,
)
from .statistics import vector, wilson
from .windows import distribution


def gaps(visits: Sequence[Visit]) -> dict[str, Any]:
    if not visits:
        raise ValueError("missing visits")
    fields = {}
    required = DYNAMIC + STATIC + CATEGORIES
    complete = 0
    for key in required:
        n = sum(key not in v.values and key not in v.codes for v in visits)
        fields[key] = dict(missing=n, rate=n / len(visits))
    for row in visits:
        complete += int(all(k in row.values or k in row.codes for k in required))
    return dict(
        fields=fields,
        complete=complete,
        n=len(visits),
        complete_fraction=complete / len(visits),
    )


def carry_audit(rows: Sequence[Cycle]) -> dict[str, Any]:
    totals: Counter[str] = Counter()
    carried: Counter[str] = Counter()
    defaulted: Counter[str] = Counter()
    distances: dict[str, list[float | None]] = defaultdict(list)
    counted: set[tuple[str, float]] = set()
    for cycle in sorted(rows, key=lambda c: c.index, reverse=True):
        last: dict[str, float] = {}
        for visit in cycle.visits:
            key = cycle.implant, visit.month
            for field in DYNAMIC:
                if field in visit.values:
                    last[field] = visit.month
                elif key not in counted:
                    totals[field] += 1
                    if field in last:
                        carried[field] += 1
                        distances[field].append(visit.month - last[field])
                    else:
                        defaulted[field] += 1
            counted.add(key)
    return {
        k: dict(
            missing=n,
            carried=carried[k],
            fallback=defaulted[k],
            age=distribution(distances[k]),
        )
        for k, n in totals.items()
    }


def case_mix(rows: Sequence[Cycle]) -> dict[str, Any]:
    if not rows:
        raise ValueError("empty cohort")
    initial = study_indices(rows)
    lengths = [len(c.visits) for c in initial]
    gaps_months = [
        b.month - a.month for c in initial for a, b in zip(c.visits, c.visits[1:])
    ]
    index = [c.visits[-1] for c in initial]
    binary_fields = {}
    for key in ("periodontitis", "smoking", "diabetes", "splinted"):
        known = [v.values[key] for v in index if key in v.values]
        binary_fields[key] = wilson(int(sum(known)), len(known)) if known else None
    prostheses = Counter(v.codes.get("prosthesis", "unrecorded") for v in index)
    timelines = {c.implant: c.index for c in first_indices(rows)}
    followup: dict[str, float] = defaultdict(float)
    for entry in rows:
        duration = entry.index + entry.outcome.time - timelines[entry.implant]
        followup[entry.implant] = max(duration, followup[entry.implant])
    panels = sum(c.panel is not None for c in initial)
    return dict(
        visits=distribution([float(n) for n in lengths]),
        interval=distribution(gaps_months),
        observable_time=distribution(list(followup.values())),
        history=binary_fields,
        prostheses=dict(prostheses),
        panel=wilson(panels, len(initial)),
    )


def history_quality(rows: Sequence[Cycle]) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[Cycle]] = defaultdict(list)
    for row in rows:
        groups[row.window, row.site].append(row)
    result: dict[str, Any] = {}
    for (window, site), items in groups.items():
        visits = {(c.implant, v.month): v for c in items for v in c.visits}
        films = [r.last_film() for r in items]
        ages = [c.index - f.month for c, f in zip(items, films) if f]
        result.setdefault(window, {})[site] = dict(
            missing=gaps(list(visits.values())),
            carry=carry_audit(items),
            mix=case_mix(items),
            film_age=distribution(ages),
        )
    return result


def film_audit(rows: Sequence[Cycle], root: Path) -> dict[str, Any]:
    by_name: dict[str, str] = {}
    by_pixels: dict[str, str] = {}
    shape: Counter[str] = Counter()
    duplicate = 0
    flat = 0
    for row in rows:
        for visit in row.visits:
            if not visit.film:
                continue
            name = visit.film.path
            if name in by_name:
                if by_name[name] != row.patient:
                    raise ValueError("cross-patient film")
                continue
            path = root / name
            if path.resolve().parent != root.resolve():
                raise ValueError("film outside study")
            with Image.open(path) as film:
                if film.mode not in ("L", "RGB"):
                    raise ValueError("windowing required")
                key = f"{film.width}x{film.height}"
                shape[key] += 1
                pixels = np.array(film.convert("RGB"))
                flat += int(np.ptp(pixels) == 0)
                digest = hashlib.sha256(key.encode() + pixels.tobytes()).hexdigest()
            if digest in by_pixels:
                if by_pixels[digest] != row.patient:
                    raise ValueError("identical films in different patients")
                duplicate += 1
            by_name[name] = row.patient
            by_pixels[digest] = row.patient
    return dict(
        files=len(by_name),
        unique=len(by_pixels),
        repeated=duplicate,
        constant=flat,
        dimensions=dict(shape),
    )


@dataclass(frozen=True)
class Reading:
    first: float
    second: float
    resolved: float | None

    def __post_init__(self) -> None:
        vector([self.first, self.second])
        if self.resolved is not None:
            vector([self.resolved])


def agreement(readings: Sequence[Reading]) -> dict[str, Any]:
    if len(readings) < 2:
        raise ValueError("paired readings required")
    diffs = vector([r.first - r.second for r in readings])
    referred = np.abs(diffs) > 0.2 + 1e-12
    resolved = np.array([r.resolved is not None for r in readings])
    bias = float(diffs.mean())
    deviation = float(diffs.std(ddof=1))
    sem = deviation / math.sqrt(2)
    first = np.array([r.first >= 2 for r in readings])
    second = np.array([r.second >= 2 for r in readings])
    agreement = float((first == second).mean())
    chance = float(
        first.mean() * second.mean() + (1 - first.mean()) * (1 - second.mean())
    )
    return dict(
        n=len(readings),
        mean_difference=bias,
        limits=[bias - 1.96 * deviation, bias + 1.96 * deviation],
        sem=sem,
        mdc=1.96 * math.sqrt(2) * sem,
        referred=int(referred.sum()),
        unresolved=int((referred & ~resolved).sum()),
        agreement=agreement,
        kappa=(agreement - chance) / (1 - chance) if chance < 1 else None,
    )


def reconcile(rows: Sequence[Cycle]) -> dict[str, Any]:
    reference = json.loads(Path(__file__).with_name("cohort_counts.json").read_text())
    measured: dict[str, Any] = {}
    differences = []
    unavailable = []
    for window, target in reference.items():
        combined = window == "prospective"
        subset = [
            r
            for r in rows
            if (r.window != "retrospective" if combined else r.window == window)
        ]
        if not subset:
            unavailable.append(window)
            continue
        retrospective = window == "retrospective"
        included = [r for r in subset if not r.exclusion()] if retrospective else subset
        horizon = 24 if retrospective else 12
        counts = composition(included, horizon)
        counts["unrepresented_implants"] = (
            len({r.implant for r in included}) - counts["implants"]
        )
        if combined:
            counts = {key: counts[key] for key in ("patients", "implants", "panels")}
        measured[window] = counts
        for field, expected in target.items():
            if isinstance(expected, dict):
                site_rows = [r for r in included if r.site == field]
                counts[field] = composition(site_rows, horizon)
                pairs = [
                    (f"{field}.{key}", counts[field][key], value)
                    for key, value in expected.items()
                ]
            else:
                pairs = [(field, counts[field], expected)]
            for label, observed, published in pairs:
                if observed != published:
                    differences.append(
                        dict(
                            window=window,
                            field=label,
                            observed=observed,
                            published=published,
                        )
                    )
    return dict(measured=measured, differences=differences, missing_windows=unavailable)
