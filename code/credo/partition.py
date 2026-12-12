from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterator, Sequence

from .ledger import Cycle, development, first_indices


@dataclass(frozen=True)
class Fold:
    fit: list[Cycle]
    calibration: list[Cycle]
    held: list[Cycle]

    def validate(self) -> None:
        seen: set[str] = set()
        for part in (self.fit, self.calibration, self.held):
            development(part)
            patients = {c.patient for c in part}
            if seen.intersection(patients):
                raise ValueError("overlapping patients")
            seen.update(patients)


def grouped(rows: Sequence[Cycle], count: int, seed: int) -> list[list[Cycle]]:
    development(rows)
    rng = random.Random(seed)
    patients: dict[str, list[Cycle]] = defaultdict(list)
    for row in rows:
        patients[row.patient].append(row)
    if not 2 <= count <= len(patients):
        raise ValueError("insufficient patients for split")
    strata: dict[tuple[str, bool], list[str]] = defaultdict(list)
    for patient, cycles in patients.items():
        positive = any(c.outcome.label(12) == 1 for c in cycles)
        strata[cycles[0].site, positive].append(patient)
    result: list[list[Cycle]] = [[] for _ in range(count)]
    offset = 0
    for key in sorted(strata):
        members = sorted(strata[key])
        rng.shuffle(members)
        for index, name in enumerate(members):
            result[(index + offset) % count].extend(patients[name])
        offset = (offset + len(members)) % count
    return result


def folds(rows: Sequence[Cycle], seed: int) -> Iterator[Fold]:
    groups = grouped(rows, 5, seed)
    for index, held in enumerate(groups):
        other = [r for j, group in enumerate(groups) if j != index for r in group]
        calibration, *rest = grouped(other, 5, seed + index + 1)
        fold = Fold([r for subset in rest for r in subset], calibration, held)
        fold.validate()
        yield fold


def allocate(counts: dict[str, int], size: int) -> dict[str, int]:
    total = sum(counts.values())
    if not 0 < size <= total or any(n <= 0 for n in counts.values()):
        raise ValueError("insufficient protected implants")
    quotas = {k: size * v / total for k, v in counts.items()}
    assigned = {k: int(q) for k, q in quotas.items()}
    order = sorted(counts, key=lambda key: (assigned[key] - quotas[key], key))
    for key in order[: size - sum(assigned.values())]:
        assigned[key] += 1
    return assigned


@dataclass
class Replay:
    strata: dict[str, list[Cycle]]

    @classmethod
    def protect(cls, archive: Sequence[Cycle], size: int, seed: int) -> Replay:
        development(archive)
        rng = random.Random(seed)
        levels: dict[str, list[Cycle]] = defaultdict(list)
        for cycle in first_indices(archive):
            levels[cycle.site].append(cycle)
        quota = allocate({k: len(v) for k, v in levels.items()}, size)
        return cls(
            {
                key: rng.sample(sorted(items, key=lambda c: c.implant), quota[key])
                for key, items in levels.items()
                if quota[key]
            }
        )

    def draw(self, n: int, rng: random.Random) -> list[Cycle]:
        names = sorted(self.strata)
        weights = [len(self.strata[k]) for k in names]
        sites = rng.choices(names, weights=weights, k=n)
        return [rng.choice(self.strata[s]) for s in sites]


def batches(
    current: Sequence[Cycle],
    archive: Replay | None,
    batch: int,
    fraction: float,
    seed: int,
) -> Iterator[list[Cycle]]:
    if batch < 2 or not 0 <= fraction < 1 or (fraction > 0 and not archive):
        raise ValueError("invalid replay schedule")
    if batch * (1 - fraction) < 1:
        raise ValueError("no room for fresh cycles")
    rng = random.Random(seed)
    fresh = list(current)
    rng.shuffle(fresh)
    index = 0
    used = 0
    while fresh:
        index += 1
        replay = round(index * batch * fraction) - used
        used += replay
        needed = batch - replay
        selected = fresh[:needed]
        del fresh[:needed]
        if len(selected) < needed:
            selected.extend(rng.choices(current, k=needed - len(selected)))
        if archive and replay:
            selected.extend(archive.draw(replay, rng))
        rng.shuffle(selected)
        yield selected


def eligible(rows: Sequence[Cycle], binary: bool) -> list[Cycle]:
    return [
        r
        for r in rows
        if not r.exclusion()
        and (r.outcome.label(12) is not None if binary else r.outcome.quarters()[0] > 0)
    ]


def check_archive(rows: Sequence[Cycle], all_cycles: Sequence[Cycle]) -> None:
    development(rows)
    known = {c.patient for c in all_cycles}
    implants = {c.implant for c in all_cycles}
    films = {v.film.path for c in all_cycles for v in c.visits if v.film}
    for row in rows:
        if row.patient in known or row.implant in implants:
            raise ValueError("archive overlaps study records")
        if any(v.film and v.film.path in films for v in row.visits):
            raise ValueError("archive film overlap")


def historical_replay(
    rows: Sequence[Cycle], capacity: int, seed: int, binary: bool
) -> tuple[list[Cycle], Replay]:
    development(rows)
    last: dict[str, float] = {}
    for cycle in rows:
        last[cycle.implant] = max(last.get(cycle.implant, cycle.index), cycle.index)
    history = []
    current = []
    for cycle in rows:
        elapsed = last[cycle.implant] - cycle.index
        if elapsed == 0:
            current.append(cycle)
        elif cycle.outcome.time <= elapsed:
            history.append(cycle)
    prior = eligible(history, binary)
    if not prior or not capacity:
        raise ValueError("no mature historical cycles for fold replay")
    count = min(capacity, len({x.implant for x in prior}))
    return eligible(current, binary), Replay.protect(prior, count, seed)
