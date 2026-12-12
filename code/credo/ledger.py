from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

DEPTHS = tuple(f"depth_{n}" for n in range(1, 7))
DYNAMIC = (*DEPTHS, "bleeding", "mucosa", "plaque", "calculus", "smoking", "diabetes")
STATIC = ("torque", "periodontitis", "splinted")
CATEGORIES = ("prosthesis", "system", "connection", "loading")
FLAGS = ("smoking", "diabetes", "periodontitis", "splinted")
SITES = ("A", "B", "C")
WINDOWS = ("retrospective", "silent", "open")
EVENTS = ("bone", "loss", "rescue")


def number(value: Any, field: str, minimum: float | None = 0) -> float:
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"invalid number in {field}")
    if minimum is not None and value < minimum:
        raise ValueError(f"out of range in {field}")
    return float(value)


def tag(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", value):
        raise ValueError("expected coded identifier")
    return value


def strict_keys(data: dict[str, Any], allowed: Sequence[str]) -> None:
    if not isinstance(data, dict) or set(data).difference(allowed):
        raise ValueError("unexpected fields in record")


def distinct(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("duplicate JSON field")
        result[name] = value
    return result


def lines(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf8") as stream:
        for index, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=distinct)
            except ValueError as error:
                raise ValueError(f"malformed data at row {index}") from error
            if not isinstance(row, dict):
                raise ValueError(f"object required at row {index}")
            yield row


@dataclass(frozen=True)
class Film:
    month: float
    path: str

    @classmethod
    def parse(cls, data: dict[str, Any]) -> Film:
        strict_keys(data, ("month", "path"))
        path = data["path"]
        if not isinstance(path, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]+\.(png|jpg|jpeg|tif|tiff)", path
        ):
            raise ValueError("use coded local film names")
        return cls(number(data["month"], "film month"), path)


@dataclass(frozen=True)
class Visit:
    month: float
    values: dict[str, float]
    codes: dict[str, str]
    film: Film | None

    @classmethod
    def parse(cls, row: dict[str, Any]) -> Visit:
        strict_keys(row, ("month", "film", *DYNAMIC, *STATIC, *CATEGORIES))
        month = number(row["month"], "month")
        values = {
            key: number(row[key], key)
            for key in DYNAMIC + STATIC
            if row.get(key) is not None
        }
        codes = {key: tag(row[key]) for key in CATEGORIES if row.get(key) is not None}
        if any(values.get(key, 0) not in (0, 1) for key in FLAGS):
            raise ValueError("non-binary history")
        if values.get("bleeding", 0) > 1:
            raise ValueError("bleeding must be a fraction")
        film = None if row.get("film") is None else Film.parse(row["film"])
        if film and film.month > month:
            raise ValueError("post-visit film")
        return cls(month, values, codes, film)


@dataclass(frozen=True)
class Panel:
    il1b: float
    mmp8: float
    protein: float

    @classmethod
    def parse(cls, row: dict[str, Any]) -> Panel:
        fields = ("il1b", "mmp8", "protein")
        strict_keys(row, fields)
        panel = cls(*(number(row[key], key) for key in fields))
        if not panel.protein:
            raise ValueError("zero protein")
        return panel

    def normalized(self) -> tuple[float, float]:
        return self.il1b / self.protein, self.mmp8 / self.protein


def adjudicate(first: float, second: float, third: float | None) -> float:
    for value in (first, second):
        number(value, "bone change", None)
    if abs(first - second) > 0.2 + 1e-12:
        if third is None:
            raise ValueError("third reading required")
        return number(third, "adjudication", None)
    return (first + second) / 2


@dataclass(frozen=True)
class Outcome:
    time: float
    cause: str

    @property
    def event(self) -> bool:
        return self.cause in EVENTS

    def label(self, horizon: float) -> int | None:
        if self.time <= horizon and self.event:
            return 1
        if self.time >= horizon:
            return 0
        return None

    def quarters(self) -> tuple[int, bool]:
        if self.event and self.time <= 24:
            return math.ceil(self.time / 3), True
        return min(8, int(self.time // 3)), False

    @classmethod
    def parse(cls, data: dict[str, Any]) -> Outcome:
        strict_keys(data, ("observed", "readings", "loss", "rescue", "competing"))
        end = number(data["observed"], "observed")
        events: list[tuple[float, str]] = []
        for key in ("loss", "rescue", "competing"):
            if data.get(key) is not None:
                events.append((number(data[key], key), key))
        last = 0.0
        for item in data.get("readings", []):
            strict_keys(item, ("after", "first", "second", "third"))
            after = number(item["after"], "after")
            if not last < after <= end:
                raise ValueError("invalid follow-up order")
            last = after
            delta = adjudicate(item["first"], item["second"], item.get("third"))
            if delta >= 2:
                events.append((after, "bone"))
        if any(not 0 < t <= end for t, _ in events):
            raise ValueError("event outside observation")
        if not events:
            return cls(end, "censor")
        first = min(t for t, _ in events)
        causes = [name for t, name in events if t == first]
        if "competing" in causes and len(causes) > 1:
            raise ValueError("ambiguous competing event")
        return cls(first, causes[0])


@dataclass(frozen=True)
class Cycle:
    patient: str
    implant: str
    site: str
    window: str
    reference: float
    visits: tuple[Visit, ...]
    panel: Panel | None
    outcome: Outcome
    primary: bool | None = None

    @property
    def index(self) -> float:
        return self.visits[-1].month

    @property
    def key(self) -> tuple[str, float]:
        return self.implant, self.index

    def last_film(self) -> Film | None:
        return max(
            (v.film for v in self.visits if v.film), key=lambda f: f.month, default=None
        )

    def exclusion(self) -> str | None:
        if len(self.visits) < 2:
            return "short_history"
        film = self.last_film()
        if film is None:
            return "no_film"
        if self.index < self.reference:
            return "before_reference"
        if self.window != "retrospective" and self.index - film.month > 18:
            return "outdated"
        return None

    @classmethod
    def parse(cls, row: dict[str, Any]) -> Cycle:
        strict_keys(
            row,
            (
                "patient",
                "implant",
                "site",
                "window",
                "reference",
                "visits",
                "panel",
                "outcome",
                "primary",
            ),
        )
        visits = tuple(Visit.parse(v) for v in row["visits"])
        if not visits or any(a.month >= b.month for a, b in zip(visits, visits[1:])):
            raise ValueError("visits must be strictly ordered")
        if row["site"] not in (*SITES, "D") or row["window"] not in WINDOWS:
            raise ValueError("unknown cohort")
        if "primary" in row and type(row["primary"]) is not bool:
            raise ValueError("invalid primary index flag")
        if row["site"] == "D" and row["window"] != "retrospective":
            raise ValueError("site D is retrospective only")
        panel = None if row.get("panel") is None else Panel.parse(row["panel"])
        return cls(
            tag(row["patient"]),
            tag(row["implant"]),
            row["site"],
            row["window"],
            number(row["reference"], "reference"),
            visits,
            panel,
            Outcome.parse(row["outcome"]),
            row.get("primary"),
        )


def read_cycles(path: Path) -> list[Cycle]:
    patients: dict[str, tuple[str, bool]] = {}
    owners: dict[str, str] = {}
    indices: set[tuple[str, float]] = set()
    histories: dict[tuple[str, float], Visit] = {}
    films: dict[str, str] = {}
    result = []
    from .exports import linked_rows

    source = linked_rows(path) if path.is_dir() else lines(path)
    windows: dict[str, str] = {}
    primary: dict[str, list[bool | None]] = defaultdict(list)
    for row in source:
        cycle = Cycle.parse(row)
        cohort = (cycle.site, cycle.window == "retrospective")
        if patients.setdefault(cycle.patient, cohort) != cohort:
            raise ValueError("patient crosses cohorts")
        if owners.setdefault(cycle.implant, cycle.patient) != cycle.patient:
            raise ValueError("inconsistent implant owner")
        if windows.setdefault(cycle.implant, cycle.window) != cycle.window:
            raise ValueError("implant crosses windows")
        primary[cycle.implant].append(cycle.primary)
        if cycle.key in indices:
            raise ValueError("duplicate index")
        indices.add(cycle.key)
        for visit in cycle.visits:
            if histories.setdefault((cycle.implant, visit.month), visit) != visit:
                raise ValueError("conflicting history")
            if (
                visit.film
                and films.setdefault(visit.film.path, cycle.patient) != cycle.patient
            ):
                raise ValueError("film shared across patients")
        result.append(cycle)
    if not result:
        raise ValueError("empty ledger")
    for flags in primary.values():
        if any(flag is not None for flag in flags) and (
            None in flags or flags.count(True) != 1
        ):
            raise ValueError("one designated index required per implant")
    return result


def development(cycles: Sequence[Cycle]) -> None:
    if not cycles or any(
        c.site not in SITES or c.window != "retrospective" for c in cycles
    ):
        raise ValueError("development sites only")


def first_indices(cycles: Sequence[Cycle]) -> list[Cycle]:
    earliest: dict[str, Cycle] = {}
    for cycle in cycles:
        if cycle.implant not in earliest or earliest[cycle.implant].index > cycle.index:
            earliest[cycle.implant] = cycle
    return list(earliest.values())


def study_indices(cycles: Sequence[Cycle]) -> list[Cycle]:
    chosen = first_indices([c for c in cycles if c.primary is None])
    return chosen + [c for c in cycles if c.primary is True]


def composition(cycles: Sequence[Cycle], horizon: int = 24) -> dict[str, Any]:
    selected = study_indices(cycles)
    labels = [c.outcome.label(horizon) for c in selected]
    observed = [v for v in labels if v is not None]
    return dict(
        patients=len({c.patient for c in selected}),
        implants=len(selected),
        cycles=len(cycles),
        events=sum(observed),
        unknown=labels.count(None),
        rate=sum(observed) / len(observed) if observed else None,
        panels=sum(c.panel is not None for c in selected),
    )


def screening(cycles: Sequence[Cycle]) -> dict[str, Any]:
    excluded = Counter(c.exclusion() for c in cycles if c.exclusion())
    groups: dict[str, list[Cycle]] = defaultdict(list)
    for cycle in cycles:
        if not cycle.exclusion():
            groups[cycle.site].append(cycle)
    return dict(
        exclusions=dict(excluded),
        sites={
            key: composition(rows, 24 if rows[0].window == "retrospective" else 12)
            for key, rows in groups.items()
        },
    )
