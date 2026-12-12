from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

from .ledger import CATEGORIES, DYNAMIC, STATIC, tag

KEY = ("implant", "month")
TABLES = {
    "implants": ("patient", "implant", "site", "window", "reference", "index_month"),
    "visits": (*KEY, *DYNAMIC, *STATIC, *CATEGORIES, "film", "film_month"),
    "cycles": (*KEY, "observed", "loss", "rescue", "competing"),
    "picf": (*KEY, "il1b", "mmp8", "protein"),
    "readings": (*KEY, "after", "first", "second", "third"),
}
Key = tuple[str, float]


def table(root: Path, name: str) -> Iterator[dict[str, str]]:
    path = root / (name + ".csv")
    if name in ("picf", "readings") and not path.exists():
        return
    if not path.is_file() or path.resolve().parent != root.resolve():
        raise ValueError(f"missing or invalid {name} table")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if sorted(header) != sorted(TABLES[name]):
            raise ValueError(f"unexpected {name} columns")
        for n, values in enumerate(reader, 2):
            if len(values) != len(header):
                raise ValueError(f"invalid {name} row {n}")
            yield dict(zip(header, (value.strip() for value in values)))


def numeric(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError:
        raise ValueError("invalid number in cohort export") from None
    if not math.isfinite(parsed):
        raise ValueError("nonfinite number in cohort export")
    return parsed


def keyed(root: Path, name: str) -> Iterator[tuple[Key, dict[str, str]]]:
    seen: set[Key] = set()
    for row in table(root, name):
        key = tag(row.pop("implant")), numeric(row.pop("month"))
        if name != "readings" and key in seen:
            raise ValueError(f"duplicate {name} key")
        seen.add(key)
        yield key, row


def visit_row(month: float, row: dict[str, str]) -> dict[str, Any]:
    data: dict[str, Any] = {"month": month}
    for key in DYNAMIC + STATIC:
        if row[key]:
            data[key] = numeric(row[key])
    for key in CATEGORIES:
        if row[key]:
            data[key] = row[key]
    if bool(row["film"]) != bool(row["film_month"]):
        raise ValueError("incomplete film pair")
    if row["film"]:
        data["film"] = dict(path=row["film"], month=numeric(row["film_month"]))
    return data


def linked_rows(root: Path) -> Iterator[dict[str, Any]]:
    identities: dict[str, dict[str, Any]] = {}
    anchors = {}
    for row in table(root, "implants"):
        name = tag(row["implant"])
        if name in identities:
            raise ValueError("duplicate implant")
        anchors[name] = numeric(row.pop("index_month"))
        identities[name] = {**row, "reference": numeric(row["reference"])}
    histories: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (implant, month), data in keyed(root, "visits"):
        if implant not in identities:
            raise ValueError("orphan visit")
        histories[implant].append(visit_row(month, data))
    for history in histories.values():
        history.sort(key=lambda x: x["month"])
    outcomes = dict(keyed(root, "cycles"))
    if any((implant, index) not in outcomes for implant, index in anchors.items()):
        raise ValueError("missing designated index cycle")
    panels = {}
    for key, data in keyed(root, "picf"):
        if key not in outcomes:
            raise ValueError("orphan panel")
        if not all(data.values()):
            raise ValueError("incomplete panel")
        panels[key] = {field: numeric(value) for field, value in data.items()}
    readings: dict[Key, list[dict[str, float]]] = defaultdict(list)
    for key, data in keyed(root, "readings"):
        if key not in outcomes:
            raise ValueError("orphan reading")
        readings[key].append(
            {k: numeric(v) for k, v in data.items() if k != "third" or v}
        )
    for key, record in sorted(outcomes.items()):
        implant, month = key
        prior = [v for v in histories[implant] if v["month"] <= month]
        if not prior or prior[-1]["month"] != month:
            raise ValueError("cycle has no corresponding visit")
        outcome: dict[str, Any] = {
            k: numeric(v) for k, v in record.items() if k == "observed" or v
        }
        outcome["readings"] = sorted(readings[key], key=lambda x: x["after"])
        yield dict(
            **identities[implant],
            visits=prior,
            outcome=outcome,
            panel=panels.get(key),
            primary=month == anchors[implant],
        )
