from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

from .ledger import Cycle
from .partition import Replay, eligible, folds
from .records import ImageSpec


def canonical(data: Any) -> bytes:
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf8")


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frozen_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, weight in model.named_parameters():
        if weight.requires_grad:
            continue
        value = weight.detach().cpu().contiguous()
        digest.update(canonical([name, list(value.shape), str(value.dtype)]))
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def replay_rows(replay: Replay | None) -> list[Cycle]:
    if replay is None:
        return []
    return [c for site in sorted(replay.strata) for c in replay.strata[site]]


def training_digest(
    rows: Sequence[Cycle], replay: Replay | None, films: Path, spec: ImageSpec | None
) -> str:
    digest = hashlib.sha256()
    digest.update(canonical(asdict(spec) if spec else None))
    files: dict[str, str] = {}
    for sample in (rows, replay_rows(replay)):
        digest.update(canonical(len(sample)))
        for row in sample:
            digest.update(canonical(asdict(row)))
            if spec:
                film = row.last_film()
                if not film:
                    raise ValueError("film missing before fit")
                if film.path not in files:
                    path = films / film.path
                    if path.resolve().parent != films.resolve():
                        raise ValueError("film location outside cohort")
                    files[film.path] = file_digest(path)
    digest.update(canonical(files))
    return digest.hexdigest()


@dataclass(frozen=True)
class PartitionSummary:
    cycles: int
    patients: int
    implants: int
    mature: int
    events: int
    censored: int
    quarters: int
    by_site: dict[str, int]


def summarize(rows: Sequence[Cycle]) -> PartitionSummary:
    labels = [r.outcome.label(12) for r in rows]
    groups = {
        site: sum(r.site == site for r in rows)
        for site in sorted({c.site for c in rows})
    }
    return PartitionSummary(
        len(rows),
        len({x.patient for x in rows}),
        len({x.implant for x in rows}),
        sum(y is not None for y in labels),
        labels.count(1),
        labels.count(None),
        sum(x.outcome.quarters()[0] for x in rows),
        groups,
    )


def plan(rows: Sequence[Cycle], seed: int, binary: bool) -> list[dict[str, Any]]:
    source = [
        r
        for r in rows
        if not r.exclusion() and r.site != "D" and r.window == "retrospective"
    ]
    reports = []
    for number, fold in enumerate(folds(source, seed), 1):
        fit = eligible(fold.fit, binary)
        if not fit:
            raise ValueError("empty training fold")
        train = summarize(fit)
        calibration = summarize(fold.calibration)
        held = summarize(fold.held)
        notices = []
        if not train.events:
            notices.append("no observed annual events in fit")
        if held.mature == held.events or not held.events:
            notices.append("single class in held fold")
        if not calibration.events or calibration.events == calibration.mature:
            notices.append("annual calibration lacks both outcomes")
        unseen = set(held.by_site) - set(train.by_site)
        if unseen:
            notices.append("site statistics require pooled fallback")
        reports.append(
            dict(
                fold=number,
                train=train,
                calibration=calibration,
                held=held,
                notices=notices,
            )
        )
    return reports
