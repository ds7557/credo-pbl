from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from .ledger import CATEGORIES, DYNAMIC, STATIC, Cycle, Visit, development


def mode(values: list[str]) -> str:
    counts = Counter(values)
    return min(counts, key=lambda value: (-counts[value], value))


@dataclass
class Reference:
    numeric: dict[str, float]
    codes: dict[str, str]

    @classmethod
    def fit(
        cls, visits: Sequence[Visit], fallback: Reference | None = None
    ) -> Reference:
        numeric = {}
        codes = {}
        for key in STATIC + DYNAMIC:
            entries = [v.values[key] for v in visits if key in v.values]
            if entries:
                numeric[key] = float(median(entries))
            elif fallback:
                numeric[key] = fallback.numeric[key]
            else:
                raise ValueError(f"no development measurements for {key}")
        for key in CATEGORIES:
            observed = [v.codes[key] for v in visits if key in v.codes]
            if observed:
                codes[key] = mode(observed)
            elif fallback:
                codes[key] = fallback.codes[key]
            else:
                raise ValueError(f"no development categories for {key}")
        return cls(numeric, codes)


@dataclass
class RecordBook:
    sites: dict[str, Reference]
    vocabulary: dict[str, list[str]]
    mean: Tensor
    scale: Tensor
    panel_mean: Tensor
    panel_scale: Tensor

    @classmethod
    def fit(cls, cycles: Sequence[Cycle]) -> RecordBook:
        development(cycles)
        unique = {(c.implant, v.month): (c.site, v) for c in cycles for v in c.visits}
        visits = [v for _, v in unique.values()]
        fallback = Reference.fit(visits)
        sites = {"pooled": fallback}
        for site in {c.site for c in cycles}:
            sites[site] = Reference.fit(
                [v for s, v in unique.values() if s == site], fallback
            )
        vocabulary = {
            k: sorted({v.codes[k] for v in visits if k in v.codes}) for k in CATEGORIES
        }
        panels = [c.panel.normalized() for c in cycles if c.panel]
        panel = torch.tensor(panels or [(0.0, 0.0)])
        stats = cls(
            sites,
            vocabulary,
            torch.zeros(1),
            torch.ones(1),
            panel.mean(0),
            spread(panel),
        )
        distinct: dict[tuple[str, float], Tensor] = {}
        for cycle in sorted(cycles, key=lambda c: len(c.visits), reverse=True):
            for visit, values in zip(cycle.visits, stats.raw(cycle)):
                distinct.setdefault((cycle.implant, visit.month), values)
        records = torch.stack(list(distinct.values()))
        stats.mean = records.mean(0)
        stats.scale = spread(records)
        return stats

    def names(self) -> list[str]:
        labels = [*DYNAMIC, *STATIC, "interval"]
        for field, values in self.vocabulary.items():
            labels.extend(f"{field}_{item}" for item in values)
            labels.append(f"{field}_unseen")
        return labels

    def raw(self, cycle: Cycle) -> Tensor:
        ref = self.sites.get(cycle.site, self.sites["pooled"])
        history = ref.numeric.copy()
        previous = cycle.visits[0].month
        rows = []
        for visit in cycle.visits:
            history.update(visit.values)
            row = [history[k] for k in DYNAMIC]
            row.extend(visit.values.get(k, ref.numeric[k]) for k in STATIC)
            row.append(visit.month - previous)
            previous = visit.month
            for field, values in self.vocabulary.items():
                actual = visit.codes.get(field, ref.codes[field])
                row.extend(float(actual == v) for v in values)
                row.append(float(actual not in values))
            rows.append(row)
        return torch.tensor(rows, dtype=torch.float32)

    def trajectory(self, cycle: Cycle) -> Tensor:
        return (self.raw(cycle) - self.mean) / self.scale

    def fluid(self, cycle: Cycle) -> Tensor:
        if not cycle.panel:
            return torch.zeros(2)
        return (
            torch.tensor(cycle.panel.normalized()) - self.panel_mean
        ) / self.panel_scale


def spread(data: Tensor) -> Tensor:
    scale = data.std(0, correction=0)
    return torch.where(scale < 1e-6, torch.ones_like(scale), scale)


@dataclass(frozen=True)
class ImageSpec:
    side: int
    mean: tuple[float, ...]
    deviation: tuple[float, ...]
    resample: int = 3

    @classmethod
    def local(cls, root: Path) -> ImageSpec:
        import json

        data = json.loads((root / "preprocessor_config.json").read_text())
        data = data.get("image_processor", data)
        size = data["size"]
        if size["height"] != size["width"] or not data.get("do_resize", True):
            raise ValueError("square resize required")
        if (
            not data.get("do_rescale", True)
            or abs(data.get("rescale_factor", 1 / 255) - 1 / 255) > 1e-8
        ):
            raise ValueError("unexpected pixel scaling")
        return cls(
            size["height"],
            tuple(data["image_mean"]),
            tuple(data["image_std"]),
            data.get("resample", 3),
        )

    def read(self, root: Path, cycle: Cycle) -> Tensor:
        film = cycle.last_film()
        if not film:
            raise ValueError("missing image")
        path = root / film.path
        if path.resolve().parent != root.resolve():
            raise ValueError("invalid film location")
        with Image.open(path) as image:
            if image.mode not in ("L", "RGB"):
                raise ValueError("window films to eight bits first")
            pixels = image.convert("RGB").resize(
                (self.side, self.side), Image.Resampling(self.resample)
            )
            x = torch.from_numpy(np.array(pixels)).permute(2, 0, 1).float() / 255
        return (x - torch.tensor(self.mean)[:, None, None]) / torch.tensor(
            self.deviation
        )[:, None, None]


@dataclass
class Batch:
    images: Tensor | None
    visits: Tensor
    lengths: Tensor
    panel: Tensor
    present: Tensor
    periods: Tensor
    event: Tensor
    binary: Tensor

    def last(self) -> Tensor:
        return self.visits[
            torch.arange(len(self.lengths), device=self.lengths.device),
            self.lengths - 1,
        ]


@dataclass
class Reader:
    book: RecordBook
    films: Path
    spec: ImageSpec | None
    device: torch.device

    def batch(self, rows: Sequence[Cycle]) -> Batch:
        if not rows:
            raise ValueError("empty batch")
        images = None
        if self.spec:
            images = torch.stack([self.spec.read(self.films, c) for c in rows]).to(
                self.device
            )
        visits = [self.book.trajectory(c) for c in rows]
        quarters, events = zip(*(c.outcome.quarters() for c in rows))
        labels = [c.outcome.label(12) for c in rows]
        return Batch(
            images,
            pad_sequence(visits, batch_first=True).to(self.device),
            torch.tensor([len(v) for v in visits], device=self.device),
            torch.stack([self.book.fluid(c) for c in rows]).to(self.device),
            torch.tensor([bool(c.panel) for c in rows], device=self.device),
            torch.tensor(quarters, device=self.device),
            torch.tensor(events, device=self.device),
            torch.tensor([-1 if v is None else v for v in labels], device=self.device),
        )
