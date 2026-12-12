from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .records import Batch
from .tower import FilmCNN, FilmEncoder


@dataclass(frozen=True)
class Design:
    width: int
    heads: int
    dropout: float
    variant: str

    def __post_init__(self) -> None:
        if (
            self.width < 4
            or self.width % 4
            or self.heads < 1
            or self.width % self.heads
        ):
            raise ValueError("incompatible attention width")
        if not 0 <= self.dropout < 1:
            raise ValueError("invalid modality dropout")
        if self.variant not in VARIANTS:
            raise ValueError("unknown refit")

    @property
    def binary(self) -> bool:
        return self.variant in ("binary", "logistic", "cnn", "frozen_head")

    @property
    def image(self) -> bool:
        return self.variant not in ("no_film", "logistic", "record_last")

    @property
    def record(self) -> bool:
        return self.variant not in ("no_record", "cnn", "frozen_head")

    @property
    def panel(self) -> bool:
        return self.variant not in ("no_panel", "cnn", "logistic", "frozen_head")


VARIANTS = (
    "full",
    "no_film",
    "no_record",
    "no_panel",
    "last",
    "frozen",
    "slow",
    "binary",
    "ungated",
    "unguarded",
    "cnn",
    "logistic",
    "frozen_head",
    "record_last",
)


class History(nn.Module):
    frequency: Tensor

    def __init__(self, features: int, design: Design) -> None:
        super().__init__()
        width = design.width
        self.entry = nn.Linear(features, width)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width,
                design.heads,
                dim_feedforward=width * 4,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(12)
        )
        self.norm = nn.LayerNorm(width)
        self.register_buffer(
            "frequency",
            torch.exp(
                -torch.arange(0, width, 2) * torch.log(torch.tensor(10000.0)) / width
            ),
        )

    def forward(self, batch: Batch) -> Tensor:
        hidden = self.entry(batch.visits)
        steps = torch.arange(hidden.size(1), device=hidden.device)
        phase = steps[:, None] * self.frequency
        hidden = hidden + torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        padding = steps[None, :] >= batch.lengths[:, None]
        for layer in self.layers:
            hidden = layer(hidden, src_key_padding_mask=padding)
        final = hidden[
            torch.arange(len(batch.lengths), device=hidden.device), batch.lengths - 1
        ]
        return cast(Tensor, self.norm(final))


class Fluid(nn.Module):
    def __init__(self, width: int, drop: float) -> None:
        super().__init__()
        self.drop = drop
        self.project = nn.Sequential(
            nn.Linear(2, width), nn.GELU(), nn.Linear(width, width)
        )

    def forward(self, batch: Batch) -> Tensor:
        present = batch.present
        if self.training:
            present = present & (
                torch.rand(present.shape, device=present.device) >= self.drop
            )
        return cast(
            Tensor, self.project(batch.panel).masked_fill(~present[:, None], 0.0)
        )


class Trajectory(nn.Module):
    def __init__(self, features: int, design: Design, tower: nn.Module | None) -> None:
        super().__init__()
        self.design = design
        self.history: History | None = None
        self.single: nn.Linear | None = None
        self.fluid: Fluid | None = None
        self.image: FilmCNN | FilmEncoder | None = None
        parts = 0
        width = design.width
        if design.image:
            if design.variant == "cnn":
                self.image = FilmCNN(width)
            else:
                if tower is None:
                    raise ValueError("missing backbone")
                self.image = FilmEncoder(
                    tower, design.variant not in ("frozen", "frozen_head")
                )
            parts += self.image.width
        if design.record:
            if design.variant in ("last", "record_last", "logistic"):
                if design.variant != "logistic":
                    self.single = nn.Linear(features, width)
                parts += features if design.variant == "logistic" else width
            else:
                self.history = History(features, design)
                parts += width
        if design.panel:
            self.fluid = Fluid(width, design.dropout)
            parts += width
        self.head: nn.Module
        if design.variant in ("cnn", "logistic", "frozen_head"):
            self.head = nn.Linear(parts, 1)
        else:
            self.head = nn.Sequential(
                nn.LayerNorm(parts),
                nn.Linear(parts, width),
                nn.GELU(),
                nn.Linear(width, 1 if design.binary else 8),
            )

    def forward(self, batch: Batch) -> Tensor:
        parts = []
        if self.image is not None:
            if batch.images is None:
                raise ValueError("film required")
            parts.append(self.image(batch.images))
        if self.history is not None:
            parts.append(self.history(batch))
        elif self.single is not None:
            parts.append(self.single(batch.last()))
        elif self.design.record:
            parts.append(batch.last())
        if self.fluid is not None:
            parts.append(self.fluid(batch))
        return cast(Tensor, self.head(torch.cat(parts, dim=1)))


def censored(logits: Tensor, periods: Tensor, event: Tensor) -> Tensor:
    if (
        logits.ndim != 2
        or logits.size(1) != 8
        or periods.shape != event.shape
        or periods.shape != (len(logits),)
    ):
        raise ValueError("expected eight logits and aligned vectors")
    if ((periods < 0) | (periods > 8) | (event & (periods == 0))).any():
        raise ValueError("invalid follow-up")
    steps = torch.arange(1, 9, device=logits.device)
    observed = steps <= periods[:, None]
    targets = (steps == periods[:, None]) & event[:, None]
    terms = F.binary_cross_entropy_with_logits(
        logits.float(), targets.float(), reduction="none"
    )
    return (terms * observed).sum(dim=1)


def objective(logits: Tensor, batch: Batch) -> Tensor:
    if logits.size(1) == 1:
        mask = batch.binary >= 0
        if not mask.any():
            raise ValueError("no mature binary observations")
        return F.binary_cross_entropy_with_logits(
            logits[mask, 0].float(), batch.binary[mask].float()
        )
    if not batch.periods.any():
        raise ValueError("empty risk set")
    return censored(logits, batch.periods, batch.event).mean()


def incidence(logits: Tensor) -> Tensor:
    return -torch.expm1(F.logsigmoid(-logits.double()).cumsum(dim=1))
