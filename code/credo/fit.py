from __future__ import annotations

import logging
import os
import random
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
from omegaconf import OmegaConf
from torch import Tensor
from torch import distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .hazards import Design, incidence, objective
from .ledger import Cycle
from .partition import Replay, batches
from .provenance import frozen_digest, training_digest
from .records import Reader


@dataclass(frozen=True)
class Schedule:
    batch: int
    epochs: int
    rate: float
    capacity: int
    fraction: float
    width: int
    heads: int
    dropout: float
    seed: int
    variant: str
    amp: bool
    weight_decay: float

    @property
    def design(self) -> Design:
        return Design(self.width, self.heads, self.dropout, self.variant)

    def __post_init__(self) -> None:
        if self.batch < 2 or self.epochs < 1 or self.rate <= 0:
            raise ValueError("invalid training schedule")
        if (
            self.capacity < 0
            or not 0 <= self.fraction < 1
            or bool(self.capacity) != bool(self.fraction)
        ):
            raise ValueError("inconsistent replay settings")
        if self.weight_decay < 0 or not 0 <= self.seed < 2**32:
            raise ValueError("invalid engineering settings")
        if not isinstance(self.amp, bool):
            raise ValueError("amp must be boolean")
        self.design


def settings(file: Path, overrides: list[str]) -> Schedule:
    config = OmegaConf.load(file)
    OmegaConf.set_struct(config, True)
    resolved = OmegaConf.merge(config, OmegaConf.from_dotlist(overrides))
    return Schedule(**dict(resolved.paper), **dict(resolved.engineering))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass(frozen=True)
class Workers:
    rank: int
    size: int
    device: torch.device

    def share(self, group: list[Cycle]) -> list[Cycle]:
        if len(group) % self.size:
            raise ValueError("global batch must divide evenly")
        return group[self.rank :: self.size]

    def wrap(self, model: nn.Module) -> nn.Module:
        model = model.to(self.device)
        if self.size == 1:
            return model
        ids = [self.device.index] if self.device.type == "cuda" else None
        return DistributedDataParallel(model, device_ids=ids)


@contextmanager
def workers() -> Iterator[Workers]:
    size = int(os.environ.get("WORLD_SIZE", "1"))
    cuda = torch.cuda.is_available()
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    if size > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    try:
        yield Workers(dist.get_rank() if size > 1 else 0, size, device)
    finally:
        if size > 1:
            dist.destroy_process_group()


def atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        torch.save(payload, staging)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def rng_state(device: torch.device) -> dict[str, Any]:
    algorithm, keys, position, gauss, last = np.random.get_state()
    return dict(
        torch=torch.get_rng_state(),
        python=random.getstate(),
        numpy=(algorithm, np.asarray(keys).tolist(), position, gauss, last),
        cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )


def restore_rng(state: dict[str, Any], device: torch.device) -> None:
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    algorithm, keys, position, gauss, last = state["numpy"]
    np.random.set_state(
        (algorithm, np.array(keys, dtype=np.uint32), position, gauss, last)
    )
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


@dataclass(frozen=True)
class Prediction:
    cycle: Cycle
    risks: tuple[float, ...]
    hazards: tuple[float, ...]

    @property
    def annual(self) -> float:
        return self.risks[3] if len(self.risks) == 8 else self.risks[0]


class Trainer:
    def __init__(
        self, model: nn.Module, reader: Reader, run: Schedule, team: Workers
    ) -> None:
        self.team = team
        self.run = run
        self.reader = reader
        self.frozen = frozen_digest(model)
        self.population: str | None = None
        self.module = model
        self.net = team.wrap(model)
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            self.params, lr=run.rate, weight_decay=run.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=run.epochs
        )
        self.epoch = 0
        self.steps = 0

    def step(self, rows: list[Cycle]) -> float:
        self.net.train()
        batch = self.reader.batch(self.team.share(rows))
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=self.team.device.type,
            dtype=torch.bfloat16,
            enabled=self.run.amp,
        ):
            logits = self.net(batch)
            loss = objective(logits, batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite objective")
        torch.autograd.backward(loss)
        norm = torch.nn.utils.get_total_norm(
            [p.grad for p in self.params if p.grad is not None], error_if_nonfinite=True
        )
        if norm.item() == 0:
            raise FloatingPointError("zero gradient")
        self.optimizer.step()
        self.steps += 1
        result = loss.detach()
        if self.team.size > 1:
            dist.all_reduce(result)
        return float(result) / self.team.size

    def save(self, path: Path) -> None:
        state = rng_state(self.team.device)
        states: list[Any] = [None] * self.team.size
        if self.team.size > 1:
            dist.all_gather_object(states, state)
        else:
            states[0] = state
        if not self.team.rank:
            payload = dict(
                frozen=self.frozen,
                population=self.population,
                epoch=self.epoch,
                steps=self.steps,
                schedule=asdict(self.run),
                random_states=states,
                model={
                    k: v.detach().cpu()
                    for k, v in self.module.named_parameters()
                    if v.requires_grad
                },
                optimizer=self.optimizer.state_dict(),
                scheduler=self.scheduler.state_dict(),
                book=asdict(self.reader.book),
            )
            atomic(path, payload)
        if self.team.size > 1:
            dist.barrier()

    def resume(self, path: Path) -> None:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (
            saved["schedule"] != asdict(self.run)
            or len(saved["random_states"]) != self.team.size
        ):
            raise ValueError("incompatible schedule or worker count")
        for key, value in asdict(self.reader.book).items():
            other = saved["book"][key]
            matches = (
                torch.equal(value, other)
                if isinstance(value, Tensor)
                else value == other
            )
            if not matches:
                raise ValueError("preprocessing mismatch")
        trainable = {k for k, v in self.module.named_parameters() if v.requires_grad}
        if trainable != set(saved["model"]):
            raise ValueError("parameter layout mismatch")
        if saved["frozen"] != self.frozen:
            raise ValueError("frozen backbone mismatch")
        self.population = saved["population"]
        self.module.load_state_dict(saved["model"], strict=False)
        self.optimizer.load_state_dict(saved["optimizer"])
        self.scheduler.load_state_dict(saved["scheduler"])
        self.epoch = saved["epoch"]
        self.steps = saved["steps"]
        restore_rng(saved["random_states"][self.team.rank], self.team.device)

    def train(
        self, rows: list[Cycle], replay: Replay | None, path: Path
    ) -> list[float]:
        if not rows:
            raise ValueError("no eligible observations")
        signature = training_digest(rows, replay, self.reader.films, self.reader.spec)
        if self.population is not None and self.population != signature:
            raise ValueError("training cohort or archive changed")
        self.population = signature
        losses = []
        while self.epoch < self.run.epochs:
            groups = batches(
                rows,
                replay,
                self.run.batch,
                self.run.fraction,
                self.run.seed + self.epoch,
            )
            values = [self.step(group) for group in groups]
            losses.append(sum(values) / len(values))
            self.scheduler.step()
            self.epoch += 1
            if self.team.rank == 0:
                logging.info("epoch %d mean objective %.6f", self.epoch, losses[-1])
            self.save(path)
        return losses

    @torch.no_grad()
    def validation(self, rows: Sequence[Cycle]) -> list[Prediction]:
        self.module.eval()
        results: list[Prediction] = []
        for i in range(0, len(rows), self.run.batch):
            group = rows[i : i + self.run.batch]
            logits = self.module(self.reader.batch(group))
            risks = incidence(logits).tolist()
            hazards = torch.sigmoid(logits.double()).tolist()
            results.extend(
                Prediction(c, tuple(p), tuple(h))
                for c, p, h in zip(group, risks, hazards)
            )
        return results
