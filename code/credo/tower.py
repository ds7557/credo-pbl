from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, cast

from safetensors import safe_open
from torch import Tensor, nn
from transformers import SiglipVisionConfig, SiglipVisionModel


class RankUpdate(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8) -> None:
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: Tensor) -> Tensor:
        return cast(Tensor, self.base(x) + self.up(self.down(x)))


def attach(tower: nn.Module) -> None:
    tower.requires_grad_(False)
    layers = cast(Any, tower).vision_model.encoder.layers
    if len(layers) < 4:
        raise ValueError("insufficient vision blocks")
    for layer in layers[-4:]:
        attention = layer.self_attn
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            original = getattr(attention, name)
            if not isinstance(original, nn.Linear):
                raise TypeError("unexpected attention layout")
            setattr(attention, name, RankUpdate(original))


def vision_weights(directory: Path) -> dict[str, Tensor]:
    shards = sorted(directory.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError("local safetensors required")
    result = {}
    for path in shards:
        with safe_open(path, framework="pt", device="cpu") as archive:
            for key in archive.keys():
                if "vision_tower.vision_model." not in key:
                    continue
                target = key.split("vision_tower.", 1)[1]
                if target in result:
                    raise ValueError("duplicate tower key")
                result[target] = archive.get_tensor(key)
    if not result:
        raise ValueError("missing vision tower")
    return result


def local_tower(directory: Path) -> nn.Module:
    config = json.loads((directory / "config.json").read_text())
    if config["model_type"] != "gemma3":
        raise ValueError("Gemma 3 multimodal release required")
    raw = config["vision_config"].copy()
    weights = vision_weights(directory)
    raw["vision_use_head"] = any(k.startswith("vision_model.head.") for k in weights)
    tower = SiglipVisionModel(cast(Callable[..., Any], SiglipVisionConfig)(**raw))
    tower.load_state_dict(weights, strict=True)
    return tower


class FilmEncoder(nn.Module):
    def __init__(self, tower: nn.Module, adapt: bool) -> None:
        super().__init__()
        self.tower = tower.requires_grad_(False)
        if adapt:
            attach(tower)
        self.width = int(cast(Any, tower).config.hidden_size)

    def forward(self, pixels: Tensor) -> Tensor:
        tokens = self.tower(pixel_values=pixels).last_hidden_state
        return cast(Tensor, tokens.mean(dim=1))


class FilmCNN(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.width = width
        blocks: list[nn.Module] = []
        channels = 3
        for size in (16, 32, 64, width):
            blocks.extend(
                [
                    nn.Conv2d(channels, size, 3, stride=2, padding=1, bias=False),
                    nn.GroupNorm(4, size),
                    nn.GELU(),
                ]
            )
            channels = size
        self.stages = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, pixels: Tensor) -> Tensor:
        return cast(Tensor, self.stages(pixels))
