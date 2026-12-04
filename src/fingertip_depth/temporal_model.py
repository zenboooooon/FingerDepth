"""指先深度の因果的な時系列補正モデル。"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class TemporalModelConfig:
    context_length: int = 8
    d_model: int = 64
    num_layers: int = 2
    num_heads: int = 4
    feedforward_dim: int = 256
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if (
            min(
                self.context_length,
                self.d_model,
                self.num_layers,
                self.num_heads,
                self.feedforward_dim,
            )
            < 1
        ):
            raise ValueError("model dimensions must be positive")
        if self.d_model % self.num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

    def as_dict(self) -> dict:
        return asdict(self)


class TemporalDepthTransformer(nn.Module):
    def __init__(self, config: TemporalModelConfig | None = None) -> None:
        super().__init__()
        config = config or TemporalModelConfig()
        self.config = config
        self.embedding = nn.Sequential(
            nn.Linear(10, config.d_model), nn.GELU(), nn.Linear(config.d_model, config.d_model)
        )
        self.position = nn.Parameter(torch.zeros(config.context_length, config.d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.num_heads,
            dim_feedforward=config.feedforward_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer, num_layers=config.num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Sequential(nn.Linear(config.d_model, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self, features: torch.Tensor, base_depth_m: torch.Tensor, valid_lengths: torch.Tensor
    ) -> torch.Tensor:
        if features.ndim != 3 or features.shape[-1] != 10:
            raise ValueError("features must have shape [B,T,10]")
        batch, length, _ = features.shape
        if not 1 <= length <= self.config.context_length or base_depth_m.shape != (batch, length):
            raise ValueError("invalid sequence length or base depth shape")
        if (
            valid_lengths.shape != (batch,)
            or torch.any(valid_lengths < 1)
            or torch.any(valid_lengths > length)
        ):
            raise ValueError("valid_lengths must be within [1,T]")
        causal = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=features.device), diagonal=1
        )
        padding = torch.arange(length, device=features.device)[None, :] >= valid_lengths[:, None]
        hidden = self.embedding(features) + self.position[:length]
        hidden = self.blocks(hidden, mask=causal, src_key_padding_mask=padding)
        return base_depth_m + self.head(self.norm(hidden)).squeeze(-1)


def last_valid(predictions: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    return predictions.gather(1, (lengths - 1).unsqueeze(1)).squeeze(1)
