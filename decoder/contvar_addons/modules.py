"""Plug-and-play PyTorch auxiliary feature injection (`concat` and `Aux-FiLM`) for ContVAR decoders.

Every feature and injection mode is controlled strictly via `AddonConfig` (YAML + CLI).
When auxiliary features are OFF, `AddonKit` is a zero-parameter, zero-overhead no-op.
"""
from __future__ import annotations

import torch
from torch import nn

from .config import AddonConfig


class AuxFiLMInjector(nn.Module):
    """Injects dynamic-dimension auxiliary features into a decoder hidden vector h [B, hidden_dim].

    Modes:
      - 'film'   : h' = (1 + gamma(aux_h)) * h + beta(aux_h)  (zero-init -> starts at identity)
      - 'concat' : h' = h + proj(cat([h, aux_h]))             (zero-init residual, preserves hidden_dim)
    """

    def __init__(
        self,
        aux_dim: int,
        hidden_dim: int,
        mode: str = "film",
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        if aux_dim < 1:
            raise ValueError("AuxFiLMInjector requires aux_dim >= 1")
        if mode not in ("film", "concat"):
            raise ValueError(f"Unsupported aux injection mode: {mode!r}. Expected 'film' or 'concat'.")
        self.aux_dim = aux_dim
        self.hidden_dim = hidden_dim
        self.mode = mode
        # LayerNorm(1) over a single scalar feature always outputs 0 (x - mean(x) == 0),
        # so apply LayerNorm for multi-feature aux (aux_dim > 1) and skip it for aux_dim == 1.
        self.use_layernorm = aux_dim > 1
        aux_proj_dim = max(32, hidden_dim // 2)
        enc_layers: list[nn.Module] = []
        if self.use_layernorm:
            enc_layers.append(nn.LayerNorm(aux_dim))
        enc_layers.extend([
            nn.Linear(aux_dim, aux_proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        ])
        self.aux_encoder = nn.Sequential(*enc_layers)

        if mode == "film":
            self.film_net = nn.Sequential(
                nn.Linear(aux_proj_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 2 * hidden_dim),
            )
            nn.init.zeros_(self.film_net[-1].weight)
            nn.init.zeros_(self.film_net[-1].bias)
        else:  # concat (residual projection back to hidden_dim)
            self.concat_proj = nn.Sequential(
                nn.Linear(hidden_dim + aux_proj_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            nn.init.zeros_(self.concat_proj[-1].weight)
            nn.init.zeros_(self.concat_proj[-1].bias)

    def forward(self, h: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        aux_h = self.aux_encoder(aux.to(dtype=h.dtype))
        if self.mode == "film":
            gamma, beta = self.film_net(aux_h).chunk(2, dim=-1)
            return (1.0 + gamma) * h + beta
        return h + self.concat_proj(torch.cat([h, aux_h], dim=-1))


class AddonKit(nn.Module):
    """Minimal plug-in wrapper attaching auxiliary feature injection to `PairedGODecoder`."""

    def __init__(self, config: AddonConfig, hidden_dim: int) -> None:
        super().__init__()
        self.config = config
        self.hidden_dim = hidden_dim
        self.aux_injector: AuxFiLMInjector | None = None
        if config.modules["aux_fusion"] != "off" and config.aux_dim > 0:
            self.aux_injector = AuxFiLMInjector(
                aux_dim=config.aux_dim,
                hidden_dim=hidden_dim,
                mode=config.modules["aux_fusion"],
                dropout=config.modules["aux_dropout"],
            )

    def apply_aux(self, h: torch.Tensor, aux: torch.Tensor | None) -> torch.Tensor:
        if self.aux_injector is None or aux is None or aux.shape[-1] == 0:
            return h
        return self.aux_injector(h, aux)
