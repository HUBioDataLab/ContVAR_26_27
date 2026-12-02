"""Plug-and-play PyTorch addon modules for ANY ContVAR decoder.

Every module can be toggled on/off purely through AddonConfig (YAML + CLI).
When a module is OFF, its hook on `AddonKit` is a zero-parameter, zero-overhead no-op.
Zero external graph library dependencies: MF GO-DAG runs in pure PyTorch (CPU & CUDA).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import AddonConfig


class AuxFiLMInjector(nn.Module):
    """Injects dynamic-dimension auxiliary features into a decoder hidden vector h [B, hidden_dim].

    Modes:
      - 'film'      : h' = (1 + gamma(aux_h)) * h + beta(aux_h)  (zero-init -> starts at identity)
      - 'concat'    : h' = h + proj(cat([h, aux_h]))             (residual, preserves hidden_dim)
      - 'dual_film' : FiLM conditioned on aux_h + optional go_h  (preserves hidden_dim)
    """

    def __init__(
        self,
        aux_dim: int,
        hidden_dim: int,
        mode: str = "film",
        go_dim: int = 0,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        if aux_dim < 1:
            raise ValueError("AuxFiLMInjector requires aux_dim >= 1")
        if mode not in ("film", "concat", "dual_film"):
            raise ValueError(f"Unsupported aux injection mode: {mode!r}")
        self.aux_dim = aux_dim
        self.hidden_dim = hidden_dim
        self.mode = mode
        aux_proj_dim = max(32, hidden_dim // 2)
        self.aux_encoder = nn.Sequential(
            nn.LayerNorm(aux_dim),
            nn.Linear(aux_dim, aux_proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if mode == "film":
            self.film_net = nn.Sequential(
                nn.Linear(aux_proj_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 2 * hidden_dim),
            )
            nn.init.zeros_(self.film_net[-1].weight)
            nn.init.zeros_(self.film_net[-1].bias)
        elif mode == "dual_film":
            cond_dim = aux_proj_dim + (go_dim if go_dim > 0 else 0)
            self.film_net = nn.Sequential(
                nn.Linear(cond_dim, hidden_dim),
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

    def forward(
        self,
        h: torch.Tensor,
        aux: torch.Tensor,
        go: torch.Tensor | None = None,
    ) -> torch.Tensor:
        aux_h = self.aux_encoder(aux.to(dtype=h.dtype))
        if self.mode == "film":
            gamma, beta = self.film_net(aux_h).chunk(2, dim=-1)
            return (1.0 + gamma) * h + beta
        if self.mode == "dual_film":
            cond = torch.cat([aux_h, go.to(dtype=h.dtype)], dim=-1) if go is not None else aux_h
            gamma, beta = self.film_net(cond).chunk(2, dim=-1)
            return (1.0 + gamma) * h + beta
        return h + self.concat_proj(torch.cat([h, aux_h], dim=-1))


class _BidirectionalResidualGraphLayer(nn.Module):
    """Pure-PyTorch degree-normalized bidirectional residual message passing (no PyG needed)."""

    def __init__(self, dim: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.lin_self = nn.Linear(dim, dim)
        self.lin_p2c = nn.Linear(dim, dim, bias=False)
        self.lin_c2p = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        p2c_src: torch.Tensor,
        p2c_dst: torch.Tensor,
        p2c_deg: torch.Tensor,
        c2p_src: torch.Tensor,
        c2p_dst: torch.Tensor,
        c2p_deg: torch.Tensor,
    ) -> torch.Tensor:
        n = x.shape[0]
        agg_p2c = torch.zeros_like(x)
        agg_p2c.index_add_(0, p2c_dst, x[p2c_src])
        agg_p2c = agg_p2c / p2c_deg

        agg_c2p = torch.zeros_like(x)
        agg_c2p.index_add_(0, c2p_dst, x[c2p_src])
        agg_c2p = agg_c2p / c2p_deg

        delta = self.lin_self(x) + self.lin_p2c(agg_p2c) + self.lin_c2p(agg_c2p)
        return self.norm(x + self.drop(F.gelu(delta)))


class MFGoDagEncoder(nn.Module):
    """2-layer Bidirectional Residual GNN over the official 14,001-node MF Gene Ontology DAG.

    Propagates information between parent and child GO terms (is_a / part_of edges) so rare
    and unseen child GO terms inherit signal from data-rich ancestor GO terms.
    Starts near exact Anc2Vec via a zero-initialized residual gate.
    """

    def __init__(
        self,
        go_dag_path: str | Path,
        go_dim: int = 200,
        layers: int = 2,
        dropout: float = 0.10,
        anc2vec_lookup: dict[str, np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        path = Path(go_dag_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"MF GO-DAG asset not found: {path}\n"
                f"Fix: pull decoder/contvar_addons/assets/mf_go_dag.npz or turn '--go-dag off'."
            )
        z = np.load(path, allow_pickle=False)
        go_ids = [str(g) for g in z["go_ids"]]
        self.go_to_idx: dict[str, int] = {g: i for i, g in enumerate(go_ids)}
        n_nodes = len(go_ids)
        self.go_dim = go_dim

        base_init = np.zeros((n_nodes, go_dim), dtype=np.float32)
        if anc2vec_lookup is not None:
            for g, vec in anc2vec_lookup.items():
                idx = self.go_to_idx.get(str(g))
                if idx is not None and len(vec) == go_dim:
                    base_init[idx] = vec
        self.register_buffer("base_node_feats", torch.from_numpy(base_init))

        p2c = torch.from_numpy(z["p2c_edge_index"].astype(np.int64))
        c2p = torch.from_numpy(z["c2p_edge_index"].astype(np.int64))
        self.register_buffer("p2c_src", p2c[0])
        self.register_buffer("p2c_dst", p2c[1])
        self.register_buffer("c2p_src", c2p[0])
        self.register_buffer("c2p_dst", c2p[1])

        p2c_deg = torch.zeros((n_nodes, 1), dtype=torch.float32)
        p2c_deg.index_add_(0, p2c[1], torch.ones((p2c.shape[1], 1), dtype=torch.float32))
        self.register_buffer("p2c_deg", p2c_deg.clamp(min=1.0))

        c2p_deg = torch.zeros((n_nodes, 1), dtype=torch.float32)
        c2p_deg.index_add_(0, c2p[1], torch.ones((c2p.shape[1], 1), dtype=torch.float32))
        self.register_buffer("c2p_deg", c2p_deg.clamp(min=1.0))

        self.gnn_layers = nn.ModuleList(
            [_BidirectionalResidualGraphLayer(go_dim, dropout=dropout) for _ in range(layers)]
        )
        # Zero-initialized gate so training starts smoothly from exact input Anc2Vec
        self.res_gate = nn.Parameter(torch.tensor(0.0))

    def _propagate_all(self) -> torch.Tensor:
        x = self.base_node_feats
        for layer in self.gnn_layers:
            x = layer(
                x,
                self.p2c_src, self.p2c_dst, self.p2c_deg,
                self.c2p_src, self.c2p_dst, self.c2p_deg,
            )
        return x

    def forward(self, go: torch.Tensor, go_ids: Sequence[str] | torch.Tensor) -> torch.Tensor:
        if isinstance(go_ids, torch.Tensor):
            node_idx = go_ids.to(device=go.device, dtype=torch.long)
            valid = node_idx >= 0
            safe_idx = node_idx.clamp(min=0)
        else:
            idxs = [self.go_to_idx.get(str(g), -1) for g in go_ids]
            node_idx = torch.tensor(idxs, device=go.device, dtype=torch.long)
            valid = node_idx >= 0
            safe_idx = node_idx.clamp(min=0)

        propagated = self._propagate_all()
        picked = propagated[safe_idx] - self.base_node_feats[safe_idx]
        picked = torch.where(valid.unsqueeze(-1), picked, torch.zeros_like(picked))
        return go + torch.tanh(self.res_gate) * picked


class PubMedBERTGate(nn.Module):
    """Zero-gated PubMedBERT GO definition text enrichment (768-d -> go_dim)."""

    def __init__(self, pubmedbert_path: str | Path, go_dim: int = 200, dropout: float = 0.10) -> None:
        super().__init__()
        path = Path(pubmedbert_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"PubMedBERT GO asset not found: {path}\n"
                f"Fix: pull decoder/contvar_addons/assets/go_terms_pubmedbert_mf.npz or turn '--pubmedbert off'."
            )
        z = np.load(path, allow_pickle=False)
        go_ids = [str(g) for g in z["go_ids"]]
        self.go_to_idx: dict[str, int] = {g: i for i, g in enumerate(go_ids)}
        emb = z["embeddings"].astype(np.float16)
        self.register_buffer("pubmed_table", torch.from_numpy(emb))
        self.proj = nn.Sequential(
            nn.LayerNorm(emb.shape[1]),
            nn.Linear(emb.shape[1], go_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(go_dim, go_dim),
            nn.LayerNorm(go_dim),
        )
        # Zero-initialized gate avoids adding noise to frequent GO terms
        self.gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, go: torch.Tensor, go_ids: Sequence[str] | torch.Tensor) -> torch.Tensor:
        if isinstance(go_ids, torch.Tensor):
            node_idx = go_ids.to(device=go.device, dtype=torch.long)
        else:
            idxs = [self.go_to_idx.get(str(g), -1) for g in go_ids]
            node_idx = torch.tensor(idxs, device=go.device, dtype=torch.long)
        valid = node_idx >= 0
        safe_idx = node_idx.clamp(min=0)
        pb_vec = self.pubmed_table[safe_idx].to(dtype=go.dtype)
        delta = self.proj(pb_vec)
        delta = torch.where(valid.unsqueeze(-1), delta, torch.zeros_like(delta))
        return go + torch.tanh(self.gate) * delta


class CenterContextWindowAddon(nn.Module):
    """X6 (Center+Context) window addon: explicit mutation center delta + GO-queried cross-attention."""

    def __init__(
        self,
        input_dim: int = 1280,
        go_dim: int = 200,
        hidden_dim: int = 128,
        heads: int = 4,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.win_adapter = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.GELU())
        self.go_proj = nn.Sequential(nn.LayerNorm(go_dim), nn.Linear(go_dim, hidden_dim), nn.GELU())
        self.cross_attn = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.fuse = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(
        self,
        h: torch.Tensor,
        wt_window: torch.Tensor,
        var_window: torch.Tensor,
        wt_mask: torch.Tensor,
        var_mask: torch.Tensor,
        go: torch.Tensor,
    ) -> torch.Tensor:
        valid = wt_mask & var_mask
        center = wt_window.shape[1] // 2
        w_enc = self.win_adapter(torch.where(wt_mask.unsqueeze(-1), wt_window, torch.zeros_like(wt_window)))
        v_enc = self.win_adapter(torch.where(var_mask.unsqueeze(-1), var_window, torch.zeros_like(var_window)))
        delta_seq = v_enc - w_enc
        center_delta = delta_seq[:, center, :]
        q = self.go_proj(go).unsqueeze(1)
        ctx, _ = self.cross_attn(q, delta_seq, delta_seq, key_padding_mask=~valid)
        ctx = self.norm(q + ctx).squeeze(1)
        return h + self.fuse(torch.cat([center_delta, ctx], dim=-1))


class MagDirHead(nn.Module):
    """X2 two-stage Magnitude + Direction output head.

    Stage 1 predicts P(effect | x) = 1 - P(NEUTRAL | x).
    Stage 2 predicts P(LOF | effect, x), so P(GOF | effect, x) = 1 - P(LOF | effect, x).
    Returns log-probabilities (compatible with standard CrossEntropy, NLL, and Temperature Scaling).
    """

    def __init__(self, in_dim: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.mag_head = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(in_dim // 2, 1)
        )
        self.dir_head = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(in_dim // 2, 1)
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        p_eff = torch.sigmoid(self.mag_head(h)).clamp(1e-5, 1.0 - 1e-5)
        p_lof_given_eff = torch.sigmoid(self.dir_head(h)).clamp(1e-5, 1.0 - 1e-5)
        p_lof = p_eff * p_lof_given_eff
        p_gof = p_eff * (1.0 - p_lof_given_eff)
        p_neu = 1.0 - p_eff
        probs = torch.cat([p_lof, p_gof, p_neu], dim=-1).clamp(min=1e-6)
        return torch.log(probs)


class CosineHead(nn.Module):
    """Weight-normalized cosine classifier to remove majority-class weight-norm bias."""

    def __init__(self, in_dim: int, num_classes: int = 3, init_scale: float = 10.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.scale * F.linear(F.normalize(h, dim=-1), F.normalize(self.weight, dim=-1))


class AddonKit(nn.Module):
    """Single plug-in facade that attaches all enabled addons to ANY decoder in 4 lines.

    Example inside ANY custom decoder:
        go = kit.enrich_go(go, go_ids)                                 # GO-DAG + PubMedBERT
        h = kit.apply_aux(h, aux, go=go)                               # Aux-FiLM / Concat
        h = kit.apply_window(h, wt_win, var_win, wt_mask, var_mask, go)# X6 Center+Context
        logits = kit.apply_head(h, default_logits)                     # X2 MagDir / Cosine
    """

    def __init__(
        self,
        config: AddonConfig,
        hidden_dim: int,
        go_dim: int = 200,
        input_dim: int = 1280,
        anc2vec_lookup: dict[str, np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_dim = hidden_dim
        self.go_dim = go_dim

        # 1) Aux FiLM / Concat
        self.aux_injector: AuxFiLMInjector | None = None
        if config.modules["aux_fusion"] != "off" and config.aux_dim > 0:
            self.aux_injector = AuxFiLMInjector(
                aux_dim=config.aux_dim,
                hidden_dim=hidden_dim,
                mode=config.modules["aux_fusion"],
                go_dim=go_dim,
                dropout=config.modules["aux_dropout"],
            )

        # 2) MF GO-DAG GNN
        self.go_dag: MFGoDagEncoder | None = None
        if config.modules["go_dag_gnn"]:
            self.go_dag = MFGoDagEncoder(
                go_dag_path=config.assets["go_dag_path"],
                go_dim=go_dim,
                layers=config.modules["go_dag_layers"],
                dropout=config.modules["go_dag_dropout"],
                anc2vec_lookup=anc2vec_lookup,
            )

        # 3) Zero-gated PubMedBERT
        self.pubmed_gate: PubMedBERTGate | None = None
        if config.modules["pubmedbert_gate"]:
            self.pubmed_gate = PubMedBERTGate(
                pubmedbert_path=config.assets["pubmedbert_path"],
                go_dim=go_dim,
                dropout=config.modules["aux_dropout"],
            )

        # 4) X6 Center+Context Window Addon
        self.window_addon: CenterContextWindowAddon | None = None
        if config.modules["window_addon"] == "x6_center_ctx":
            self.window_addon = CenterContextWindowAddon(
                input_dim=input_dim,
                go_dim=go_dim,
                hidden_dim=hidden_dim,
                dropout=config.modules["aux_dropout"],
            )

        # 5) Optional Output Head Addon (X2 MagDir or Cosine)
        self.head_addon: nn.Module | None = None
        if config.modules["head_addon"] == "x2_magdir":
            self.head_addon = MagDirHead(hidden_dim, dropout=config.modules["aux_dropout"])
        elif config.modules["head_addon"] == "cosine":
            self.head_addon = CosineHead(hidden_dim, num_classes=3)

    def map_go_ids(self, go_ids: Sequence[str]) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Pre-map string GO IDs to integer indices for fast DataLoader batching."""
        dag_idx = None
        pb_idx = None
        if self.go_dag is not None:
            dag_idx = np.array([self.go_dag.go_to_idx.get(str(g), -1) for g in go_ids], dtype=np.int64)
        if self.pubmed_gate is not None:
            pb_idx = np.array([self.pubmed_gate.go_to_idx.get(str(g), -1) for g in go_ids], dtype=np.int64)
        return dag_idx, pb_idx

    def enrich_go(
        self,
        go: torch.Tensor,
        go_ids: Sequence[str] | None = None,
        go_dag_idx: torch.Tensor | None = None,
        go_pubmed_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = go
        if self.go_dag is not None:
            ref = go_dag_idx if go_dag_idx is not None else go_ids
            if ref is None:
                raise ValueError("GO-DAG is enabled; pass go_ids or go_dag_idx to kit.enrich_go().")
            out = self.go_dag(out, ref)
        if self.pubmed_gate is not None:
            ref = go_pubmed_idx if go_pubmed_idx is not None else go_ids
            if ref is None:
                raise ValueError("PubMedBERT gate is enabled; pass go_ids or go_pubmed_idx to kit.enrich_go().")
            out = self.pubmed_gate(out, ref)
        return out

    def apply_aux(
        self,
        h: torch.Tensor,
        aux: torch.Tensor | None,
        go: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.aux_injector is None or aux is None or aux.shape[-1] == 0:
            return h
        return self.aux_injector(h, aux, go=go)

    def apply_window(
        self,
        h: torch.Tensor,
        wt_window: torch.Tensor | None,
        var_window: torch.Tensor | None,
        wt_mask: torch.Tensor | None,
        var_mask: torch.Tensor | None,
        go: torch.Tensor,
    ) -> torch.Tensor:
        if self.window_addon is None:
            return h
        if wt_window is None or var_window is None or wt_mask is None or var_mask is None:
            raise ValueError("window_addon='x6_center_ctx' requires raw 7-residue windows and boolean masks.")
        return self.window_addon(h, wt_window, var_window, wt_mask, var_mask, go)

    def apply_head(self, h: torch.Tensor, default_logits: torch.Tensor) -> torch.Tensor:
        if self.head_addon is None:
            return default_logits
        return self.head_addon(h)


def extract_anc2vec_lookup(go_table: Any) -> dict[str, np.ndarray] | None:
    """Safely extract {go_id: vector} from contvar_mf.go_embeddings.GOEmbeddingTable or dict."""
    if go_table is None:
        return None
    if isinstance(go_table, dict):
        return go_table
    if hasattr(go_table, "go_to_row") and hasattr(go_table, "vectors"):
        vecs = go_table.vectors
        if isinstance(vecs, torch.Tensor):
            vecs = vecs.detach().cpu().numpy()
        return {str(g): np.asarray(vecs[idx], dtype=np.float32) for g, idx in go_table.go_to_row.items()}
    return None
