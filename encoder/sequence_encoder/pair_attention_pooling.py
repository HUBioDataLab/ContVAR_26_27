"""Pair-conditioned global readout (alternative 3), independent of ESM loading.

Inputs contain residues only, never BOS/EOS/padding tokens. Values remain in the
original backbone space; only the aggregation weights are learned. One common
query reads WT and VAR with shared key parameters, not shared attention weights.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

PROTOCOL = 'contvar-pair-conditioned-global-v1'


class PairAttentionPooler(nn.Module):
    def __init__(self, embed_dim=1280, query_dim=128, hidden_dim=256):
        super().__init__()
        if min(embed_dim, query_dim, hidden_dim) < 1:
            raise ValueError('Pooling dimensions must be positive')
        self.config = dict(embed_dim=embed_dim, query_dim=query_dim, hidden_dim=hidden_dim)
        self.site_comparison = nn.Sequential(
            nn.LayerNorm(3 * embed_dim), nn.Linear(3 * embed_dim, hidden_dim),
            nn.GELU(), nn.Linear(hidden_dim, query_dim),
        )
        self.query_norm = nn.LayerNorm(query_dim)
        self.key_norm = nn.LayerNorm(embed_dim)
        self.key_projection = nn.Linear(embed_dim, query_dim, bias=False)
        # Uniform initial weights: initial raw outputs exactly reproduce masked mean.
        # Keys receive gradients immediately; the query network learns after keys move.
        nn.init.zeros_(self.key_projection.weight)

    def forward(self, wt, var, residue_mask, positions, site_mask, return_weights=False):
        if wt.ndim != 3 or wt.shape != var.shape or wt.shape[-1] != self.config['embed_dim']:
            raise ValueError('Expected aligned WT/VAR residue matrices [B,L,D]')
        b, length, _ = wt.shape
        if (residue_mask.shape != wt.shape[:2] or residue_mask.dtype != torch.bool
                or positions.ndim != 2 or positions.shape[0] != b
                or site_mask.shape != positions.shape or site_mask.dtype != torch.bool
                or positions.dtype != torch.long):
            raise ValueError('Invalid residue/site mask or 0-based mutation positions')
        if not residue_mask.any(1).all() or not site_mask.any(1).all():
            raise ValueError('Every pair needs valid residues and at least one mutation site')
        if ((positions[site_mask] < 0) | (positions[site_mask] >= length)).any():
            raise ValueError('Mutation position outside encoded prefix')
        safe = positions.masked_fill(~site_mask, 0)
        if not residue_mask.gather(1, safe)[site_mask].all():
            raise ValueError('A mutation points to a padded residue')
        for ps, ms in zip(positions, site_mask):
            if ps[ms].unique().numel() != int(ms.sum()):
                raise ValueError('Repeated mutation positions')
        if not torch.isfinite(wt[residue_mask]).all() or not torch.isfinite(var[residue_mask]).all():
            raise ValueError('Non-finite residue embedding')
        # Remove even non-finite padding before projections/sums.
        wt = wt.masked_fill(~residue_mask[..., None], 0).float()
        var = var.masked_fill(~residue_mask[..., None], 0).float()
        gather = safe[..., None].expand(-1, -1, wt.shape[-1])
        sw, sv = wt.gather(1, gather), var.gather(1, gather)
        per_site = self.site_comparison(torch.cat((sw, sv, sv - sw), dim=-1))
        # Compare BEFORE averaging sites: permutation invariant for combinatorial variants.
        query = (per_site * site_mask[..., None]).sum(1) / site_mask.sum(1, keepdim=True)
        query = self.query_norm(query)
        outs, weights = [], []
        for residues in (wt, var):
            keys = self.key_projection(self.key_norm(residues))
            logits = (keys * query[:, None, :]).sum(-1) / math.sqrt(self.config['query_dim'])
            alpha = logits.masked_fill(~residue_mask, -torch.inf).softmax(-1)
            outs.append((alpha[..., None] * residues).sum(1))
            weights.append(alpha)
        if return_weights:
            return (*outs, *weights)
        return tuple(outs)


class ProjectionHead(nn.Module):
    """Load the existing two- or three-linear-layer Phase-1 global head exactly."""
    def __init__(self, dimensions):
        super().__init__()
        layers = []
        for i, (din, dout) in enumerate(zip(dimensions, dimensions[1:])):
            if i:
                layers.append(nn.ReLU())
            layers.append(nn.Linear(din, dout))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)

    @classmethod
    def from_state_dict(cls, state):
        weights = sorted((int(k.split('.')[1]), v) for k, v in state.items() if k.endswith('.weight'))
        if len(weights) not in (2, 3) or [i for i, _ in weights] != list(range(0, 2 * len(weights), 2)):
            raise ValueError('Unsupported global projection head architecture')
        dims = [weights[0][1].shape[1]] + [v.shape[0] for _, v in weights]
        head = cls(dims)
        head.load_state_dict(state, strict=True)
        return head


def pack_pairs(wt_list, var_list, positions_list, device):
    if not wt_list or not (len(wt_list) == len(var_list) == len(positions_list)):
        raise ValueError('Empty/misaligned pair batch')
    wt_list = [torch.as_tensor(x, dtype=torch.float32, device=device) for x in wt_list]
    var_list = [torch.as_tensor(x, dtype=torch.float32, device=device) for x in var_list]
    for w, v in zip(wt_list, var_list):
        if w.ndim != 2 or w.shape != v.shape or w.shape[0] < 1:
            raise ValueError('WT and VAR must cover the same prefix')
    lengths = [len(x) for x in wt_list]
    wt = nn.utils.rnn.pad_sequence(wt_list, batch_first=True)
    var = nn.utils.rnn.pad_sequence(var_list, batch_first=True)
    mask = torch.arange(wt.shape[1], device=device)[None] < torch.tensor(lengths, device=device)[:, None]
    nsites = max(len(ps) for ps in positions_list)
    positions = torch.zeros((len(wt_list), nsites), dtype=torch.long, device=device)
    smask = torch.zeros_like(positions, dtype=torch.bool)
    for i, ps in enumerate(positions_list):
        positions[i, :len(ps)] = torch.tensor(ps, dtype=torch.long, device=device)
        smask[i, :len(ps)] = True
    return wt, var, mask, positions, smask


def read_pairs(pooler, wt_list, var_list, positions_list, device):
    inputs = pack_pairs(wt_list, var_list, positions_list, device)
    if pooler is not None:
        return pooler(*inputs)
    wt, var, mask, _, _ = inputs
    return tuple((x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True) for x in (wt, var))


def pair_distances(head, wt, var):
    return torch.sqrt((head(wt) - head(var)).square().sum(-1) + 1e-8)


def pair_margin_loss(head, positive_pair, negative_pair, margin=0.3):
    """A WT query is pair-specific, so positive and negative have separate WT anchors."""
    dpos = pair_distances(head, *positive_pair)
    dneg = pair_distances(head, *negative_pair)
    return F.relu(dpos - dneg + margin).mean(), dpos, dneg
