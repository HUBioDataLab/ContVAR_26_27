"""Loss functions, physical symmetry constraints, Mixup, and EMA for ContVAR Addons.

All losses are toggleable via AddonConfig:
  - Standard Cross-Entropy (optional train-only class weights + label smoothing)
  - Focal Loss (gamma)
  - Logit-Adjusted Cross-Entropy (Menon et al., ICLR 2021)
  - Reverse-Consistency Symmetry Loss: KL(p(VAR->WT) || swap_LOF_GOF(p(WT->VAR)))
  - Identity-Neutral Symmetry Loss:    CE(p(WT->WT), NEUTRAL)
  - Feature-space Mixup
  - Exponential Moving Average (ModelEMA)
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Iterator

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import AddonConfig

# Label convention across ContVAR: 0 = LOF, 1 = GOF, 2 = NEUTRAL
LOF_IDX, GOF_IDX, NEUTRAL_IDX = 0, 1, 2

# Signed auxiliary features that invert sign under WT <-> VAR swap
_SIGNED_AUX_FEATURES = frozenset({
    "delta_charge",
    "delta_hydro",
    "delta_volume",
    "delta_polarity",
    "esm2_llr_mean",
    "esm2_llr_min",
    "mpnn_ddg_mean",
    "mpnn_ddg_min",
    "detango_func_resid",
})


def compute_class_weights(
    labels: np.ndarray,
    power: float = 0.5,
    num_classes: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute inverse-frequency^power class weights and empirical priors strictly from train labels."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    safe = np.maximum(counts, 1.0)
    priors = safe / safe.sum()
    inv = (safe.sum() / (num_classes * safe)) ** float(power)
    inv = inv / inv.mean()
    return torch.tensor(inv, dtype=torch.float32), torch.tensor(priors, dtype=torch.float32)


def focal_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    gamma: float = 1.5,
    weight: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    ce = F.cross_entropy(logits, labels, weight=weight, reduction="none")
    pt = torch.exp(-F.cross_entropy(logits, labels, reduction="none"))
    loss = ((1.0 - pt) ** gamma) * ce
    return loss.mean() if reduction == "mean" else loss


def logit_adjusted_ce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    priors: torch.Tensor,
    tau: float = 0.5,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
) -> torch.Tensor:
    adj = logits + tau * torch.log(priors.to(device=logits.device, dtype=logits.dtype).clamp(min=1e-6))
    return F.cross_entropy(adj, labels, label_smoothing=label_smoothing, reduction=reduction)


def reverse_consistency_loss(logits_fwd: torch.Tensor, logits_rev: torch.Tensor) -> torch.Tensor:
    """Enforces WT<->VAR swap => LOF<->GOF probability swap (NEUTRAL unchanged)."""
    p_fwd = F.softmax(logits_fwd.detach(), dim=-1)
    target_rev = torch.stack([p_fwd[:, GOF_IDX], p_fwd[:, LOF_IDX], p_fwd[:, NEUTRAL_IDX]], dim=-1)
    log_p_rev = F.log_softmax(logits_rev, dim=-1)
    return F.kl_div(log_p_rev, target_rev, reduction="batchmean")


def identity_neutral_loss(logits_id: torch.Tensor) -> torch.Tensor:
    """Enforces WT==VAR (no mutation) => NEUTRAL (class index 2)."""
    target = torch.full((logits_id.shape[0],), NEUTRAL_IDX, dtype=torch.long, device=logits_id.device)
    return F.cross_entropy(logits_id, target)


def build_signed_aux_mask(active_features: list[str], device: torch.device) -> torch.Tensor | None:
    """Return [+1/-1] multiplier vector for flipping signed aux features on reverse WT<->VAR pass."""
    if not active_features:
        return None
    signs = [-1.0 if f in _SIGNED_AUX_FEATURES else 1.0 for f in active_features]
    return torch.tensor(signs, dtype=torch.float32, device=device)


def swap_wt_var_inputs(
    inputs: dict[str, Any],
    signed_aux_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Create the reversed (VAR -> WT) input dict for any PairedGODecoder-compatible input dictionary."""
    rev = dict(inputs)
    if "wt" in inputs and "var" in inputs:
        rev["wt"], rev["var"] = inputs["var"], inputs["wt"]
    if "wt_window" in inputs and "var_window" in inputs:
        rev["wt_window"], rev["var_window"] = inputs["var_window"], inputs["wt_window"]
    if "wt_mask" in inputs and "var_mask" in inputs:
        rev["wt_mask"], rev["var_mask"] = inputs["var_mask"], inputs["wt_mask"]
    if "aux" in inputs and inputs["aux"] is not None and signed_aux_mask is not None:
        rev["aux"] = inputs["aux"] * signed_aux_mask.to(device=inputs["aux"].device, dtype=inputs["aux"].dtype)
    return rev


def identity_wt_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """Create the zero-mutation (WT -> WT) input dict for identity-neutral symmetry enforcement."""
    ident = dict(inputs)
    if "wt" in inputs and "var" in inputs:
        ident["var"] = inputs["wt"]
    if "wt_window" in inputs and "var_window" in inputs:
        ident["var_window"] = inputs["wt_window"]
    if "wt_mask" in inputs and "var_mask" in inputs:
        ident["var_mask"] = inputs["wt_mask"]
    if "aux" in inputs and inputs["aux"] is not None:
        ident["aux"] = torch.zeros_like(inputs["aux"])
    return ident


def _mix_dict_tensors(a: Any, b: Any, lam: float) -> Any:
    if isinstance(a, torch.Tensor):
        if a.is_floating_point():
            return lam * a + (1.0 - lam) * b
        return a
    if isinstance(a, dict):
        return {k: _mix_dict_tensors(a[k], b[k], lam) for k in a}
    return a


def _permute_dict(obj: Any, perm: torch.Tensor) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj[perm]
    if isinstance(obj, dict):
        return {k: _permute_dict(v, perm) for k, v in obj.items()}
    return obj


def compute_classification_loss(
    output: dict[str, torch.Tensor],
    labels: torch.Tensor,
    config: AddonConfig | None,
    head_kind: str = "multiclass",
    class_weights: torch.Tensor | None = None,
    class_priors: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Unified classification loss supporting both multiclass (3 logits) and parallel (2 logits) heads."""
    logits = output["logits"]
    if head_kind == "parallel" and logits.shape[-1] == 2:
        targets = torch.stack([labels == LOF_IDX, labels == GOF_IDX], dim=1).to(logits.dtype)
        loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").mean(dim=1)
        return loss.mean() if reduction == "mean" else loss

    if config is None:
        return F.cross_entropy(logits, labels, reduction=reduction)

    los = config.losses
    w = class_weights.to(device=logits.device, dtype=logits.dtype) if (los["class_weights"] and class_weights is not None) else None
    ls = float(los["label_smoothing"])
    kind = los["type"]
    if kind == "focal":
        return focal_loss(logits, labels, gamma=los["focal_gamma"], weight=w, reduction=reduction)
    if kind == "logit_adjusted" and class_priors is not None:
        return logit_adjusted_ce(
            logits, labels, priors=class_priors, tau=los["logit_adj_tau"],
            label_smoothing=ls, reduction=reduction,
        )
    return F.cross_entropy(logits, labels, weight=w, label_smoothing=ls, reduction=reduction)


def compute_total_loss(
    model: Callable[..., dict[str, torch.Tensor]],
    inputs: dict[str, Any],
    labels: torch.Tensor,
    config: AddonConfig,
    head_kind: str = "multiclass",
    class_weights: torch.Tensor | None = None,
    class_priors: torch.Tensor | None = None,
    signed_aux_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute classification + optional Mixup + Reverse-Consistency + Identity-Neutral loss.

    Works on ANY model accepting `**inputs` and returning `{"logits": [B, 3]}` (or `[B, 2]` for parallel).
    """
    los = config.losses

    # Optional feature-space Mixup (only when training on 3-class head)
    if los["mixup"] and head_kind != "parallel" and labels.shape[0] > 1:
        lam = float(np.random.beta(los["mixup_alpha"], los["mixup_alpha"]))
        perm = torch.randperm(labels.shape[0], device=labels.device)
        mixed_inputs = _mix_dict_tensors(inputs, _permute_dict(inputs, perm), lam)
        out = model(**mixed_inputs)
        loss_a = compute_classification_loss(out, labels, config, head_kind, class_weights, class_priors)
        loss_b = compute_classification_loss(out, labels[perm], config, head_kind, class_weights, class_priors)
        total = lam * loss_a + (1.0 - lam) * loss_b
    else:
        out = model(**inputs)
        total = compute_classification_loss(out, labels, config, head_kind, class_weights, class_priors)

    logits_fwd = out["logits"]
    # Symmetry losses apply to 3-class logits (LOF, GOF, NEUTRAL)
    if logits_fwd.shape[-1] == 3:
        if los["reverse_consistency"] and los["lambda_reverse"] > 0.0:
            rev_inputs = swap_wt_var_inputs(inputs, signed_aux_mask=signed_aux_mask)
            out_rev = model(**rev_inputs)
            total = total + los["lambda_reverse"] * reverse_consistency_loss(logits_fwd, out_rev["logits"])
        if los["identity_neutral"] and los["lambda_identity"] > 0.0:
            id_inputs = identity_wt_inputs(inputs)
            out_id = model(**id_inputs)
            total = total + los["lambda_identity"] * identity_neutral_loss(out_id["logits"])

    return total, out


class ModelEMA:
    """Exponential Moving Average of model parameters with clean evaluation context manager."""

    def __init__(self, model: nn.Module, decay: float = 0.992) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    @contextmanager
    def apply_to(self, model: nn.Module) -> Iterator[None]:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items() if k in self.shadow}
        model.load_state_dict(self.shadow, strict=False)
        try:
            yield
        finally:
            model.load_state_dict(backup, strict=False)
