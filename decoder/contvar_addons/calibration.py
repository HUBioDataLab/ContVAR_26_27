"""Val-only Temperature Scaling calibration and probability quality metrics (zero test leakage)."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F


def softmax_np(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return (ex / np.sum(ex, axis=-1, keepdims=True)).astype(np.float64)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit a single scalar temperature T > 0 strictly on validation logits minimizing NLL."""
    z = torch.tensor(np.asarray(val_logits, dtype=np.float32))
    y = torch.tensor(np.asarray(val_labels, dtype=np.int64))
    if z.ndim != 2 or z.shape[1] != 3:
        raise ValueError(f"Expected 3-class validation logits [N, 3], got {tuple(z.shape)}")

    # Coarse grid search for a safe starting point, then LBFGS refinement
    best_t = 1.0
    best_nll = float(F.cross_entropy(z, y).item())
    for cand in np.geomspace(0.25, 6.0, 40):
        nll = float(F.cross_entropy(z / float(cand), y).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(cand)

    log_t = torch.nn.Parameter(torch.tensor(np.log(best_t), dtype=torch.float32))
    opt = torch.optim.LBFGS([log_t], lr=0.25, max_iter=40, line_search_fn="strong_wolfe")

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        t = torch.exp(log_t).clamp(min=0.05, max=20.0)
        loss = F.cross_entropy(z / t, y)
        loss.backward()
        return loss

    opt.step(_closure)
    final_t = float(torch.exp(log_t).clamp(min=0.05, max=20.0).item())
    final_nll = float(F.cross_entropy(z / final_t, y).item())
    return final_t if final_nll <= best_nll else best_t


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be positive, got {temperature}")
    return softmax_np(np.asarray(logits, dtype=np.float64) / float(temperature))


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error (ECE): 0 is perfectly calibrated."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    acc = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def brier_score_multiclass(probs: np.ndarray, labels: np.ndarray, num_classes: int = 3) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if len(y) == 0:
        return 0.0
    one_hot = np.zeros((len(y), num_classes), dtype=np.float64)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def nll_score(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    y = np.asarray(labels, dtype=np.int64)
    if len(y) == 0:
        return 0.0
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def confidence_gap(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean confidence on correct predictions minus mean confidence on wrong predictions."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    conf = p.max(axis=1)
    correct = p.argmax(axis=1) == y
    if not correct.any() or correct.all():
        return 0.0
    return float(conf[correct].mean() - conf[~correct].mean())
