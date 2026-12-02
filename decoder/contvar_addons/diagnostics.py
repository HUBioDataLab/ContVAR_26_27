"""Comprehensive evaluation metrics and biological slice diagnostics for ContVAR Addons."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .calibration import (
    brier_score_multiclass,
    confidence_gap,
    expected_calibration_error,
    nll_score,
)

LABELS = ("LOF", "GOF", "NEUTRAL")


def summarize_predictions(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Compute full classification, ranking, and calibration metrics for a 3-class probability array."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n = len(y)
    if n == 0:
        return {"n": 0}
    pred = p.argmax(axis=1)
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    uniq = len(np.unique(np.concatenate([y, pred])))
    mcc = float(matthews_corrcoef(y, pred)) if uniq > 1 else 0.0
    kappa = float(cohen_kappa_score(y, pred)) if uniq > 1 else 0.0

    out: dict[str, Any] = {
        "n": int(n),
        "macro_f1": float(f1.mean()),
        "accuracy": float((y == pred).mean()),
        "balanced_accuracy": float(rec.mean()),
        "mcc": mcc,
        "cohen_kappa": kappa,
        "ece": expected_calibration_error(p, y),
        "brier": brier_score_multiclass(p, y),
        "nll": nll_score(p, y),
        "confidence_gap": confidence_gap(p, y),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
    }
    aurocs, auprcs = [], []
    for i, name in enumerate(LABELS):
        t = y == i
        ap = float(average_precision_score(t, p[:, i])) if t.any() else None
        auc = float(roc_auc_score(t, p[:, i])) if (t.any() and (~t).any()) else None
        if ap is not None:
            auprcs.append(ap)
        if auc is not None:
            aurocs.append(auc)
        out[name.lower()] = {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(sup[i]),
            "auprc": ap,
            "auroc": auc,
        }
    out["macro_auroc"] = float(np.mean(aurocs)) if aurocs else None
    out["macro_auprc"] = float(np.mean(auprcs)) if auprcs else None
    return out


def compute_multi_go_blind_rate(probs: np.ndarray, labels: np.ndarray, frame: pd.DataFrame) -> dict[str, Any]:
    """Measure % of conflicting multi-GO mutations where the model predicted the same class for all GO queries."""
    mut_col = "mutations" if "mutations" in frame.columns else "snp"
    pred = np.asarray(probs).argmax(axis=1)
    y = np.asarray(labels, dtype=np.int64)
    tmp = pd.DataFrame({
        "pid": frame["protein_id"].astype(str).to_numpy(),
        "mut": frame[mut_col].astype(str).to_numpy(),
        "y": y,
        "pred": pred,
    })
    grp = tmp.groupby(["pid", "mut"], sort=False)
    n_multi = 0
    n_conflict = 0
    n_blind = 0
    conflict_rows = np.zeros(len(tmp), dtype=bool)
    for _, idx in grp.groups.items():
        idx_arr = np.asarray(list(idx), dtype=np.int64)
        if len(idx_arr) < 2:
            continue
        n_multi += 1
        if len(np.unique(y[idx_arr])) > 1:
            n_conflict += 1
            conflict_rows[idx_arr] = True
            if len(np.unique(pred[idx_arr])) == 1:
                n_blind += 1
    return {
        "multi_go_mutations": int(n_multi),
        "conflicting_multi_go_mutations": int(n_conflict),
        "blind_same_class_rate": float(n_blind / n_conflict) if n_conflict > 0 else None,
        "conflict_row_mask": conflict_rows,
    }


def evaluate_full_diagnostics(
    probs: np.ndarray,
    labels: np.ndarray,
    frame: pd.DataFrame,
    train_frame: pd.DataFrame | None = None,
    has_3d_mask: np.ndarray | None = None,
    raw_probs: np.ndarray | None = None,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Compute overall metrics + calibration before/after TS + biological slice breakdown."""
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    report: dict[str, Any] = {
        "overall": summarize_predictions(p, y),
    }
    if temperature is not None:
        report["temperature"] = float(temperature)
    if raw_probs is not None:
        rp = np.asarray(raw_probs, dtype=np.float64)
        report["raw_calibration"] = {
            "raw_ece": expected_calibration_error(rp, y),
            "raw_brier": brier_score_multiclass(rp, y),
            "raw_nll": nll_score(rp, y),
            "ts_ece": report["overall"]["ece"],
            "ts_brier": report["overall"]["brier"],
            "ts_nll": report["overall"]["nll"],
        }

    slices: dict[str, Any] = {}
    multi_info = compute_multi_go_blind_rate(p, y, frame)
    conflict_mask = multi_info.pop("conflict_row_mask")
    report["multi_go_analysis"] = multi_info
    if conflict_mask.any():
        slices["multi_go_conflict"] = summarize_predictions(p[conflict_mask], y[conflict_mask])

    if train_frame is not None and "matched_go_id" in train_frame.columns and "matched_go_id" in frame.columns:
        go_counts = train_frame["matched_go_id"].astype(str).value_counts().to_dict()
        counts = np.array([go_counts.get(str(g), 0) for g in frame["matched_go_id"]], dtype=np.int64)
        common_m = counts >= 10
        rare_m = (counts >= 1) & (counts < 10)
        unseen_m = counts == 0
        clean_common_m = common_m & (~conflict_mask)
        for name, mask in (
            ("common_go", common_m),
            ("rare_go", rare_m),
            ("unseen_go", unseen_m),
            ("clean_common_go", clean_common_m),
        ):
            if mask.any():
                slices[name] = summarize_predictions(p[mask], y[mask])

    if has_3d_mask is not None:
        m3d = np.asarray(has_3d_mask, dtype=bool)
        if m3d.any():
            slices["has_3d"] = summarize_predictions(p[m3d], y[m3d])

    if "is_combinatorial" in frame.columns:
        combo = frame["is_combinatorial"].astype(str).str.lower().eq("true").to_numpy()
        if combo.any():
            slices["combinatorial"] = summarize_predictions(p[combo], y[combo])
        if (~combo).any():
            slices["single_substitution"] = summarize_predictions(p[~combo], y[~combo])

    report["slices"] = slices
    return report
