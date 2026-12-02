"""Calibrated Late Fusion (Uniform 1/N) and 3-Paradigm Hybrid (HistGBDT) CLI & API.

Zero test-set weight tuning:
  1. Each saved model run m fits a single scalar temperature T_m > 0 strictly on val_logits.
  2. Calibrated test probabilities p_m = softmax(z_m / T_m) are averaged uniformly (1/N).
  3. Optional 3-Paradigm Hybrid trains HistGradientBoostingClassifier strictly on train
     (active aux features + train-only PCA-32 of Anc2Vec GO embeddings) and blends via
     either fixed 0.75/0.25 (zero tuning) or validation-selected alpha in [0, 1].
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

from .aux_store import AuxFeatureStore
from .calibration import apply_temperature, fit_temperature
from .config import AddonConfig, load_addon_config
from .diagnostics import evaluate_full_diagnostics


def calibrated_late_fusion(
    val_logits_list: Sequence[np.ndarray],
    test_logits_list: Sequence[np.ndarray],
    val_labels: np.ndarray,
) -> dict[str, Any]:
    """Fit val-only T_m for each model m and return uniform (1/N) averaged val & test probabilities."""
    if not val_logits_list or len(val_logits_list) != len(test_logits_list):
        raise ValueError("val_logits_list and test_logits_list must be non-empty and same length")
    temps: list[float] = []
    val_probs_all: list[np.ndarray] = []
    test_probs_all: list[np.ndarray] = []
    for vz, tz in zip(val_logits_list, test_logits_list):
        t = fit_temperature(vz, val_labels)
        temps.append(t)
        val_probs_all.append(apply_temperature(vz, t))
        test_probs_all.append(apply_temperature(tz, t))
    val_avg = np.mean(np.stack(val_probs_all, axis=0), axis=0)
    test_avg = np.mean(np.stack(test_probs_all, axis=0), axis=0)
    return {
        "temperatures": temps,
        "val_probs": val_avg,
        "test_probs": test_avg,
        "n_models": len(temps),
    }


def train_histgbdt_tabular(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    train_labels: np.ndarray,
    config: AddonConfig,
    go_vectors_train: np.ndarray | None = None,
    go_vectors_val: np.ndarray | None = None,
    go_vectors_test: np.ndarray | None = None,
    pca_components: int = 32,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Train HistGBDT strictly on train (active aux + optional train-only PCA-32 of GO vectors)."""
    store = AuxFeatureStore(config)
    x_tr = store.fit_transform_train(train_frame)
    x_va = store.transform(val_frame)
    x_te = store.transform(test_frame)

    if go_vectors_train is not None and go_vectors_val is not None and go_vectors_test is not None:
        k = min(pca_components, go_vectors_train.shape[1], max(1, len(train_frame) - 1))
        pca = PCA(n_components=k, random_state=seed)
        g_tr = pca.fit_transform(np.asarray(go_vectors_train, dtype=np.float32))
        g_va = pca.transform(np.asarray(go_vectors_val, dtype=np.float32))
        g_te = pca.transform(np.asarray(go_vectors_test, dtype=np.float32))
        x_tr = np.concatenate([x_tr, g_tr], axis=1)
        x_va = np.concatenate([x_va, g_va], axis=1)
        x_te = np.concatenate([x_te, g_te], axis=1)

    clf = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=seed,
    )
    clf.fit(x_tr, np.asarray(train_labels, dtype=np.int64))
    return clf.predict_proba(x_va), clf.predict_proba(x_te)


def blend_hybrid(
    p_mm_val: np.ndarray,
    p_mm_test: np.ndarray,
    p_gbdt_val: np.ndarray,
    p_gbdt_test: np.ndarray,
    val_labels: np.ndarray,
    alpha_mode: str = "0.25",
) -> dict[str, Any]:
    """Blend Multimodal probabilities with HistGBDT probabilities (fixed alpha or val-only tuned alpha)."""
    if str(alpha_mode).strip().lower() == "val_tuned":
        best_a, best_f1 = 0.25, -1.0
        for a in np.linspace(0.0, 1.0, 101):
            pv = (1.0 - a) * p_mm_val + a * p_gbdt_val
            f1 = float(f1_score(val_labels, pv.argmax(axis=1), average="macro", zero_division=0))
            if f1 > best_f1:
                best_f1, best_a = f1, float(a)
        alpha = best_a
    else:
        alpha = float(alpha_mode)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    return {
        "alpha": alpha,
        "alpha_mode": str(alpha_mode),
        "val_probs": (1.0 - alpha) * p_mm_val + alpha * p_gbdt_val,
        "test_probs": (1.0 - alpha) * p_mm_test + alpha * p_gbdt_test,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="Run directories containing val_logits.npy and test_logits.npy")
    parser.add_argument("--train-tsv", type=Path, required=True)
    parser.add_argument("--val-tsv", type=Path, required=True)
    parser.add_argument("--test-tsv", type=Path, required=True)
    parser.add_argument("--go-anc2vec", type=Path, default=None, help="Optional Anc2Vec .npz for HistGBDT PCA-32")
    parser.add_argument("--hybrid", type=str, default="off", help="on | off (combine with HistGBDT)")
    parser.add_argument("--alpha", type=str, default="0.25", help="Fixed float in [0,1] (default 0.25) or 'val_tuned'")
    parser.add_argument("--addons-config", type=str, default="full_opt123", help="Aux config for HistGBDT features")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON summary path")
    args = parser.parse_args()

    train_df = pd.read_csv(args.train_tsv, sep="\t", keep_default_na=False)
    val_df = pd.read_csv(args.val_tsv, sep="\t", keep_default_na=False)
    test_df = pd.read_csv(args.test_tsv, sep="\t", keep_default_na=False)
    y_tr = train_df["label_idx"].to_numpy(dtype=np.int64)
    y_va = val_df["label_idx"].to_numpy(dtype=np.int64)
    y_te = test_df["label_idx"].to_numpy(dtype=np.int64)

    val_logits_list, test_logits_list = [], []
    for run_dir in args.runs:
        vp = run_dir / "val_logits.npy"
        tp = run_dir / "test_logits.npy"
        if not vp.is_file() or not tp.is_file():
            raise FileNotFoundError(f"Missing val_logits.npy or test_logits.npy in {run_dir}")
        val_logits_list.append(np.load(vp))
        test_logits_list.append(np.load(tp))

    fused = calibrated_late_fusion(val_logits_list, test_logits_list, y_va)
    report: dict[str, Any] = {
        "runs": [str(r) for r in args.runs],
        "temperatures": fused["temperatures"],
        "late_fusion_val": evaluate_full_diagnostics(fused["val_probs"], y_va, val_df, train_frame=train_df),
        "late_fusion_test": evaluate_full_diagnostics(fused["test_probs"], y_te, test_df, train_frame=train_df),
    }

    if str(args.hybrid).strip().lower() in ("on", "true", "1", "yes"):
        cfg = load_addon_config(args.addons_config)
        g_tr = g_va = g_te = None
        if args.go_anc2vec is not None and args.go_anc2vec.is_file():
            z = np.load(args.go_anc2vec, allow_pickle=True)
            id_key = "go_ids" if "go_ids" in z else list(z.keys())[0]
            emb_key = "embeddings" if "embeddings" in z else list(z.keys())[1]
            go_map = {str(g): z[emb_key][i] for i, g in enumerate(z[id_key])}
            dim = z[emb_key].shape[1]
            g_tr = np.stack([go_map.get(str(g), np.zeros(dim)) for g in train_df["matched_go_id"]])
            g_va = np.stack([go_map.get(str(g), np.zeros(dim)) for g in val_df["matched_go_id"]])
            g_te = np.stack([go_map.get(str(g), np.zeros(dim)) for g in test_df["matched_go_id"]])
        p_gbdt_va, p_gbdt_te = train_histgbdt_tabular(
            train_df, val_df, test_df, y_tr, cfg,
            go_vectors_train=g_tr, go_vectors_val=g_va, go_vectors_test=g_te,
        )
        hyb = blend_hybrid(fused["val_probs"], fused["test_probs"], p_gbdt_va, p_gbdt_te, y_va, alpha_mode=args.alpha)
        report["hybrid"] = {
            "alpha": hyb["alpha"],
            "alpha_mode": hyb["alpha_mode"],
            "gbdt_test": evaluate_full_diagnostics(p_gbdt_te, y_te, test_df, train_frame=train_df),
            "hybrid_test": evaluate_full_diagnostics(hyb["test_probs"], y_te, test_df, train_frame=train_df),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    f1_mm = report["late_fusion_test"]["overall"]["macro_f1"]
    auc_mm = report["late_fusion_test"]["overall"]["macro_auroc"]
    print(f"FUSION_COMPLETE n_runs={len(args.runs)} test_F1={f1_mm:.4f} test_mAUROC={auc_mm:.4f}", flush=True)
    if "hybrid" in report:
        f1_h = report["hybrid"]["hybrid_test"]["overall"]["macro_f1"]
        auc_h = report["hybrid"]["hybrid_test"]["overall"]["macro_auroc"]
        print(f"HYBRID_COMPLETE alpha={report['hybrid']['alpha']:.2f} test_F1={f1_h:.4f} test_mAUROC={auc_h:.4f}", flush=True)


if __name__ == "__main__":
    main()
