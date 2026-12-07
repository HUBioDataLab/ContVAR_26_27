"""Comprehensive unit & integration tests for decoder/contvar_addons and contvar_mf compatibility."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

DECODER_DIR = Path(__file__).resolve().parents[2]
CONTVAR_MF_ROOT = DECODER_DIR / "new_decoder" / "contvar_decoder_mf_window7"
for p in (DECODER_DIR, CONTVAR_MF_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import contvar_addons as ca  # noqa: E402
from contvar_mf import data as mf_data  # noqa: E402
from contvar_mf import model as mf_model  # noqa: E402
from contvar_mf import train as mf_train  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Config loading, validation, presets & CLI overrides
# ---------------------------------------------------------------------------

def test_all_four_presets_load_and_have_expected_dims():
    off = ca.load_addon_config("off_baseline")
    assert not off.any_enabled()
    assert off.aux_dim == 0

    fast = ca.load_addon_config("fast_offline_biophys")
    assert fast.any_enabled()
    assert fast.aux_dim == 15
    assert fast.active_aux_groups() == ["biophysical"]
    assert fast.losses["reverse_consistency"] is True
    assert fast.losses["identity_neutral"] is True

    rec = ca.load_addon_config("bio_recommended")
    assert rec.aux_dim == 39
    assert "detango" not in rec.active_aux_groups()
    assert rec.modules["go_dag_gnn"] is True
    assert rec.modules["pubmedbert_gate"] is False

    full = ca.load_addon_config("full_opt123")
    assert full.aux_dim == 43
    assert "detango" in full.active_aux_groups()
    assert full.modules["go_dag_gnn"] is True
    assert full.modules["pubmedbert_gate"] is True
    assert full.modules["window_addon"] == "x6_center_ctx"


def test_group_and_single_feature_on_off_cli_overrides():
    parser = argparse.ArgumentParser()
    ca.add_addon_cli_args(parser)
    args = parser.parse_args([
        "--addons-config", "bio_recommended",
        "--aux-group", "alphafold_3d=off",
        "--aux-feature", "grantham_dist=off",
        "--aux-feature", "func_esm_sbi=on",
        "--go-dag", "off",
        "--symmetry", "off",
    ])
    cfg = ca.addon_config_from_args(args)
    assert cfg is not None
    # Started at 39 -> minus 6 alphafold -> minus 1 grantham_dist -> plus 1 func_esm_sbi = 33
    assert cfg.aux_dim == 33
    assert "af_plddt" not in cfg.active_aux_features()
    assert "grantham_dist" not in cfg.active_aux_features()
    assert "func_esm_sbi" in cfg.active_aux_features()
    assert cfg.modules["go_dag_gnn"] is False
    assert cfg.losses["reverse_consistency"] is False
    assert cfg.losses["identity_neutral"] is False


def test_unknown_config_key_or_feature_fails_fast():
    with pytest.raises(ValueError, match="Unknown config key"):
        ca.load_addon_config({"modules": {"nonexistent_flag": "on"}})
    with pytest.raises(ValueError, match="Unknown aux feature"):
        ca.load_addon_config("bio_recommended", cli_overrides={"aux_feature": ["af_pldt_typo=off"]})
    with pytest.raises(ValueError, match="Unknown aux group"):
        ca.load_addon_config("bio_recommended", cli_overrides={"aux_group": ["fake_group=off"]})


def test_no_cli_flags_returns_none_for_pure_baseline():
    parser = argparse.ArgumentParser()
    ca.add_addon_cli_args(parser)
    args = parser.parse_args([])
    assert ca.addon_config_from_args(args) is None


# ---------------------------------------------------------------------------
# 2. AuxFeatureStore: offline biophysical, keyed asset, train-only DETANGO
# ---------------------------------------------------------------------------

def _synthetic_frame(n: int = 30, real_keys: bool = True) -> pd.DataFrame:
    if real_keys:
        z = np.load(ca.ASSETS_DIR / "contvar_addons_aux_keyed.npz", allow_pickle=False)
        keys = [str(k) for k in z["row_keys"][:n]]
        pids, muts, gos = zip(*(k.split("|") for k in keys))
    else:
        pids = [f"P{i:05d}" for i in range(n)]
        muts = ["A10G" if i % 2 == 0 else "R25W;K30E" for i in range(n)]
        gos = ["GO:0005524" for _ in range(n)]
    labels = ["LOF", "GOF", "NEUTRAL"]
    return pd.DataFrame({
        "sample_id": [f"s{i}" for i in range(n)],
        "protein_id": list(pids),
        "mutations": list(muts),
        "matched_go_id": list(gos),
        "namespace": ["molecular_function"] * n,
        "split": ["train"] * n,
        "label": [labels[i % 3] for i in range(n)],
        "label_idx": [i % 3 for i in range(n)],
        "is_combinatorial": [";" in m for m in muts],
        "augmented": [False] * n,
        "common_test": [True] * n,
        "common_key": [f"k{i}" for i in range(n)],
        "seen_in_train": [True] * n,
        "multiple_labels_for_input": [False] * n,
    })


def test_aux_store_offline_biophysical_needs_zero_external_files():
    cfg = ca.load_addon_config("fast_offline_biophys")
    cfg.raw["assets"]["aux_keyed_path"] = "/nonexistent/path/should_not_be_read.npz"
    store = ca.AuxFeatureStore(cfg)
    assert not store.needs_keyed_asset
    df_tr = _synthetic_frame(24, real_keys=False)
    df_va = _synthetic_frame(10, real_keys=False)
    x_tr = store.fit_transform_train(df_tr)
    x_va = store.transform(df_va)
    assert x_tr.shape == (24, 15)
    assert x_va.shape == (10, 15)
    assert np.isfinite(x_tr).all() and np.isfinite(x_va).all()


def test_aux_store_keyed_43_and_missing_asset_fails_fast():
    cfg_bad = ca.load_addon_config("bio_recommended")
    cfg_bad.raw["assets"]["aux_keyed_path"] = "/nonexistent/missing.npz"
    with pytest.raises(FileNotFoundError, match="Required auxiliary feature asset not found"):
        ca.AuxFeatureStore(cfg_bad)

    cfg = ca.load_addon_config("full_opt123")
    store = ca.AuxFeatureStore(cfg)
    df_tr = _synthetic_frame(40, real_keys=True)
    df_te = _synthetic_frame(12, real_keys=True)
    x_tr = store.fit_transform_train(df_tr)
    x_te = store.transform(df_te)
    assert x_tr.shape == (40, 43)
    assert x_te.shape == (12, 43)
    assert np.isfinite(x_tr).all() and np.isfinite(x_te).all()


# ---------------------------------------------------------------------------
# 3. PyTorch Modules (AddonKit) & Symmetry / Focal / Mixup / EMA Losses
# ---------------------------------------------------------------------------

def test_addon_kit_all_modules_forward_and_backward():
    cfg = ca.load_addon_config("full_opt123", cli_overrides={"head_addon": "x2_magdir"})
    kit = ca.AddonKit(cfg, hidden_dim=32, go_dim=20, input_dim=16)
    dag = np.load(ca.ASSETS_DIR / "mf_go_dag.npz", allow_pickle=False)
    sample_gos = [str(g) for g in dag["go_ids"][:6]]

    go = torch.randn(6, 20, requires_grad=True)
    h = torch.randn(6, 32, requires_grad=True)
    aux = torch.randn(6, 43)
    wt_w = torch.randn(6, 7, 16)
    var_w = torch.randn(6, 7, 16)
    mask = torch.ones(6, 7, dtype=torch.bool)
    default_logits = torch.randn(6, 3)

    go_e = kit.enrich_go(go, go_ids=sample_gos)
    assert go_e.shape == (6, 20)
    h2 = kit.apply_aux(h, aux, go=go_e)
    h3 = kit.apply_window(h2, wt_w, var_w, mask, mask, go_e)
    logits = kit.apply_head(h3, default_logits)
    assert logits.shape == (6, 3)

    loss = logits.sum()
    loss.backward()
    assert go.grad is not None and h.grad is not None


def test_symmetry_losses_mixup_and_ema():
    cfg = ca.load_addon_config(
        "fast_offline_biophys",
        cli_overrides={"loss_type": "focal", "mixup": "on", "ema": "on"},
    )
    model = mf_model.PairedGODecoder(input_dim=16, go_dim=10, width=16, heads=2, head="multiclass", pair_mode="joint", window_mode="pair_mean")
    model.addon_kit = ca.AddonKit(cfg, hidden_dim=16, go_dim=10, input_dim=16)
    ema = ca.ModelEMA(model, decay=0.9)
    cw, priors = ca.compute_class_weights(np.array([0, 0, 0, 1, 2, 2]))
    mask = ca.build_signed_aux_mask(cfg.active_aux_features(), torch.device("cpu"))

    inputs = {
        "wt": {"global": torch.randn(6, 16), "mut": torch.randn(6, 16)},
        "var": {"global": torch.randn(6, 16), "mut": torch.randn(6, 16)},
        "go": torch.randn(6, 10),
        "wt_window": torch.randn(6, 7, 16),
        "var_window": torch.randn(6, 7, 16),
        "wt_mask": torch.ones(6, 7, dtype=torch.bool),
        "var_mask": torch.ones(6, 7, dtype=torch.bool),
        "aux": torch.randn(6, 15),
    }
    labels = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)
    loss, out = ca.compute_total_loss(
        model, inputs, labels, cfg, head_kind="multiclass",
        class_weights=cw, class_priors=priors, signed_aux_mask=mask,
    )
    assert torch.isfinite(loss)
    loss.backward()
    ema.update(model)
    with ema.apply_to(model):
        out_ema = model(**inputs)
        assert out_ema["logits"].shape == (6, 3)


# ---------------------------------------------------------------------------
# 4. Calibration, Diagnostics (Multi-GO blind rate), Late Fusion & Hybrid
# ---------------------------------------------------------------------------

def test_temperature_scaling_and_late_fusion_and_diagnostics():
    rng = np.random.default_rng(42)
    y = rng.integers(0, 3, size=120)
    # Deliberately overconfident logits: ~65% accuracy scaled by 4x -> optimal T > 1.5
    base = (np.eye(3)[y] * 1.2 + rng.normal(0, 1.5, size=(120, 3))) * 4.0
    raw_nll = ca.nll_score(ca.softmax_np(base), y)
    t = ca.fit_temperature(base, y)
    assert t > 1.5
    cal_p = ca.apply_temperature(base, t)
    assert ca.nll_score(cal_p, y) < raw_nll

    # Late fusion of 2 models
    z2 = np.eye(3)[y] * 3.0 + rng.normal(0, 1.5, size=(120, 3))
    fused = ca.calibrated_late_fusion([base, z2], [base, z2], y)
    assert fused["n_models"] == 2
    assert fused["test_probs"].shape == (120, 3)

    # Multi-GO blind rate exact check (1 conflicting mutation predicted identically -> rate 1.0)
    df = pd.DataFrame({
        "protein_id": ["P1", "P1", "P2"],
        "mutations": ["A1G", "A1G", "K5E"],
        "matched_go_id": ["GO:0000001", "GO:0000002", "GO:0000001"],
    })
    probs = np.array([[0.9, 0.05, 0.05], [0.8, 0.1, 0.1], [0.1, 0.1, 0.8]])
    labels = np.array([0, 2, 2])
    diag = ca.evaluate_full_diagnostics(probs, labels, df, train_frame=df)
    assert diag["multi_go_analysis"]["conflicting_multi_go_mutations"] == 1
    assert diag["multi_go_analysis"]["blind_same_class_rate"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 5. End-to-End contvar_mf.train.fit Integration (Addons OFF vs Addons ON)
# ---------------------------------------------------------------------------

class _TinyStore:
    allow_combinatorial = True

    def __init__(self, n: int, go_ids: list[str]):
        rng = np.random.default_rng(7)
        uniq_go = sorted(set(go_ids))
        vecs = torch.from_numpy(rng.normal(size=(len(uniq_go), 200)).astype(np.float32))
        go_to_row = {g: i for i, g in enumerate(uniq_go)}
        self.go = SimpleNamespace(
            dimension=200,
            go_to_row=go_to_row,
            vectors=vecs,
            lookup=lambda ids: torch.stack([vecs[go_to_row[g]] for g in ids]),
        )
        keys = [f"k{i}" for i in range(n)]
        self.maps = {s: {k: i for i, k in enumerate(keys)} for s in ("global", "mut", "window")}
        self.global_vectors = torch.from_numpy(rng.normal(size=(n, 1280)).astype(np.float32))
        self.mut_vectors = torch.from_numpy(rng.normal(size=(n, 1280)).astype(np.float32))
        self.window_tokens = torch.from_numpy(rng.normal(size=(n, 7, 1280)).astype(np.float16))
        self.window_masks = torch.ones((n, 7), dtype=torch.bool)
        self.window_means = self.window_tokens.float().mean(dim=1)


def _attach_feature_keys(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    keys = [f"k{i}" for i in range(len(df))]
    for side in ("wt", "var"):
        for scale in ("global", "mut", "window"):
            df[f"{side}_{scale}_key"] = keys
    return df


def test_contvar_mf_fit_and_reload_with_addons_enabled(tmp_path: Path):
    df = _attach_feature_keys(_synthetic_frame(18, real_keys=True))
    store = _TinyStore(18, df["matched_go_id"].tolist())
    cfg = ca.load_addon_config("bio_recommended")
    aux_store = ca.AuxFeatureStore(cfg)
    aux_tr = aux_store.fit_transform_train(df)
    aux_va = aux_store.transform(df)
    dag = np.load(ca.ASSETS_DIR / "mf_go_dag.npz", allow_pickle=False)
    dag_map = {str(g): i for i, g in enumerate(dag["go_ids"])}
    dag_idx = np.array([dag_map.get(str(g), -1) for g in df["matched_go_id"]], dtype=np.int64)

    datasets = {
        "train": mf_data.PairDataset(None, store, "pair_mean", frame=df, aux_array=aux_tr, go_dag_idx=dag_idx),
        "val": mf_data.PairDataset(None, store, "pair_mean", frame=df, aux_array=aux_va, go_dag_idx=dag_idx),
    }
    condition = dict(number=1, name="test_bio_cond", cohort="mean", family="hard",
                     window_mode="pair_mean", head="multiclass", pair_mode="joint")
    settings = dict(seed=42, epochs=2, patience=2, batch_size=6, lr=1e-3,
                    weight_decay=1e-4, width=16, attention_heads=2, dropout=0.1,
                    gradient_clip=5.0, class_balancing=False, reverse_penalty=False)
    dest = tmp_path / "run_bio"
    res = mf_train.fit(
        condition, datasets, torch.device("cpu"), dest, settings, {},
        addon_config=cfg, aux_store_state=aux_store.state_dict(),
    )
    assert (dest / "resolved_addons_config.yaml").is_file()
    assert (dest / "val_logits.npy").is_file()
    assert (dest / "val_diagnostics.json").is_file()
    assert "val_temperature" in res

    # Reload checkpoint and verify forward works seamlessly
    loaded, ckpt = mf_model.load_decoder(dest / "best.pt", "cpu", anc2vec_table=store.go)
    assert loaded.addon_kit is not None
    assert ckpt["addons_fingerprint"] == cfg.fingerprint()
    loader = torch.utils.data.DataLoader(datasets["val"], batch_size=6)
    ev_res, _, logits = mf_train.evaluate(loaded, loader, torch.device("cpu"), return_logits=True)
    assert logits.shape == (18, 3)
    assert np.isfinite(ev_res["macro_f1"])
