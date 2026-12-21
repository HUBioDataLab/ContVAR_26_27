"""Comprehensive unit, regression & integration tests for decoder/contvar_addons and contvar_mf."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

DECODER_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = DECODER_DIR.parent
CONTVAR_MF_ROOT = DECODER_DIR / "new_decoder" / "contvar_decoder_mf_window7"
for p in (DECODER_DIR, CONTVAR_MF_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import contvar_addons as ca  # noqa: E402
from contvar_addons import build_assets  # noqa: E402
from contvar_mf import data as mf_data  # noqa: E402
from contvar_mf import model as mf_model  # noqa: E402
from contvar_mf import report as mf_report  # noqa: E402
from contvar_mf import train as mf_train  # noqa: E402
from contvar_mf import verify_run as mf_verify  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Config loading, 4 presets, YAML/CLI parity, portable paths & fail-fast
# ---------------------------------------------------------------------------

def test_all_four_presets_load_and_have_expected_dims():
    presets_on_disk = sorted(p.stem for p in ca.CONFIGS_DIR.glob("*.yaml"))
    assert presets_on_disk == [
        "aux_only_concat",
        "aux_only_film",
        "delta_charge_film",
        "off_baseline",
    ]

    off = ca.load_addon_config("off_baseline")
    assert not off.any_enabled()
    assert off.aux_dim == 0

    dc = ca.load_addon_config("delta_charge_film")
    assert dc.any_enabled()
    assert dc.aux_dim == 1
    assert dc.active_aux_features() == ["delta_charge"]
    assert dc.active_aux_groups() == ["aa_chemistry"]
    assert dc.modules["aux_fusion"] == "film"
    assert dc.is_pure_aux_only()

    concat = ca.load_addon_config("aux_only_concat")
    assert concat.any_enabled()
    assert concat.aux_dim == 12
    assert concat.active_aux_groups() == ["aa_chemistry"]
    assert concat.modules["aux_fusion"] == "concat"
    assert concat.is_pure_aux_only()

    film = ca.load_addon_config("aux_only_film")
    assert film.any_enabled()
    assert film.aux_dim == 12
    assert film.active_aux_groups() == ["aa_chemistry"]
    assert film.modules["aux_fusion"] == "film"
    assert film.is_pure_aux_only()


def test_strict_fail_fast_toggles_and_yaml_cli_parity(tmp_path: Path):
    # 1. Enabling an aux group while aux_fusion == off MUST raise ValueError (not silently yield 0)
    with pytest.raises(ValueError, match="aux_fusion is 'off'"):
        ca.load_addon_config("off_baseline", cli_overrides={"aux_group": ["aa_chemistry=on"]})

    # 2. Enabling --aux-film on without selecting any features MUST raise ValueError
    parser = argparse.ArgumentParser()
    ca.add_addon_cli_args(parser)
    args_empty_film = parser.parse_args(["--aux-film", "on"])
    with pytest.raises(ValueError, match="0 auxiliary features are enabled"):
        ca.addon_config_from_args(args_empty_film)

    # 3. Combining --aux-film on with --aux-group aa_chemistry=on activates all 12 features
    args_group = parser.parse_args(["--aux-film", "on", "--aux-group", "aa_chemistry=on"])
    cfg_grp = ca.addon_config_from_args(args_group)
    assert cfg_grp is not None and cfg_grp.aux_dim == 12

    # 4. Minimal YAML with ONLY `delta_charge: on` (enabled omitted) matches CLI `--aux-feature delta_charge=on`
    minimal_feat_yaml = tmp_path / "min_feat.yaml"
    minimal_feat_yaml.write_text(
        "modules:\n  aux_fusion: film\naux_features:\n  aa_chemistry:\n    delta_charge: on\n",
        encoding="utf-8",
    )
    cfg_min_feat = ca.load_addon_config(minimal_feat_yaml)
    assert cfg_min_feat.aux_dim == 1
    assert cfg_min_feat.active_aux_features() == ["delta_charge"]

    # 5. Minimal YAML with ONLY `aa_chemistry: {enabled: on}` (no feature keys) matches CLI `--aux-group aa_chemistry=on`
    minimal_grp_yaml = tmp_path / "min_grp.yaml"
    minimal_grp_yaml.write_text(
        "modules:\n  aux_fusion: film\naux_features:\n  aa_chemistry:\n    enabled: on\n",
        encoding="utf-8",
    )
    cfg_min_grp = ca.load_addon_config(minimal_grp_yaml)
    assert cfg_min_grp.aux_dim == 12

    # 6. Contradictory YAML (`enabled: off` + `delta_charge: on`) MUST fail fast with ValueError
    bad_contra_yaml = tmp_path / "contradictory.yaml"
    bad_contra_yaml.write_text(
        "modules:\n  aux_fusion: film\naux_features:\n  aa_chemistry:\n    enabled: off\n    delta_charge: on\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Contradictory config"):
        ca.load_addon_config(bad_contra_yaml)

    # 7. Turning off all features inside the enabled group fails fast
    with pytest.raises(ValueError, match="0 auxiliary features are enabled"):
        ca.load_addon_config(
            "aux_only_concat",
            cli_overrides={
                "aux_feature": [f"{f}=off" for f in ca.AUX_FEATURE_CATALOG["aa_chemistry"]],
            },
        )

    # 8. Dict with group enabled=True and all 12 features explicitly False fails fast
    bad_dict = ca.load_addon_config("aux_only_concat").to_dict()
    for f in ca.AUX_FEATURE_CATALOG["aa_chemistry"]:
        bad_dict["aux_features"]["aa_chemistry"][f] = False
    with pytest.raises(ValueError, match="enabled=on, but all individual features"):
        ca.load_addon_config(bad_dict)

    # 9. Unknown cli_overrides key fails fast
    with pytest.raises(ValueError, match="Unknown cli_overrides key"):
        ca.load_addon_config("aux_only_concat", cli_overrides={"bogus_key": "on"})


def test_group_and_single_feature_on_off_cli_overrides():
    parser = argparse.ArgumentParser()
    ca.add_addon_cli_args(parser)
    args = parser.parse_args([
        "--addons-config", "aux_only_film",
        "--aux-feature", "grantham_dist=off",
        "--aux-feature", "delta_polarity=off",
    ])
    cfg = ca.addon_config_from_args(args)
    assert cfg is not None
    assert cfg.aux_dim == 10
    assert "grantham_dist" not in cfg.active_aux_features()
    assert "delta_polarity" not in cfg.active_aux_features()
    assert "delta_charge" in cfg.active_aux_features()


def test_unknown_config_key_or_removed_group_fails_fast():
    assert list(ca.ALL_AUX_GROUPS) == ["aa_chemistry"]
    assert len(ca.ALL_AUX_FEATURES) == 12
    with pytest.raises(ValueError, match="Unknown config key"):
        ca.load_addon_config({"modules": {"nonexistent_flag": "on"}})
    with pytest.raises(ValueError, match="Unknown config key"):
        ca.load_addon_config({"aux_features": {"aa_chemistry": {"typo_feat": "on"}}})
    with pytest.raises(ValueError, match="Unknown aux feature"):
        ca.load_addon_config("aux_only_film", cli_overrides={"aux_feature": ["grantham_typo=off"]})
    with pytest.raises(ValueError, match="Unknown aux group"):
        ca.load_addon_config("aux_only_film", cli_overrides={"aux_group": ["fake_group=off"]})
    with pytest.raises(ValueError, match="Unknown aux group"):
        ca.load_addon_config("aux_only_film", cli_overrides={"aux_group": ["alphafold_3d=on"]})


def test_no_cli_flags_returns_none_for_pure_baseline():
    parser = argparse.ArgumentParser()
    ca.add_addon_cli_args(parser)
    args = parser.parse_args([])
    assert ca.addon_config_from_args(args) is None


def test_condition_compatibility_allows_all_joint_and_rejects_score_difference():
    for preset in ("delta_charge_film", "aux_only_film", "aux_only_concat"):
        cfg = ca.load_addon_config(preset)
        cfg.validate_condition_compatibility({"head": "parallel", "pair_mode": "joint"})
        cfg.validate_condition_compatibility({"head": "multiclass", "pair_mode": "joint"})
        with pytest.raises(ValueError, match="score_difference"):
            cfg.validate_condition_compatibility({"head": "multiclass", "pair_mode": "score_difference"})


def test_portable_asset_paths_reloadable_yaml_and_content_hash_fingerprint(tmp_path: Path):
    default_cfg = ca.load_addon_config("aux_only_film")
    # Default config MUST store a portable relative POSIX path (never a local C:\Users\... path!)
    assert default_cfg.assets["aux_keyed_path"] == "assets/contvar_addons_aux_keyed.npz"
    assert default_cfg.resolve_asset_path("aux_keyed_path").is_file()

    src_asset = ca.ASSETS_DIR / "contvar_addons_aux_keyed.npz"
    copy_asset = tmp_path / "aux_copy.npz"
    shutil.copy2(src_asset, copy_asset)

    cfg_copy = ca.load_addon_config("aux_only_film")
    cfg_copy.raw["assets"]["aux_keyed_path"] = copy_asset.as_posix()
    # Identical logical config + identical file content at a different path -> IDENTICAL fingerprint!
    assert cfg_copy.fingerprint() == default_cfg.fingerprint()

    yaml_path = tmp_path / "resolved_addons_config.yaml"
    yaml_path.write_text(cfg_copy.to_yaml(), encoding="utf-8")
    reloaded = ca.load_addon_config(yaml_path)
    assert reloaded.to_dict() == cfg_copy.to_dict()
    assert reloaded.fingerprint() == cfg_copy.fingerprint()
    assert reloaded.asset_hashes() == cfg_copy.asset_hashes()

    # Mutate 1 byte at the SAME file path -> fingerprint & asset hash MUST change!
    fp_before = cfg_copy.fingerprint()
    hash_before = cfg_copy.asset_hashes()["aux_keyed_sha256"]
    with open(copy_asset, "ab") as f:
        f.write(b"\x00")
    assert cfg_copy.asset_hashes()["aux_keyed_sha256"] != hash_before
    assert cfg_copy.fingerprint() != fp_before


def test_aux_layernorm_active_for_multi_feature_and_skipped_for_single_feature():
    cfg_12 = ca.load_addon_config("aux_only_film")
    kit_12 = ca.AddonKit(cfg_12, hidden_dim=32)
    assert kit_12.aux_injector.use_layernorm is True
    assert isinstance(kit_12.aux_injector.aux_encoder[0], torch.nn.LayerNorm)

    # Single-feature preset (delta_charge_film, aux_dim == 1) MUST skip LayerNorm(1) so scalar inputs aren't zeroed
    cfg_1d = ca.load_addon_config("delta_charge_film")
    assert cfg_1d.aux_dim == 1
    kit_1d = ca.AddonKit(cfg_1d, hidden_dim=32)
    assert kit_1d.aux_injector.use_layernorm is False
    assert isinstance(kit_1d.aux_injector.aux_encoder[0], torch.nn.Linear)
    kit_1d.eval()
    with torch.no_grad():
        enc_a = kit_1d.aux_injector.aux_encoder(torch.tensor([[-2.0], [2.0]]))
        assert not torch.allclose(enc_a[0], enc_a[1])


# ---------------------------------------------------------------------------
# 2. AuxFeatureStore: 12-col asset, profile invariance, shuffled cache & offline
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


def test_keyed_asset_contains_only_12_aa_chemistry_columns():
    z = np.load(ca.ASSETS_DIR / "contvar_addons_aux_keyed.npz", allow_pickle=False)
    names = [str(x) for x in z["feature_names"]]
    assert names == list(ca.ALL_AUX_FEATURES)
    assert z["row_features"].shape[1] == 12
    assert z["var_features"].shape[1] == 12


def test_profile_invariance_across_256_real_rows():
    df = _synthetic_frame(256, real_keys=True)
    cfg_1 = ca.load_addon_config("delta_charge_film")
    cfg_12 = ca.load_addon_config("aux_only_film")
    store_1 = ca.AuxFeatureStore(cfg_1)
    store_12 = ca.AuxFeatureStore(cfg_12)

    raw_1 = store_1.extract_raw(df)
    raw_12 = store_12.extract_raw(df)

    idx_dc = store_12.active_features.index("delta_charge")
    np.testing.assert_array_equal(raw_1[:, 0], raw_12[:, idx_dc])

    cov = store_1.last_coverage_report
    assert cov["total_rows"] == 256
    assert cov["exact_row_key_hits"] == 256
    assert cov["missing_keys"] == 0


def test_shuffled_cache_and_conflicting_duplicate_keys_fail_fast(tmp_path: Path):
    df = _synthetic_frame(32, real_keys=True)
    z = np.load(ca.ASSETS_DIR / "contvar_addons_aux_keyed.npz", allow_pickle=False)
    row_key_to_idx = {str(k): i for i, k in enumerate(z["row_keys"])}
    feat_names = [str(f) for f in z["feature_names"]][:12]
    keys = [f"{p}|{m}|{g}" for p, m, g in zip(df["protein_id"], df["mutations"], df["matched_go_id"])]
    X_valid = np.stack([z["row_features"][row_key_to_idx[k], :12] for k in keys], axis=0).astype(np.float32)

    # 1. Valid aligned split succeeds
    out_npz = tmp_path / "out_valid.npz"
    summary = build_assets.build_keyed_aux_from_splits(
        {"hard_train": df}, {"hard_train": X_valid}, feat_names, out_npz
    )
    assert summary["row_keys"] == len(set(keys))

    # 2. Row-shuffled cache MUST raise ValueError
    perm = np.arange(len(df))
    perm[0], perm[1] = perm[1], perm[0]
    while np.allclose(X_valid[perm, :12], X_valid[:, :12], atol=1e-4):
        perm = np.roll(perm, 1)
    with pytest.raises(ValueError, match="Row-order / key mismatch"):
        build_assets.build_keyed_aux_from_splits(
            {"hard_train": df}, {"hard_train": X_valid[perm]}, feat_names, tmp_path / "out_bad.npz"
        )

    # 3. Duplicate key with conflicting value (> conflict_tol=1e-5, within alignment tol=1e-4) MUST raise ValueError
    df_dup = pd.concat([df.iloc[:4], df.iloc[:1]], ignore_index=True)
    X_dup = np.concatenate([X_valid[:4], X_valid[:1].copy()], axis=0)
    X_dup[-1, 0] += 5e-5
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        build_assets.build_keyed_aux_from_splits(
            {"dup": df_dup}, {"dup": X_dup}, feat_names, tmp_path / "out_dup.npz"
        )


def test_aux_store_offline_chemistry_matches_keyed_asset_and_needs_no_file():
    cfg_off = ca.load_addon_config("aux_only_film", cli_overrides={"offline_chemistry": "on"})
    cfg_off.raw["assets"]["aux_keyed_path"] = "/nonexistent/path/should_not_be_read.npz"
    store_off = ca.AuxFeatureStore(cfg_off)
    assert not store_off.needs_keyed_asset

    df_real = _synthetic_frame(64, real_keys=True)
    raw_off = store_off.extract_raw(df_real)

    cfg_keyed = ca.load_addon_config("aux_only_concat")
    store_keyed = ca.AuxFeatureStore(cfg_keyed)
    raw_keyed = store_keyed.extract_raw(df_real)
    np.testing.assert_allclose(raw_off, raw_keyed, atol=1e-4)

    df_syn = _synthetic_frame(20, real_keys=False)
    x_tr = store_off.fit_transform_train(df_syn)
    x_va = store_off.transform(df_syn)
    assert x_tr.shape == (20, 12) and x_va.shape == (20, 12)
    assert np.isfinite(x_tr).all() and np.isfinite(x_va).all()


def test_aux_store_keyed_12_and_missing_asset_fails_fast():
    cfg_bad = ca.load_addon_config("aux_only_film")
    cfg_bad.raw["assets"]["aux_keyed_path"] = "/nonexistent/missing.npz"
    with pytest.raises(FileNotFoundError, match="Required auxiliary feature asset not found"):
        ca.AuxFeatureStore(cfg_bad)

    cfg = ca.load_addon_config("aux_only_film")
    store = ca.AuxFeatureStore(cfg)
    df_tr = _synthetic_frame(40, real_keys=True)
    df_te = _synthetic_frame(12, real_keys=True)
    x_tr = store.fit_transform_train(df_tr)
    x_te = store.transform(df_te)
    assert x_tr.shape == (40, 12) and x_te.shape == (12, 12)
    assert np.isfinite(x_tr).all() and np.isfinite(x_te).all()


# ---------------------------------------------------------------------------
# 3. Baseline equivalence vs main (c0b1ec0) across all 8 joint conditions
# ---------------------------------------------------------------------------

def _load_c0b1ec0_model_module(tmp_path: Path):
    rel = "decoder/new_decoder/contvar_decoder_mf_window7/contvar_mf/model.py"
    src = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "show", f"c0b1ec0:{rel}"],
        text=True,
        encoding="utf-8",
    )
    src = src.replace("from .util import LABELS", 'LABELS = ("LOF", "GOF", "NEUTRAL")')
    out = tmp_path / "c0b1ec0_model.py"
    out.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("c0b1ec0_contvar_model", out)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("window_mode", ["none", "mean", "pair_mean", "esim"])
@pytest.mark.parametrize("head", ["parallel", "multiclass"])
def test_baseline_matches_c0b1ec0_forward_and_training_step(tmp_path: Path, window_mode: str, head: str):
    ref_mod = _load_c0b1ec0_model_module(tmp_path)

    torch.manual_seed(1234)
    ref_model = ref_mod.PairedGODecoder(
        input_dim=16, go_dim=10, width=16, heads=2, dropout=0.0,
        head=head, pair_mode="joint", window_mode=window_mode,
    )
    torch.manual_seed(1234)
    cur_model = mf_model.PairedGODecoder(
        input_dim=16, go_dim=10, width=16, heads=2, dropout=0.0,
        head=head, pair_mode="joint", window_mode=window_mode,
    )
    assert cur_model.addon_kit is None
    for k, v in ref_model.state_dict().items():
        assert torch.equal(v, cur_model.state_dict()[k])

    torch.manual_seed(99)
    batch = {
        "wt": {"mut": torch.randn(6, 16), "global": torch.randn(6, 16)},
        "var": {"mut": torch.randn(6, 16), "global": torch.randn(6, 16)},
        "go": torch.randn(6, 10),
    }
    if window_mode == "mean":
        batch["wt"]["window"] = torch.randn(6, 16)
        batch["var"]["window"] = torch.randn(6, 16)
    elif window_mode in ("pair_mean", "esim"):
        batch["wt_window"] = torch.randn(6, 7, 16)
        batch["var_window"] = torch.randn(6, 7, 16)
        batch["wt_mask"] = torch.ones(6, 7, dtype=torch.bool)
        batch["var_mask"] = torch.ones(6, 7, dtype=torch.bool)
    labels = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)

    ref_model.eval()
    cur_model.eval()
    with torch.no_grad():
        ref_out = ref_model(**batch)
        cur_out = cur_model(**batch)
    torch.testing.assert_close(ref_out["logits"], cur_out["logits"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ref_out["scores"], cur_out["scores"], atol=1e-6, rtol=1e-6)
    assert torch.equal(ref_out["prediction"], cur_out["prediction"])

    ref_model.train()
    cur_model.train()
    opt_ref = torch.optim.AdamW(ref_model.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_cur = torch.optim.AdamW(cur_model.parameters(), lr=1e-3, weight_decay=1e-4)

    loss_ref = ref_mod.classification_loss(ref_model(**batch), labels, head)
    loss_ref.backward()
    opt_ref.step()

    loss_cur = mf_model.classification_loss(cur_model(**batch), labels, head)
    loss_cur.backward()
    opt_cur.step()

    torch.testing.assert_close(loss_ref, loss_cur, atol=1e-6, rtol=1e-6)
    for k, v in ref_model.state_dict().items():
        torch.testing.assert_close(v, cur_model.state_dict()[k], atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 4. All 8 joint conditions with active aux presets (delta_charge_film, film, concat)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("preset", ["delta_charge_film", "aux_only_concat", "aux_only_film"])
@pytest.mark.parametrize("window_mode", ["none", "mean", "pair_mean", "esim"])
@pytest.mark.parametrize("head", ["parallel", "multiclass"])
def test_aux_features_genuinely_enter_model_in_all_8_joint_conditions(preset: str, window_mode: str, head: str):
    cfg = ca.load_addon_config(preset)
    cfg.validate_condition_compatibility({"head": head, "pair_mode": "joint"})
    torch.manual_seed(7)
    model = mf_model.PairedGODecoder(
        input_dim=16, go_dim=10, width=16, heads=2, dropout=0.0,
        head=head, pair_mode="joint", window_mode=window_mode,
    )
    model.addon_kit = ca.AddonKit(cfg, hidden_dim=16)

    with torch.no_grad():
        for p in model.addon_kit.aux_injector.parameters():
            p.add_(0.25)

    batch = {
        "wt": {"mut": torch.randn(4, 16), "global": torch.randn(4, 16)},
        "var": {"mut": torch.randn(4, 16), "global": torch.randn(4, 16)},
        "go": torch.randn(4, 10),
        "aux": torch.randn(4, cfg.aux_dim),
    }
    if window_mode == "mean":
        batch["wt"]["window"] = torch.randn(4, 16)
        batch["var"]["window"] = torch.randn(4, 16)
    elif window_mode in ("pair_mean", "esim"):
        batch["wt_window"] = torch.randn(4, 7, 16)
        batch["var_window"] = torch.randn(4, 7, 16)
        batch["wt_mask"] = torch.ones(4, 7, dtype=torch.bool)
        batch["var_mask"] = torch.ones(4, 7, dtype=torch.bool)

    model.eval()
    with torch.no_grad():
        out_a = model(**batch)["logits"].clone()
        batch_b = {**batch, "aux": batch["aux"] * -3.0 + 2.0}
        out_b = model(**batch_b)["logits"].clone()
    assert not torch.allclose(out_a, out_b), f"aux had zero effect for {preset}/{window_mode}/{head}"

    model.train()
    out = model(**batch)
    loss = mf_model.classification_loss(out, torch.tensor([0, 1, 2, 0]), head)
    loss.backward()
    grad_norm = sum(
        float(p.grad.abs().sum()) for p in model.addon_kit.aux_injector.parameters() if p.grad is not None
    )
    assert grad_norm > 0.0, f"aux_injector received zero gradient for {preset}/{window_mode}/{head}"


# ---------------------------------------------------------------------------
# 5. End-to-End contvar_mf.train.fit, --resume determinism & verify_run.py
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


def test_aux_resume_determinism(tmp_path: Path):
    df = _attach_feature_keys(_synthetic_frame(18, real_keys=True))
    store = _TinyStore(18, df["matched_go_id"].tolist())
    store.allow_combinatorial = False
    df["is_combinatorial"] = False

    cfg = ca.load_addon_config("delta_charge_film")
    aux_store = ca.AuxFeatureStore(cfg)
    aux_tr = aux_store.fit_transform_train(df)
    aux_va = aux_store.transform(df)
    datasets = {
        "train": mf_data.PairDataset(None, store, "none", frame=df, aux_array=aux_tr),
        "val": mf_data.PairDataset(None, store, "none", frame=df, aux_array=aux_va),
    }
    condition = dict(number=1, name="resume_test", cohort="mean", family="hard",
                     window_mode="none", head="multiclass", pair_mode="joint")
    settings_2ep = dict(seed=42, epochs=2, patience=5, batch_size=6, lr=5e-3,
                        weight_decay=1e-4, width=16, attention_heads=2, dropout=0.0,
                        gradient_clip=5.0, class_balancing=False, reverse_penalty=False)

    dir_full = tmp_path / "full_2ep"
    mf_train.fit(
        condition, datasets, torch.device("cpu"), dir_full, settings_2ep, {},
        addon_config=cfg, aux_store_state=aux_store.state_dict(),
    )

    dir_res = tmp_path / "resumed_2ep"
    orig_save = mf_train.atomic_torch_save

    class _StopAfterEpoch1(RuntimeError):
        pass

    def _interrupt_after_last_pt(obj, path):
        orig_save(obj, path)
        if Path(path).name == "last.pt" and obj.get("epoch") == 1:
            raise _StopAfterEpoch1("simulated interruption after epoch 1")

    mf_train.atomic_torch_save = _interrupt_after_last_pt
    try:
        with pytest.raises(_StopAfterEpoch1):
            mf_train.fit(
                condition, datasets, torch.device("cpu"), dir_res, settings_2ep, {},
                addon_config=cfg, aux_store_state=aux_store.state_dict(),
            )
    finally:
        mf_train.atomic_torch_save = orig_save

    mf_train.fit(
        condition, datasets, torch.device("cpu"), dir_res, settings_2ep, {},
        resume=True, addon_config=cfg, aux_store_state=aux_store.state_dict(),
    )
    hist_full = json.loads((dir_full / "history.json").read_text(encoding="utf-8"))
    hist_res = json.loads((dir_res / "history.json").read_text(encoding="utf-8"))
    assert len(hist_full) == len(hist_res) == 2
    assert hist_full[1]["train_loss"] == pytest.approx(hist_res[1]["train_loss"], rel=1e-5, abs=1e-5)
    assert hist_full[1]["validation"]["macro_f1"] == pytest.approx(hist_res[1]["validation"]["macro_f1"], rel=1e-5, abs=1e-5)


def test_end_to_end_fit_verify_run_and_report_preset_label(tmp_path: Path, monkeypatch):
    df = _attach_feature_keys(_synthetic_frame(18, real_keys=True))
    store = _TinyStore(18, df["matched_go_id"].tolist())
    cfg = ca.load_addon_config("delta_charge_film")
    aux_store = ca.AuxFeatureStore(cfg)
    aux_tr = aux_store.fit_transform_train(df)
    aux_va = aux_store.transform(df)

    datasets = {
        "train": mf_data.PairDataset(None, store, "pair_mean", frame=df, aux_array=aux_tr),
        "val": mf_data.PairDataset(None, store, "pair_mean", frame=df, aux_array=aux_va),
        "test": mf_data.PairDataset(None, store, "pair_mean", frame=df, aux_array=aux_va),
    }

    prepared_dir = tmp_path / "prepared"
    (prepared_dir / "v5").mkdir(parents=True)
    for split in ("train", "val", "test"):
        df.to_csv(prepared_dir / "v5" / f"hard_{split}.tsv", sep="\t", index=False)
    manifest_dict = {
        "format": mf_verify.V5_FORMAT,
        "source_data": str(tmp_path),
        "source_feature_sha256": {},
        "common_test": {"hard": {"rows": len(df)}},
        "tables": {},
    }
    manifest_path = prepared_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_dict), encoding="utf-8")

    results_dir = tmp_path / "results_addon"
    results_dir.mkdir(parents=True)
    condition = dict(number=1, name="mean/hard/pair_mean_multiclass_joint",
                     cohort="mean", family="hard", window_mode="pair_mean",
                     head="multiclass", pair_mode="joint")
    settings = dict(seed=42, epochs=2, patience=2, batch_size=6, lr=1e-3,
                    weight_decay=1e-4, width=16, attention_heads=2, dropout=0.1,
                    gradient_clip=5.0, class_balancing=False, reverse_penalty=False)
    provenance = {
        "offline_runner_sha256": mf_verify.sha256_file(mf_verify.WORKSPACE / "offline_run.py"),
        "source_code_sha256": {},
        "addons_code_sha256": cfg.addon_code_hashes(),
        "addons_assets_sha256": cfg.asset_hashes(),
    }
    plan = {
        "device": "cpu",
        "settings": settings,
        "conditions": [condition],
        "provenance": provenance,
        "addons": {
            "preset_name": cfg.raw.get("preset_name", "custom"),
            "fingerprint": cfg.fingerprint(),
            "active_aux_features": cfg.active_aux_features(),
            "active_aux_groups": cfg.active_aux_groups(),
            "pure_aux_only": cfg.is_pure_aux_only(),
            "config": cfg.to_dict(),
        },
    }
    (results_dir / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    (results_dir / "resolved_addons_config.yaml").write_text(cfg.to_yaml(), encoding="utf-8")

    run_dir = results_dir / condition["name"]
    fit_res = mf_train.fit(
        condition, datasets, torch.device("cpu"), run_dir, settings, provenance,
        addon_config=cfg, aux_store_state=aux_store.state_dict(), total_runs=1,
    )
    assert (run_dir / "resolved_addons_config.yaml").is_file()
    assert (run_dir / "val_predictions.tsv").is_file()

    (results_dir / "selection_before_test.json").write_text(
        json.dumps({
            "seed": 42,
            "best_by_validation": {"mean/hard": condition["name"]},
            "checkpoints": {
                condition["name"]: {"checkpoint_sha256": mf_verify.sha256_file(run_dir / "best.pt")}
            },
        }),
        encoding="utf-8",
    )

    loaded, _ = mf_model.load_decoder(run_dir / "best.pt", "cpu")
    test_loader = torch.utils.data.DataLoader(datasets["test"], batch_size=6, shuffle=False)
    test_metrics, test_pred = mf_train.evaluate(loaded, test_loader, torch.device("cpu"))
    mf_train.write_predictions(test_pred, run_dir / "test_predictions.tsv", store)

    summary = {
        "seed": 42,
        "distinct_training_runs": 1,
        "historical_results_used": False,
        "test_used_for_selection": False,
        "preparation_manifest": str(manifest_path),
        "plan": plan,
        "models": {condition["name"]: {**fit_res, "test": test_metrics}},
        "best_by_validation": {"mean/hard": condition["name"]},
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (results_dir / "baselines.json").write_text(json.dumps({}), encoding="utf-8")
    pd.DataFrame([{
        "encoder": "mean",
        "family": "hard",
        "window_mode": "pair_mean",
        "head": "multiclass",
        "pair_mode": "joint",
        "test_macro_f1": test_metrics["macro_f1"],
        "combinatorial_rows": test_metrics.get("combinatorial", {}).get("n", 0),
    }]).to_csv(results_dir / "all_runs.csv", index=False)
    pd.DataFrame(columns=["family", "window_mode", "head", "pair_mode", "delta_macro_f1"]).to_csv(
        results_dir / "common_scope_comparisons.csv", index=False
    )

    monkeypatch.setattr(mf_verify, "verify_preparation", lambda p: manifest_dict)
    monkeypatch.setattr(mf_verify, "V5Bundle", lambda p: SimpleNamespace(hashes=lambda: {}))
    monkeypatch.setattr(mf_verify, "V5FeatureStore", lambda prep, bnd, cohort: store)
    monkeypatch.setattr(
        sys, "argv",
        ["verify_run", "--prepared", str(prepared_dir), "--results", str(results_dir), "--v5-bundle", str(tmp_path)],
    )
    mf_verify.main()
    qa = json.loads((results_dir / "final_qa.json").read_text(encoding="utf-8"))
    assert qa["passed"] is True
    assert qa["expected_runs"] == 1
    assert qa["has_addons"] is True
    assert qa["checkpoint_first_batch_readbacks"] == [condition["name"]]

    # Corrupt test_predictions.tsv -> verify_run MUST detect score mismatch and fail!
    bad_pred = pd.read_csv(run_dir / "test_predictions.tsv", sep="\t")
    bad_pred["score_lof"] = bad_pred["score_lof"] + 0.5
    bad_pred.to_csv(run_dir / "test_predictions.tsv", sep="\t", index=False)
    with pytest.raises(AssertionError):
        mf_verify.main()
