import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common_io as io
import run_experiment as exp


EXPECTED_ARMS = (
    "multiclass_joint",
    "parallel_joint",
    "multiclass_joint_pair_mean",
    "parallel_joint_pair_mean",
    "multiclass_joint_esim",
    "parallel_joint_esim",
)


def test_joint_matrix_arms_and_reuse_configuration():
    from run_stage_matrix import ARMS, DEFAULT_STAGES, validate_reuse_configuration

    assert ARMS == EXPECTED_ARMS
    assert DEFAULT_STAGES == ("esm_raw", "phase0", "phase1")
    assert tuple(exp.ATTENTION_ARMS) == EXPECTED_ARMS
    for arm, (head, pair_mode, window_mode) in exp.ATTENTION_ARMS.items():
        assert head in ("multiclass", "parallel")
        assert pair_mode == "joint"
        assert window_mode in ("mean", "pair_mean", "esim")

    previous = {
        "family": "hard",
        "models": ["multiclass_joint", "parallel_joint"],
        "stages": list(io.ENCODER_STAGES),
        "seeds": [42],
        "epochs": 20,
        "train_sampling": "shuffle",
        "wandb_mode": "local",
        "hard_rows_sha256": "h1",
        "encoder_checkpoints": {"esm_raw": "c0", "phase0": "c1", "phase1": "c2", "phase1_lora": "c3"},
    }
    current = {
        "family": "both",
        "families": ["easy", "hard"],
        "models": list(ARMS),
        "stages": list(io.ENCODER_STAGES),
        "seeds": [42],
        "epochs": 20,
        "train_sampling": "shuffle",
        "wandb_mode": "online",
        "easy_rows_sha256": "e1",
        "hard_rows_sha256": "h1",
        "encoder_checkpoints": {"esm_raw": "c0", "phase0": "c1", "phase1": "c2", "phase1_lora": "c3"},
    }
    validate_reuse_configuration(previous, current)
    with pytest.raises(ValueError, match="epochs"):
        validate_reuse_configuration(previous, {**current, "epochs": 30})
    with pytest.raises(ValueError, match="train_sampling"):
        validate_reuse_configuration(previous, {**current, "train_sampling": "class_balanced"})
    with pytest.raises(ValueError, match="hard_rows_sha256"):
        validate_reuse_configuration(previous, {**current, "hard_rows_sha256": "h2"})
    with pytest.raises(ValueError, match="encoder_checkpoints.phase1_lora"):
        validate_reuse_configuration(
            previous,
            {**current, "encoder_checkpoints": {**current["encoder_checkpoints"], "phase1_lora": "different"}},
        )


def test_matrix_reuse_skips_partial_fit_and_checks_encoder(tmp_path):
    from run_stage_matrix import reuse_fit

    old = tmp_path / "previous"
    stage, family, arm, seed = "esm_raw", "hard", "parallel_joint", 42
    relative = Path(family) / arm / f"s{seed}"
    fit = old / stage / relative
    fit.mkdir(parents=True)
    (fit / "decoder.pt").write_bytes(b"checkpoint")
    target = tmp_path / "next" / stage
    assert reuse_fit(old, target, stage, family, arm, seed, "digest") is None
    assert not target.exists()

    result = {"family": family, "model": arm, "seed": seed}
    io.write_json(fit / "result.json", result)
    io.write_json(old / stage / "comparison.json", {"cache_manifest_sha256": "digest"})
    for split in io.SPLITS:
        (fit / f"{split}_predictions.tsv").write_text("sample_id\tprediction\n")
    with pytest.raises(ValueError, match="Different encoder cache"):
        reuse_fit(old, target, stage, family, arm, seed, "different")
    assert reuse_fit(old, target, stage, "easy", arm, seed, "digest") is None
    assert reuse_fit(old, target, stage, family, arm, seed, "digest") == result
    assert (target / relative / "decoder.pt").read_bytes() == b"checkpoint"
    assert (fit / "decoder.pt").exists()


@pytest.fixture
def cache(tmp_path):
    rng = np.random.default_rng(42)
    folder = tmp_path / "cache"
    folder.mkdir()
    frames = {}
    for family in ("easy", "hard"):
        rows = []
        for split in io.SPLITS:
            for label_idx, label in enumerate(io.LABELS):
                key = f"{family}_{split}_{label_idx}"
                row = {"sample_id": key, "split": split, "family": family, "label": label,
                       "label_idx": label_idx, "matched_go_id": "GO:0000001", "protein_id": key,
                       "mutations": "A1V", "n_mutations": 1}
                for scale in io.SCALES:
                    for side in io.SIDES:
                        row[f"{side}_{scale}_key"] = side + "_" + key
                rows.append(row)
        frame = pd.DataFrame(rows)
        frame.to_csv(folder / f"{family}.tsv", sep="\t", index=False)
        frames[family] = frame
    all_rows = pd.concat(frames.values(), ignore_index=True)
    with h5py.File(folder / "features.h5", "w") as handle:
        window_keys = None
        for scale in io.SCALES:
            keys = sorted({key for side in io.SIDES for key in all_rows[f"{side}_{scale}_key"]})
            handle.create_dataset(f"{scale}/keys", data=np.asarray(keys, dtype=object), dtype=h5py.string_dtype("utf-8"))
            handle.create_dataset(f"{scale}/backbone", data=rng.normal(size=(len(keys), 8)).astype("f4"))
            if scale == "window":
                window_keys = keys
        handle.create_dataset("go/keys", data=np.asarray(["GO:0000001"], dtype=object), dtype=h5py.string_dtype("utf-8"))
        handle.create_dataset("go/vectors", data=rng.normal(size=(1, 200)).astype("f4"))
        handle.attrs.update(format=io.CACHE_FORMAT, complete=True)
    files = {p.name: io.sha256(p) for p in folder.iterdir()}
    io.write_json(folder / "manifest.json", {"format": io.CACHE_FORMAT, "cache_files": files,
                                             "families": ["easy", "hard"], "checkpoint_sha256": "a" * 64})
    with h5py.File(folder / "window_tokens.h5", "w") as handle:
        group = handle.create_group("window")
        group.create_dataset("keys", data=np.asarray(window_keys, dtype=object), dtype=h5py.string_dtype("utf-8"))
        masks = np.ones((len(window_keys), 7), dtype=bool)
        masks[::3, 0] = False
        masks[1::3, 6] = False
        tokens = rng.normal(size=(len(window_keys), 7, 8)).astype("f2")
        tokens = np.where(masks[:, :, None], tokens, 0.0).astype("f2")
        group.create_dataset("tokens", data=tokens)
        group.create_dataset("mask", data=masks)
        handle.attrs.update(complete=True, window_size=7, center_index=3)
    return folder


def test_existing_attention_equations_and_packed_input_mapping():
    torch.manual_seed(42)
    model = exp.AttentionFromConcat(8, width=8, heads=2, dropout=0.).eval()
    x = torch.randn(4, 6 * 8 + 200)
    pieces = x.split([8] * 6 + [200], -1)
    wt, var = dict(zip(io.SCALES, pieces[:3])), dict(zip(io.SCALES, pieces[3:6]))
    with torch.no_grad():
        actual = model(x)
        expected = model.decoder(wt, var, pieces[6])["logits"]
    torch.testing.assert_close(actual, expected)
    assert actual.shape == (4, 3)
    assert model.decoder.spec["head"] == "multiclass"
    assert model.decoder.spec["pair_mode"] == "joint"
    assert model.decoder.spec["window_mode"] == "mean"
    assert model.decoder.scales == ("mut", "global", "window")
    with pytest.raises(ValueError, match="packed"):
        model(torch.zeros(4, 200))


@pytest.mark.parametrize("arm", exp.ATTENTION_ARMS)
def test_stage_matrix_decisions_and_scores_match_decoder(cache, arm):
    args = exp.parser().parse_args(["run", "--width", "8", "--attention_heads", "2"])
    use_tokens = exp.needs_window_tokens(arm)
    store = io.FeatureStore(cache, "backbone", load_window_tokens=use_tokens)
    frame = pd.read_csv(cache / "hard.tsv", sep="\t")
    indices = store.indices(frame)
    rows = torch.arange(len(frame))
    labels = torch.tensor(frame.label_idx.to_numpy())
    model = exp.build_model(arm, 8, 200, args).eval()
    extra = exp._batch_forward_kwargs(store, indices, rows, "cpu", use_tokens)
    out = model.full_output(store.batch(indices, rows), **extra)
    head, mode, window_mode = exp.ATTENTION_ARMS[arm]
    assert model.decoder.spec["pair_mode"] == mode == "joint"
    assert model.decoder.spec["head"] == head
    assert model.decoder.spec["window_mode"] == window_mode
    method = exp.evaluate_parallel if head == "parallel" else exp.evaluate_multiclass
    metrics, scores = method(model, store, indices, labels, rows, 3, "cpu", use_tokens)
    np.testing.assert_allclose(scores, out["scores"].detach().numpy(), atol=1e-6)
    np.testing.assert_array_equal(scores.argmax(1), out["prediction"].numpy())
    assert ("bce" in metrics) == (head == "parallel")
    assert ("nll" in metrics) == (head == "multiclass")


def test_local_window_token_models_train_and_roundtrip(cache):
    args = exp.parser().parse_args([
        "run", "--cache_dir", str(cache), "--family", "both",
        "--models", "multiclass_joint_pair_mean", "parallel_joint_pair_mean",
        "multiclass_joint_esim", "parallel_joint_esim",
        "--device", "cpu", "--epochs", "2", "--patience", "2", "--batch_size", "3",
        "--width", "8", "--attention_heads", "2", "--hidden_dims", "8", "--cpu_threads", "1",
        "--smoke_rows_per_split", "3", "--wandb_mode", "disabled",
        "--out_dir", str(cache.parent / "local_win_runs"),
    ])
    report = exp.run(args)
    assert len(report["results"]) == 8  # 2 families x 4 token-window models
    root = next((cache.parent / "local_win_runs").glob("attention_vs_mlp_*"))
    store = io.FeatureStore(cache, "backbone", load_window_tokens=True)
    for family in ("easy", "hard"):
        frame = pd.read_csv(cache / f"{family}.tsv", sep="\t")
        indices = store.indices(frame)
        test_rows = torch.tensor(np.flatnonzero(frame.split.eq("test")))
        extra = exp._batch_forward_kwargs(store, indices, test_rows, "cpu", True)
        for kind in ("multiclass_joint_pair_mean", "parallel_joint_pair_mean", "multiclass_joint_esim", "parallel_joint_esim"):
            model, ckpt = exp.load_decoder(root / f"{family}/{kind}/s42/decoder.pt")
            head, pair_mode, window_mode = exp.ATTENTION_ARMS[kind]
            assert (ckpt["head"], ckpt["pair_mode"], ckpt["window_mode"]) == (head, pair_mode, window_mode)
            pred = pd.read_csv(root / f"{family}/{kind}/s42/test_predictions.tsv", sep="\t")
            with torch.no_grad():
                out = model.full_output(store.batch(indices, test_rows), **extra)["scores"].numpy()
            cols = [f"{'score_' if head == 'parallel' else 'p_'}{lbl.lower()}" for lbl in io.LABELS]
            np.testing.assert_allclose(out, pred[cols].to_numpy(), atol=1e-6)


def test_prepare_window_tokens_cache_preserves_base_manifest(cache, tmp_path):
    (cache / "window_tokens.h5").unlink()
    manifest_before = io.sha256(cache / "manifest.json")
    features_before = io.sha256(cache / "features.h5")

    package = tmp_path / "pkg"
    emb_dir = package / "embeddings_v5_win7_mean"
    emb_dir.mkdir(parents=True)
    rng = np.random.default_rng(7)
    with h5py.File(cache / "features.h5", "r") as feat:
        keys = list(feat["window/keys"].asstr()[:])
    with h5py.File(emb_dir / io.FILES["window"], "w") as src:
        src.attrs.update(
            complete=True,
            max_seq_len=1022,
            representation_protocol="contvar-fixed-first1022-v1",
            encoder_mode="mean",
            window_len=7,
            center_index=3,
            checkpoint_sha256="a" * 64,
        )
        mask_grp = src.create_group("mask")
        for key in keys:
            mask = np.array([False, True, True, True, True, True, True], dtype=bool)
            arr = rng.normal(size=(7, 8)).astype("f2")
            arr[~mask] = 99.0  # should be zeroed by read_window_tokens
            src.create_dataset(key, data=arr)
            mask_grp.create_dataset(key, data=mask)

    meta = exp.prepare_window_tokens_cache(cache, package)
    assert meta["n_keys"] == len(keys)
    assert io.sha256(cache / "manifest.json") == manifest_before
    assert io.sha256(cache / "features.h5") == features_before
    # Reusing should succeed cleanly
    assert exp.prepare_window_tokens_cache(cache, package) == meta
    store = io.FeatureStore(cache, "backbone", load_window_tokens=True)
    assert store.window_tokens.shape == (len(keys), 7, 8)
    assert torch.all(store.window_tokens[:, 0, :] == 0.0)


def test_render_scores_writes_easy_and_hard_heatmaps(tmp_path):
    from run_stage_matrix import ARMS, FAMILIES, STAGES, render_scores

    rows = []
    for i, stage in enumerate(STAGES):
        for j, fam in enumerate(FAMILIES):
            for k, arm in enumerate(ARMS):
                rows.append({"encoder": stage, "family": fam, "decoder": arm, "seed": 42,
                             "test_macro_f1": 0.4 + 0.05 * i + 0.02 * j + 0.01 * k})
    generated = render_scores(pd.DataFrame(rows), tmp_path, stages=STAGES, arms=ARMS, families=FAMILIES, seeds=(42,))
    assert len(generated) == 2
    assert (tmp_path / "scores.csv").is_file()
    for fam in FAMILIES:
        csv_path = tmp_path / f"{fam}_test_macro_f1.csv"
        png_path = tmp_path / f"{fam}_test_macro_f1.png"
        assert csv_path.is_file() and png_path.is_file()
        mat = pd.read_csv(csv_path, index_col=0)
        assert list(mat.index) == list(STAGES)
        assert list(mat.columns) == list(ARMS)


def test_import_only_change_in_vendored_model():
    root = Path(exp.__file__).parent
    provenance = json.loads((root / "vendor/source_provenance.json").read_text())
    assert io.sha256(root / "vendor/paired_go_model.py") == provenance["model_copy_sha256"]
    original = root.parent / provenance["model_source"]
    if original.exists():
        assert io.sha256(original) == provenance["model_original_sha256"]
        expected = original.read_text().replace('from .util import LABELS', 'LABELS = ("LOF", "GOF", "NEUTRAL")')
        assert (root / "vendor/paired_go_model.py").read_text() == expected


def test_masked_multisite_pooling_retains_training_semantics():
    x = np.zeros((2, 7, 8), dtype="f4")
    m = np.ones((2, 7), dtype=bool)
    m[0, :3] = False
    x[0, 3:] = 10
    x[1] = 2
    np.testing.assert_allclose(io.pool_window(x, m), np.full(8, 6.))


def test_paired_training_and_saved_model_roundtrip(cache):
    args = exp.parser().parse_args(["run", "--cache_dir", str(cache), "--family", "hard", "--device", "cpu",
                                   "--epochs", "2", "--patience", "2", "--batch_size", "3", "--width", "8",
                                   "--attention_heads", "2", "--hidden_dims", "8", "--cpu_threads", "1",
                                   "--smoke_rows_per_split", "3", "--wandb_mode", "disabled",
                                   "--out_dir", str(cache.parent / "runs")])
    report = exp.run(args)
    assert len(report["results"]) == 2 and report["technical_smoke"]
    assert report["used_rows"]["hard"] == {"train": 3, "val": 3, "test": 3}
    assert len(report["paired_differences"]) == 3
    root = next((cache.parent / "runs").glob("attention_vs_mlp_*"))
    frame = pd.read_csv(cache / "hard.tsv", sep="\t")
    store = io.FeatureStore(cache, "backbone")
    indices = store.indices(frame)
    test_rows = torch.tensor(np.flatnonzero(frame.split.eq("test")))
    ids = []
    for kind in ("mlp", "attention"):
        model, checkpoint = exp.load_decoder(root / f"hard/{kind}/s42/decoder.pt")
        assert checkpoint["encoder_frozen"] and not checkpoint["test_used_for_selection"]
        pred = pd.read_csv(root / f"hard/{kind}/s42/test_predictions.tsv", sep="\t")
        ids.append(pred.sample_id.tolist())
        with torch.no_grad():
            probs = model(store.batch(indices, test_rows)).softmax(-1).numpy()
        np.testing.assert_allclose(probs, pred[["p_lof", "p_gof", "p_neutral"]].to_numpy(), atol=1e-6)
    assert ids[0] == ids[1]
    assert (root / "overview.png").is_file()
    assert (root / "attention_minus_mlp.csv").is_file()


def test_damaged_cache_rejected(cache):
    with (cache / "hard.tsv").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="Damaged"):
        exp.verify_cache(cache)


def test_stage_export_cannot_be_reused_as_a_different_encoder(tmp_path):
    config = dict(stage="phase1_lora", protocol=io.STAGE_PROTOCOL, global_pooling="mean",
                  max_seq_len=1022, window_k=3, checkpoint_sha256="a" * 64, cohort_sha256="b" * 64)
    metadata = tmp_path / "metadata"
    validation = metadata / "stage_validation.json"
    io.write_json(validation, dict(status="PASS", protocol=io.STAGE_PROTOCOL, encoder_stage=config["stage"], config=config))
    io.write_json(metadata / "package_manifest.json", dict(protocol=io.STAGE_PROTOCOL, encoder_stage=config["stage"],
                  global_pooling="mean", cohort_sha256=config["cohort_sha256"],
                  files={"metadata/stage_validation.json": {"sha256": io.sha256(validation)}}))
    verified, _ = exp.stage_inputs(tmp_path, "phase1_lora")
    with pytest.raises(ValueError, match="requested stage"):
        exp.stage_inputs(tmp_path, "phase1")
    with h5py.File(tmp_path / "tiny.h5", "w") as f:
        handles = {scale: f.create_group(scale) for scale in io.SCALES}
        for group in handles.values():
            group.attrs.update(complete=True, representation_protocol=io.STAGE_PROTOCOL, max_seq_len=1022,
                               encoder_stage="phase1_lora", global_pooling="mean", center_long_sequences=False,
                               checkpoint_sha256=config["checkpoint_sha256"], config_json=json.dumps(config))
        handles["window"].attrs.update(window_len=7, center_index=3)
        assert io.validate_h5(handles, stage_config=verified) == config["checkpoint_sha256"]
        handles["mut"].attrs["encoder_stage"] = "phase1"
        with pytest.raises(ValueError, match="conflicts"):
            io.validate_h5(handles, stage_config=verified)


def test_balanced_sampler_is_reproducible_and_train_only():
    labels = torch.tensor([99] * 100 + [0] * 9000 + [1] * 1000 + [2] * 1000)
    rows = torch.arange(100, len(labels))
    def draw(seed):
        return torch.cat(list(exp.training_batches(rows, labels, 128, torch.Generator().manual_seed(seed), "class_balanced")))
    first = draw(42)
    assert torch.equal(first, draw(42)) and len(first) == len(rows)
    assert first.min() >= 100 and first.max() < len(labels)
    counts = torch.bincount(labels[first], minlength=3).float() / len(first)
    assert (counts - 1 / 3).abs().max() < .03
    assert first.unique().numel() < len(first)


def test_default_shuffle_exactly_retains_old_sampling_order():
    rows = torch.arange(17)
    labels = rows % 3
    before = torch.cat(list(io.batches(rows, 5, torch.Generator().manual_seed(42))))
    after = torch.cat(list(exp.training_batches(rows, labels, 5, torch.Generator().manual_seed(42), "shuffle")))
    assert torch.equal(before, after)
    assert torch.equal(rows, torch.arange(17))


def test_weighted_single_fit_keeps_eval_rows_and_checkpoint(cache):
    args = exp.parser().parse_args(["run", "--cache_dir", str(cache), "--family", "hard", "--models", "attention", "--seeds", "42",
        "--device", "cpu", "--epochs", "2", "--patience", "2", "--batch_size", "3", "--width", "8", "--attention_heads", "2",
        "--hidden_dims", "8", "--cpu_threads", "1", "--smoke_rows_per_split", "3", "--wandb_mode", "disabled",
        "--out_dir", str(cache.parent / "weighted_runs"), "--train_sampling", "class_balanced"])
    original_hash = io.sha256(cache / "hard.tsv")
    report = exp.run(args)
    assert len(report["results"]) == 1
    result = report["results"][0]
    assert result["train_sampling"] == "class_balanced" and result["class_weighted_loss"] is False
    for row in result["history"]:
        assert sum(row[f"sampled_{label.lower()}_n"] for label in io.LABELS) == 3
    root = next((cache.parent / "weighted_runs").glob("attention_vs_mlp_*"))
    _, c = exp.load_decoder(root / "hard/attention/s42/decoder.pt")
    assert c["train_sampling"] == "class_balanced" and c["class_weighted_loss"] is False
    assert io.sha256(cache / "hard.tsv") == original_hash
    for split in ("val", "test"):
        pred = pd.read_csv(root / f"hard/attention/s42/{split}_predictions.tsv", sep="\t")
        assert len(pred) == 3 and pred.sample_id.is_unique
