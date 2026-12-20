"""Matched First1022 MF comparison: existing GO-attention decoder vs concat MLP."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import time

import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import common_io as io
from vendor.paired_go_model import PairedGODecoder, classification_loss

ROOT = Path(__file__).resolve().parent
FORMAT = "contvar-first1022-attention-vs-mlp-v1"
OVERVIEW = "00_Attention_vs_MLP_First1022"
SECTIONS = {"mlp": "01_Concat_MLP", "attention": "02_GO_Attention"}
ATTENTION_ARMS = {
    "multiclass_joint": ("multiclass", "joint", "mean"),
    "parallel_joint": ("parallel", "joint", "mean"),
    "multiclass_joint_pair_mean": ("multiclass", "joint", "pair_mean"),
    "parallel_joint_pair_mean": ("parallel", "joint", "pair_mean"),
    "multiclass_joint_esim": ("multiclass", "joint", "esim"),
    "parallel_joint_esim": ("parallel", "joint", "esim"),
}


def needs_window_tokens(kind):
    return kind in ATTENTION_ARMS and ATTENTION_ARMS[kind][2] in ("pair_mean", "esim")


def stage_inputs(package, expected_stage):
    manifest_path = package / "metadata/package_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    if manifest.get("protocol") != io.STAGE_PROTOCOL:
        if expected_stage:
            raise ValueError(f"Expected a finished {expected_stage} export with {manifest_path}")
        return None, {}
    files = manifest["files"]
    validation_path = "metadata/stage_validation.json"
    if io.sha256(package / validation_path) != files[validation_path]["sha256"]:
        raise ValueError("Encoder stage validation file differs from the export manifest")
    validation = json.loads((package / validation_path).read_text())
    config = validation["config"]
    stage = manifest["encoder_stage"]
    if (stage not in io.ENCODER_STAGES or (expected_stage and stage != expected_stage)
            or validation.get("status") != "PASS" or validation.get("protocol") != io.STAGE_PROTOCOL
            or validation.get("encoder_stage") != stage or config.get("stage") != stage
            or config.get("protocol") != io.STAGE_PROTOCOL or config.get("cohort_sha256") != manifest["cohort_sha256"]
            or config.get("max_seq_len") != 1022 or config.get("window_k") != 3
            or config.get("global_pooling") != "mean" or manifest.get("global_pooling") != "mean"):
        raise ValueError(f"Incompatible encoder export: recorded stage={stage}, requested stage={expected_stage}")
    return config, files


def prepare_cache(args):
    """Backbone-only local cache; no ESM/head checkpoint is required."""
    destination = Path(args.cache_dir).expanduser().resolve()
    package = Path(args.package_dir).expanduser().resolve()
    stage_config, export_files = stage_inputs(package, args.expected_stage)
    tables, audit = io.select_tables(package, args.namespaces, ("easy", "hard"))
    source_paths = [package/"embeddings_v5_win7_mean"/io.FILES[s] for s in io.SCALES]
    source_paths += [package/"go_terms_embeddings_anc2vec.npz"]
    source_paths += [package/"prepared_v5_combinatorials"/f"{family}_{split}.tsv"
                     for family in tables for split in io.SPLITS]
    hashes = {str(path): io.sha256(path) for path in source_paths}
    if stage_config:
        for path in source_paths:
            entry = export_files[str(path.relative_to(package))]
            if hashes[str(path)] != entry["sha256"] or path.stat().st_size != entry["bytes"]:
                raise ValueError(f"Input differs from the encoder export manifest: {path}")
    if destination.exists():
        old = verify_cache(destination)
        if old.get("source_files") != hashes or old.get("namespace_sha256") != io.sha256(args.namespaces):
            raise ValueError("Existing cache uses different inputs/ontology; choose a NEW --cache_dir")
        if stage_config and (old.get("encoder_stage") != stage_config["stage"]
                             or old.get("checkpoint_sha256") != stage_config["checkpoint_sha256"]):
            raise ValueError("Existing cache records a different encoder stage or checkpoint")
        print(f"[CACHE REUSED] {destination}", flush=True)
        return old
    keys, counts = io.required_keys(tables)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=destination.name+".building.", dir=destination.parent))
    with ExitStack() as stack:
        sources = {scale: stack.enter_context(h5py.File(package/"embeddings_v5_win7_mean"/io.FILES[scale], "r")) for scale in io.SCALES}
        checkpoint_sha = io.validate_h5(sources, stage_config=stage_config)
        in_dim = int(sources["global"][keys["global"][0]].shape[0])
        with h5py.File(staging/"features.h5", "w") as target:
            for scale in io.SCALES:
                group = target.create_group(scale)
                group.create_dataset("keys", data=np.asarray(keys[scale], dtype=object), dtype=h5py.string_dtype("utf-8"))
                vectors = group.create_dataset("backbone", shape=(len(keys[scale]), in_dim), dtype="f4")
                for start in range(0, len(keys[scale]), 1024):
                    selected = keys[scale][start:start+1024]
                    vectors[start:start+len(selected)] = np.stack([
                        io.read_vector(sources[scale], scale, key, counts[scale][key], in_dim) for key in selected])
                    print(f"[CACHE] {scale}: {start+len(selected):,}/{len(keys[scale]):,}", flush=True)
            go_ids = sorted({go for frame in tables.values() for go in frame.matched_go_id})
            target.create_dataset("go/keys", data=np.asarray(go_ids, dtype=object), dtype=h5py.string_dtype("utf-8"))
            target.create_dataset("go/vectors", data=io.load_go(package/"go_terms_embeddings_anc2vec.npz", go_ids))
            target.attrs.update(format=io.CACHE_FORMAT, complete=True, checkpoint_sha256=checkpoint_sha)
    for family, frame in tables.items():
        frame.to_csv(staging/f"{family}.tsv", sep="\t", index=False)
    manifest = {"format": io.CACHE_FORMAT, "created_utc": io.utc_now(), "package_dir": str(package),
                "families": list(tables), "checkpoint_sha256": checkpoint_sha, "input_dim": in_dim,
                "namespace_sha256": io.sha256(args.namespaces), "source_files": hashes,
                "audit": audit, "encoder_forward_or_training": False,
                "feature_protocol": "Identical raw global/site/local pooling and row selection to backbone/head experiment",
                "code_sha256": io.sha256(ROOT/"common_io.py")}
    if stage_config:
        manifest["encoder_stage"] = stage_config["stage"]
    manifest["cache_files"] = {path.name: io.sha256(path) for path in staging.iterdir() if path.is_file()}
    io.write_json(staging/"manifest.json", manifest)
    os.replace(staging, destination)
    print(f"[CACHE READY] {destination}; no ESM/head inference or training", flush=True)
    return manifest


def verify_cache(path):
    path = Path(path)
    manifest = json.loads((path/"manifest.json").read_text())
    if manifest.get("format") not in (io.CACHE_FORMAT, io.FORMAT):
        raise ValueError("Expected First1022 backbone cache or previous backbone/head cache")
    for name, digest in manifest["cache_files"].items():
        if io.sha256(path/name) != digest:
            raise ValueError(f"Damaged/modified cache: {name}")
    return manifest


def prepare_window_tokens_cache(cache_dir, package_dir, expected_stage=None):
    """Build or verify sibling window_tokens.h5 [N, 7, D] without modifying features.h5/manifest.json."""
    cache = Path(cache_dir).expanduser().resolve()
    package = Path(package_dir).expanduser().resolve()
    base_manifest = verify_cache(cache)
    stage_config, export_files = stage_inputs(package, expected_stage)
    window_src = package / "embeddings_v5_win7_mean" / io.FILES["window"]
    window_src_sha = io.sha256(window_src)
    if stage_config:
        entry = export_files[str(window_src.relative_to(package))]
        if window_src_sha != entry["sha256"] or window_src.stat().st_size != entry["bytes"]:
            raise ValueError(f"Window H5 differs from encoder export manifest: {window_src}")
    token_path = cache / "window_tokens.h5"
    meta_path = cache / "window_tokens_manifest.json"
    features_sha = base_manifest["cache_files"]["features.h5"]
    if token_path.is_file() and meta_path.is_file():
        old = json.loads(meta_path.read_text())
        if (old.get("features_h5_sha256") == features_sha
                and old.get("window_source_sha256") == window_src_sha
                and old.get("checkpoint_sha256") == base_manifest["checkpoint_sha256"]
                and io.sha256(token_path) == old.get("window_tokens_h5_sha256")):
            print(f"[WINDOW TOKENS CACHE REUSED] {token_path}", flush=True)
            return old
        raise ValueError(f"Existing window_tokens cache mismatches inputs/features: {token_path}")
    with h5py.File(cache / "features.h5", "r") as feat:
        keys = list(feat["window/keys"].asstr()[:])
        in_dim = int(feat["window/backbone"].shape[1])
    staging = token_path.with_name(token_path.name + ".tmp")
    with h5py.File(window_src, "r") as src:
        checkpoint_sha = io.validate_h5({"window": src}, expected_checkpoint=base_manifest["checkpoint_sha256"],
                                        stage_config=stage_config)
        with h5py.File(staging, "w") as dst:
            group = dst.create_group("window")
            group.create_dataset("keys", data=np.asarray(keys, dtype=object), dtype=h5py.string_dtype("utf-8"))
            tokens_ds = group.create_dataset("tokens", shape=(len(keys), 7, in_dim), dtype="f2")
            mask_ds = group.create_dataset("mask", shape=(len(keys), 7), dtype=bool)
            for start in range(0, len(keys), 1024):
                selected = keys[start:start+1024]
                pairs = [io.read_window_tokens(src, key, in_dim) for key in selected]
                tokens_ds[start:start+len(selected)] = np.stack([p[0] for p in pairs])
                mask_ds[start:start+len(selected)] = np.stack([p[1] for p in pairs])
                print(f"[WINDOW TOKENS] {start+len(selected):,}/{len(keys):,}", flush=True)
            dst.attrs.update(complete=True, window_size=7, center_index=3,
                             checkpoint_sha256=checkpoint_sha, features_h5_sha256=features_sha)
    os.replace(staging, token_path)
    meta = {"created_utc": io.utc_now(), "package_dir": str(package),
            "checkpoint_sha256": checkpoint_sha, "features_h5_sha256": features_sha,
            "window_source_sha256": window_src_sha, "window_tokens_h5_sha256": io.sha256(token_path),
            "n_keys": len(keys), "window_size": 7, "input_dim": in_dim}
    if stage_config:
        meta["encoder_stage"] = stage_config["stage"]
    io.write_json(meta_path, meta)
    print(f"[WINDOW TOKENS READY] {token_path}", flush=True)
    return meta


class AttentionFromConcat(nn.Module):
    """Joint local-context GO-conditioned decoder supporting mean, pair_mean, and esim windows.

    All models share identical train-only per-scale standardization. For mean mode,
    packed pooled vectors are passed directly; for pair_mean and esim, raw 7-token
    windows are standardized on valid positions with padding kept strictly at zero.
    """
    def __init__(self, protein_dim, go_dim=200, width=128, heads=4, dropout=.1, mean=None, std=None,
                 head="multiclass", pair_mode="joint", window_mode="mean"):
        super().__init__()
        self.protein_dim, self.go_dim = protein_dim, go_dim
        self.window_mode = window_mode
        total = 6*protein_dim+go_dim
        self.register_buffer("mean", torch.zeros(total) if mean is None else mean.clone())
        self.register_buffer("std", torch.ones(total) if std is None else std.clone())
        self.decoder = PairedGODecoder(input_dim=protein_dim, go_dim=go_dim, width=width, heads=heads,
                                      head=head, pair_mode=pair_mode, window_mode=window_mode, dropout=dropout)

    def full_output(self, x, wt_window=None, var_window=None, wt_mask=None, var_mask=None):
        if x.ndim != 2 or x.shape[1] != 6*self.protein_dim+self.go_dim:
            raise ValueError("Unexpected packed feature dimensions")
        pieces = ((x-self.mean)/self.std).split([self.protein_dim]*6+[self.go_dim], dim=-1)
        if self.window_mode == "mean":
            wt = dict(zip(io.SCALES, pieces[:3]))
            var = dict(zip(io.SCALES, pieces[3:6]))
            return self.decoder(wt, var, pieces[6])
        if wt_window is None or var_window is None or wt_mask is None or var_mask is None:
            raise ValueError(f"window_mode={self.window_mode!r} requires raw 7-token windows and masks")
        wt = {"global": pieces[0], "mut": pieces[1]}
        var = {"global": pieces[3], "mut": pieces[4]}
        w_mean = self.mean[2*self.protein_dim:3*self.protein_dim]
        w_std = self.std[2*self.protein_dim:3*self.protein_dim]
        wt_win = torch.where(wt_mask.unsqueeze(-1), (wt_window - w_mean) / w_std, torch.zeros_like(wt_window))
        var_win = torch.where(var_mask.unsqueeze(-1), (var_window - w_mean) / w_std, torch.zeros_like(var_window))
        return self.decoder(wt, var, pieces[6], wt_window=wt_win, var_window=var_win, wt_mask=wt_mask, var_mask=var_mask)

    def forward(self, x, wt_window=None, var_window=None, wt_mask=None, var_mask=None):
        return self.full_output(x, wt_window=wt_window, var_window=var_window, wt_mask=wt_mask, var_mask=var_mask)["logits"]


def build_model(kind, protein_dim, go_dim, args, mean=None, std=None):
    if kind == "attention" or kind in ATTENTION_ARMS:
        head, mode, window_mode = ATTENTION_ARMS.get(kind, ("multiclass", "joint", "mean"))
        return AttentionFromConcat(protein_dim, go_dim, args.width, args.attention_heads, args.dropout,
                                   mean, std, head=head, pair_mode=mode, window_mode=window_mode)
    if kind != "mlp":
        raise ValueError(f"Unknown model: {kind}")
    return io.ConcatMLP(6*protein_dim+go_dim, args.hidden_dims, args.dropout, mean, std)


def _batch_forward_kwargs(store, indices, rows, device, use_window_tokens):
    if not use_window_tokens:
        return {}
    wt_w, var_w, wt_m, var_m = store.window_batch(indices, rows)
    return dict(wt_window=wt_w.to(device), var_window=var_w.to(device),
                wt_mask=wt_m.to(device), var_mask=var_m.to(device))


def training_batches(rows, labels, batch_size, generator, sampling="shuffle"):
    """Sample TRAIN only, with len(rows) draws per epoch.

    Inverse class-frequency weights give 1/3 expected mass per class.
    Replacement permits repeats; realized counts need not be exactly equal.
    """
    if sampling == "shuffle":
        yield from io.batches(rows, batch_size, generator)
        return
    if sampling != "class_balanced":
        raise ValueError("Unknown train sampling mode")
    classes=labels[rows]
    counts=torch.bincount(classes,minlength=3)
    if not counts.gt(0).all():
        raise ValueError("Balanced training requires all three classes")
    weights=counts.double().reciprocal()[classes]
    sampler=torch.utils.data.WeightedRandomSampler(weights,num_samples=len(rows),replacement=True,generator=generator)
    sampled=rows[torch.tensor(list(sampler),dtype=torch.long)]
    yield from io.batches(sampled,batch_size)


def train_model(args, kind, store, frame, family, seed, root, device, run):
    io.seed_everything(seed)
    generator = torch.Generator().manual_seed(seed)
    indices = store.indices(frame)
    rows = {split: torch.tensor(np.flatnonzero(frame.split.eq(split)), dtype=torch.long) for split in io.SPLITS}
    y = torch.tensor(frame.label_idx.to_numpy(copy=True), dtype=torch.long)
    if not all(len(r) for r in rows.values()) or not (torch.bincount(y[rows["train"]], minlength=3)>0).all():
        raise ValueError("All partitions must be nonempty and all three classes must occur in training")
    mean, std = io.fit_normalization(store, indices, rows["train"])
    protein_dim, go_dim = store.arrays["global"].shape[1], store.go.shape[1]
    head_kind, pair_mode, window_mode = ATTENTION_ARMS.get(kind, ("multiclass", "joint", "mean"))
    fit_device = torch.device("cpu") if (device.type == "mps" and window_mode == "esim") else device
    if fit_device != device:
        print(f"[INFO] {family.upper()}/{kind}/s{seed}: using CPU instead of MPS for window_mode='esim' "
              f"(avoids PyTorch MPS masked-attention NaN gradient bug)", flush=True)
    model = build_model(kind, protein_dim, go_dim, args, mean, std).to(fit_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    folder = root/family/kind/f"s{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    checkpoint_path = folder/"decoder.pt"
    best, stale, history = -1., 0, []
    sampling=getattr(args,"train_sampling","shuffle")
    parallel = head_kind == "parallel"
    use_window_tokens = needs_window_tokens(kind)
    evaluate = evaluate_parallel if parallel else evaluate_multiclass
    loss_name = "bce" if parallel else "nll"
    prefix = getattr(args,"metric_prefix",None) or f"{SECTIONS.get(kind, kind)}/{family.upper()}/s{seed}/Training"
    if run:
        run.define_metric(prefix+"/epoch")
        run.define_metric(prefix+"/*", step_metric=prefix+"/epoch")
    for epoch in range(1, args.epochs+1):
        start = time.perf_counter()
        model.train()
        loss_sum = 0.
        sampled_counts=torch.zeros(3,dtype=torch.long)
        for chunk in training_batches(rows["train"], y, args.batch_size, generator, sampling):
            sampled_counts += torch.bincount(y[chunk],minlength=3)
            inputs = store.batch(indices, chunk).to(fit_device)
            extra = _batch_forward_kwargs(store, indices, chunk, fit_device, use_window_tokens)
            labels = y[chunk].to(fit_device)
            loss = (classification_loss(model.full_output(inputs, **extra), labels, "parallel")
                    if parallel else F.cross_entropy(model(inputs, **extra), labels))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.detach())*len(chunk)
        train, _ = evaluate(model, store, indices, y, rows["train"], args.batch_size, fit_device, use_window_tokens)
        val, _ = evaluate(model, store, indices, y, rows["val"], args.batch_size, fit_device, use_window_tokens)
        row = {"epoch": epoch, "train_loss": loss_sum/len(rows["train"]), f"train_{loss_name}": train[loss_name],
               f"val_{loss_name}": val[loss_name], "train_macro_f1": train["macro_f1"], "val_macro_f1": val["macro_f1"],
               "f1_gap": train["macro_f1"]-val["macro_f1"], "epoch_seconds": time.perf_counter()-start}
        if sampling=="class_balanced":
            row.update({f"sampled_{label.lower()}_n":int(sampled_counts[i]) for i,label in enumerate(io.LABELS)})
        history.append(row)
        if val["macro_f1"] > best:
            best, stale = val["macro_f1"], 0
            torch.save({"format": FORMAT, "kind": kind, "family": family, "seed": seed,
                        "model_config": {"protein_dim": protein_dim, "go_dim": go_dim, "width": args.width,
                            "attention_heads": args.attention_heads, "hidden_dims": args.hidden_dims, "dropout": args.dropout},
                        "head": head_kind, "pair_mode": pair_mode, "window_mode": window_mode,
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "labels": io.LABELS, "selected_epoch": epoch, "val_macro_f1": best,
                        "cache_manifest_sha256": io.sha256(Path(args.cache_dir)/"manifest.json"),
                        "encoder_frozen": True, "test_used_for_selection": False,
                        "train_sampling":sampling,"class_weighted_loss":False,
                        "input_order": [f"{side}_{scale}" for side in io.SIDES for scale in io.SCALES]+["GO"]}, checkpoint_path)
        else:
            stale += 1
        if run:
            run.log({f"{prefix}/{k}": v for k, v in row.items()})
        print(f"[{family.upper()}/{kind}/s{seed}] {epoch:02d} train_F1={train['macro_f1']:.4f} val_F1={val['macro_f1']:.4f} epoch={row['epoch_seconds']:.1f}s", flush=True)
        if stale >= args.patience:
            break
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    result = {"family": family, "model": kind, "head": head_kind, "pair_mode": pair_mode, "window_mode": window_mode,
              "seed": seed, "device": str(fit_device), "parameters": sum(p.numel() for p in model.parameters()),
              "best_epoch": checkpoint["selected_epoch"], "epochs_run": len(history), "history": history, "metrics": {},
              "train_sampling":sampling,"class_weighted_loss":False}
    if parallel:
        result["score_semantics"] = "independent"
    for split in io.SPLITS:
        metric, probs = evaluate(model, store, indices, y, rows[split], args.batch_size, fit_device, use_window_tokens)
        result["metrics"][split] = metric
        pred = frame.iloc[rows[split].numpy()].copy()
        pred["prediction"] = [io.LABELS[i] for i in probs.argmax(1)]
        for i, label in enumerate(io.LABELS):
            pred[("score_" if parallel else "p_")+label.lower()] = probs[:, i]
        pred.to_csv(folder/f"{split}_predictions.tsv", sep="\t", index=False)
    io.write_json(folder/"result.json", result)
    metrics = result["metrics"]["test"]
    print(f"[TEST] {family.upper()} / {kind} / s{seed}: macro-F1={metrics['macro_f1']:.4f}; LOF={metrics['lof_f1']:.4f}; GOF={metrics['gof_f1']:.4f}; NEUTRAL={metrics['neutral_f1']:.4f}", flush=True)
    if device.type == "mps":
        torch.mps.empty_cache()
    return result


@torch.inference_mode()
def evaluate_multiclass(model, store, indices, labels, rows, batch_size, device, use_window_tokens=False):
    if not use_window_tokens:
        return io.evaluate(model, store, indices, labels, rows, batch_size, device)
    model.eval()
    probabilities = []
    for chunk in io.batches(rows, batch_size):
        extra = _batch_forward_kwargs(store, indices, chunk, device, True)
        logits = model(store.batch(indices, chunk).to(device), **extra)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite decoder logits")
        probabilities.append(logits.softmax(-1).cpu().numpy())
    probs = np.concatenate(probabilities)
    return io.classification_metrics(labels[rows].numpy(), probs), probs


@torch.inference_mode()
def evaluate_parallel(model, store, indices, labels, rows, batch_size, device, use_window_tokens=False):
    model.eval()
    scores, losses, decisions = [], [], []
    for chunk in io.batches(rows, batch_size):
        extra = _batch_forward_kwargs(store, indices, chunk, device, use_window_tokens)
        output = model.full_output(store.batch(indices, chunk).to(device), **extra)
        scores.append(output["scores"].cpu().numpy())
        decisions.append(output["prediction"].cpu().numpy())
        losses.append(classification_loss(output, labels[chunk].to(device), "parallel", reduction="none").cpu().numpy())
    scores = np.concatenate(scores)
    decisions = np.concatenate(decisions)
    if not np.array_equal(decisions, scores.argmax(1)):
        raise ValueError("Parallel scores disagree with the native two-head decision")
    metrics = io.classification_metrics(labels[rows].numpy(), scores, normalized=False)
    metrics["bce"] = float(np.concatenate(losses).mean())
    return metrics, scores


def load_decoder(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != FORMAT or checkpoint.get("labels") != io.LABELS:
        raise ValueError("Unexpected decoder checkpoint format/labels")
    config = argparse.Namespace(**checkpoint["model_config"])
    model = build_model(checkpoint["kind"], config.protein_dim, config.go_dim, config)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval(), checkpoint


def archive_completed_fit(folder, training_mode, entity=None, compare_to=None):
    """Use the shared repository monitor in a separate process from the training W&B run."""
    mode = os.getenv("CONTVAR_HISTORY_MODE", "local")
    if mode == "disabled":
        return
    if training_mode == "disabled":
        mode = "local"
    default_repo = ROOT.parent / "ContVAR_26_27_main_20261208"
    monitor = Path(os.getenv("CONTVAR_REPO", default_repo)) / "decoder/new_decoder/contvar_decoder_mf_window7"
    if not (monitor / "contvar_mf/history.py").is_file():
        print(f"[HISTORY PENDING] Set CONTVAR_REPO to the checkout containing contvar_mf.history; import {folder}")
        return
    command = [sys.executable, "-m", "contvar_mf.history", "--mode", mode]
    if entity:
        command += ["--entity", entity]
    args = ["import", str(Path(folder).resolve())]
    if compare_to:
        args.extend(["--compare-to", compare_to])
    subprocess.run(command + args, cwd=monitor, check=True)


def run(args):
    from reports import make_reports, publish
    torch.set_num_threads(args.cpu_threads)
    device = io.resolve_device(args.device)
    manifest = verify_cache(args.cache_dir)
    families = ("easy", "hard") if args.family == "both" else (args.family,)
    if not set(families) <= set(manifest["families"]):
        raise ValueError("Requested family is absent from cache")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.models)) != len(args.models):
        raise ValueError("Duplicate seeds/models")
    parent = Path(args.out_dir).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="attention_vs_mlp_", dir=parent))
    frames = {family: io.smoke_subset(pd.read_csv(Path(args.cache_dir)/f"{family}.tsv", sep="\t", keep_default_na=False, low_memory=False),
                                      args.smoke_rows_per_split) for family in families}
    report = {"format": FORMAT, "config": vars(args), "device": str(device), "created_utc": io.utc_now(),
              "technical_smoke": bool(args.smoke_rows_per_split), "results": [], "wandb_url": None,
              "cache_manifest_sha256": io.sha256(Path(args.cache_dir)/"manifest.json"), "cache_provenance": manifest,
              "model_source": json.loads((ROOT/"vendor/source_provenance.json").read_text()),
              "protocol": {"same_rows_and_features": True, "encoder_frozen": True, "test_used_for_selection": False,
                  "attention": "Existing joint + multiclass + mean-window GO-conditioned decoder; model equations unchanged",
                  "inputs": "WT/VAR global, mutation-site, per-site-mask-correct local summaries; 200-D Anc2Vec",
                  "normalization": "Identical train-only per-feature standardization before either model",
                  "training": "Same optimizer, LR, batch size, dropout argument, epochs, patience, gradient clipping and loss",
                  "capacity": "Natural architecture parameter counts differ; this is not parameter-matched",
                  "comparison_scope": "Existing attention design plus its internal LayerNorm/adapters vs standard Concat MLP"},
              "used_rows": {f: {s: int(df.split.eq(s).sum()) for s in io.SPLITS} for f, df in frames.items()}}
    for family, frame in frames.items():
        frame.to_csv(root/f"{family}_matched_rows.tsv", sep="\t", index=False)
    need_tokens = any(needs_window_tokens(kind) for kind in args.models)
    if need_tokens and not (Path(args.cache_dir) / "window_tokens.h5").is_file() and manifest.get("package_dir"):
        prepare_window_tokens_cache(args.cache_dir, manifest["package_dir"], manifest.get("encoder_stage"))
    store = io.FeatureStore(args.cache_dir, "backbone", load_window_tokens=need_tokens)
    wb = None
    if args.wandb_mode != "disabled":
        import wandb
        wb = wandb.init(project=args.wandb_project, entity=args.wandb_entity, mode=args.wandb_mode, name=args.name,
                        group="First1022-attention-vs-MLP", job_type="matched-decoder-comparison",
                        tags=["MF", "First1022", "GO-attention-vs-MLP"]+(["technical-smoke"] if report["technical_smoke"] else []),
                        config={**vars(args), "used_rows": report["used_rows"], "protocol": report["protocol"],
                                "encoder_checkpoint_sha256": manifest["checkpoint_sha256"]})
        if args.wandb_mode == "online":
            report["wandb_url"] = wb.url
    try:
        for family in families:
            for seed in args.seeds:
                for kind in args.models:
                    report["results"].append(train_model(args, kind, store, frames[family], family, seed, root, device, wb))
                    io.write_json(root/"comparison.json", report)
                    archive_completed_fit(root/family/kind/f"s{seed}", args.wandb_mode, args.wandb_entity, args.compare_to)
        report["artifacts"] = make_reports(report, root)
        io.write_json(root/"comparison.json", report)
        if wb:
            publish(wb, report, root)
    finally:
        if wb:
            wb.finish()
    for delta in report["paired_differences"]:
        if delta["split"] == "test":
            print(f"[DELTA] {delta['family'].upper()}: attention - MLP test macro-F1={delta['macro_f1_delta_mean']:+.4f}")
    print(f"[DONE] {root/'comparison.json'}")
    if report["wandb_url"]:
        print(f"[WANDB] {report['wandb_url']}")
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    q = commands.add_parser("prepare")
    q.add_argument("--package_dir", default=str(ROOT.parent/"Drive_V5_First1022_Local_Window_ve_Combinatorial"))
    q.add_argument("--expected_stage", choices=io.ENCODER_STAGES)
    q.add_argument("--namespaces", default=str(ROOT/"ontology/go_namespaces.json"))
    q.add_argument("--cache_dir", default=str(ROOT/"output/cache"))
    q = commands.add_parser("run")
    q.add_argument("--compare_to", help="Compare the archived predictions to this reference fit ID")
    q.add_argument("--cache_dir", default=str(ROOT/"output/cache"))
    q.add_argument("--out_dir", default=str(ROOT/"output/runs"))
    q.add_argument("--family", choices=("easy", "hard", "both"), default="both")
    q.add_argument("--models", choices=("mlp", "attention", *ATTENTION_ARMS), nargs="+", default=["mlp", "attention"])
    q.add_argument("--seeds", type=int, nargs="+", default=[42])
    q.add_argument("--device", "--cuda", default="auto")
    q.add_argument("--epochs", type=int, default=20)
    q.add_argument("--patience", type=int, default=5)
    q.add_argument("--batch_size", type=int, default=128)
    q.add_argument("--lr", type=float, default=3e-4)
    q.add_argument("--weight_decay", type=float, default=1e-4)
    q.add_argument("--dropout", type=float, default=.1)
    q.add_argument("--gradient_clip", type=float, default=5.)
    q.add_argument("--width", type=int, default=128)
    q.add_argument("--attention_heads", type=int, default=4)
    q.add_argument("--hidden_dims", type=int, nargs="+", default=[256, 64])
    q.add_argument("--cpu_threads", type=int, default=4)
    q.add_argument("--smoke_rows_per_split", type=int, default=0)
    q.add_argument("--train_sampling",choices=("shuffle","class_balanced"),default="shuffle")
    q.add_argument("--wandb_mode", choices=("online", "offline", "disabled"), default="online")
    q.add_argument("--wandb_project", default="contvar_gridsearch")
    q.add_argument("--wandb_entity", default="nazazx9-hacettepe-university")
    q.add_argument("--name", default="First1022-MF-GO-attention-vs-concat-MLP-s42")
    return p


def main():
    args = parser().parse_args()
    if args.command == "prepare":
        prepare_cache(args)
        return
    if (min(args.epochs, args.patience, args.batch_size, args.cpu_threads, args.width, args.attention_heads, *args.hidden_dims) < 1
            or args.width % args.attention_heads or not 0 <= args.dropout < 1 or args.lr <= 0
            or args.gradient_clip <= 0 or args.weight_decay < 0 or args.smoke_rows_per_split < 0
            or 0 < args.smoke_rows_per_split < 3):
        raise ValueError("Invalid training settings")
    run(args)


if __name__ == "__main__":
    main()
