"""Frozen-feature helpers extracted from the verified backbone/head experiment.

Input selection/pooling/standardization are intentionally the same. No head or
ESM checkpoint is loaded. See vendor/source_provenance.json.
"""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
FORMAT = "contvar-mf-backbone-vs-heads-v1"
CACHE_FORMAT = "contvar-first1022-backbone-cache-v1"
LABELS = ("LOF", "GOF", "NEUTRAL")
SCALES = ("global", "mut", "window")
SIDES = ("wt", "var")
SPLITS = ("train", "val", "test")
FILES = {"global": "phase3_seq_phase1_global.h5", "mut": "phase3_seq_phase1_local.h5", "window": "phase3_seq_phase1_window.h5"}
STAGE_PROTOCOL = "contvar-matched-encoder-stages-v1"
ENCODER_STAGES = ("esm_raw", "phase0", "phase1", "phase1_lora")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def boolean(values, name):
    text = values.astype(str).str.strip().str.lower()
    if not text.isin(("true", "false")).all():
        raise ValueError(f"{name} must contain explicit True/False values")
    return text.eq("true")


def select_tables(package, namespaces_path, families):
    """Use supplied prepared row identities and lookups; never recreate splits."""
    ontology = json.loads(Path(namespaces_path).read_text())
    namespaces = ontology["terms"]
    tables, audit = {}, {}
    for family in families:
        selected, stats = [], {}
        for split in SPLITS:
            path = Path(package) / "prepared_v5_combinatorials" / f"{family}_{split}.tsv"
            frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
            required = {"sample_id", "family", "split", "protein_id", "mutations", "n_mutations",
                        "label", "label_idx", "matched_go_id", "augmented", "is_combinatorial"}
            required.update(f"{side}_{scale}_key" for side in SIDES for scale in SCALES)
            if not required <= set(frame):
                raise ValueError(f"Missing columns in {path}: {sorted(required-set(frame))}")
            if not frame.family.eq(family).all() or not frame.split.eq(split).all():
                raise ValueError(f"Mismatched family/partition metadata: {path}")
            if frame.sample_id.duplicated().any():
                raise ValueError(f"Duplicate sample IDs in {path}")
            augmented = boolean(frame.augmented, "augmented")
            if "match_source" in frame and not augmented.eq(frame.match_source.eq("broad_neutral_broadcast")).all():
                raise ValueError(f"Augmentation flags disagree with source provenance: {path}")
            combinatorial = boolean(frame.is_combinatorial, "is_combinatorial")
            count = pd.to_numeric(frame.n_mutations, errors="raise").astype(int)
            if (not frame.mutations.str.fullmatch(r"[A-Z][1-9]\d*[A-Z](;[A-Z][1-9]\d*[A-Z])*").all()
                    or not frame.mutations.str.split(";").str.len().eq(count).all()
                    or not combinatorial.eq(count.gt(1)).all()):
                raise ValueError(f"Invalid genotype metadata: {path}")
            positions = frame.mutations.map(lambda text: [int(s[1:-1]) for s in text.split(";")])
            if positions.map(lambda ps: max(ps) > 1022 or len(ps) != len(set(ps))).any():
                raise ValueError(f"Out-of-prefix or duplicate mutation position: {path}")
            if not frame.label.map(dict(zip(LABELS, range(3)))).eq(pd.to_numeric(frame.label_idx)).all():
                raise ValueError(f"Wrong LOF/GOF/NEUTRAL encoding: {path}")
            unknown = sorted(set(frame.matched_go_id) - namespaces.keys())
            if unknown:
                raise ValueError(f"Unknown GO namespaces in {path}: {unknown[:10]}")
            mf = frame.matched_go_id.map(lambda go: namespaces[go]["namespace"] == "molecular_function"
                                        and not namespaces[go].get("obsolete", False))
            keep = mf & (True if split == "train" else ~augmented)
            part = frame.loc[keep].copy()
            part["source_row"] = np.flatnonzero(keep)
            part["label_idx"] = part.label_idx.astype(int)
            part["n_mutations"] = part.n_mutations.astype(int)
            if part.empty:
                raise ValueError(f"Empty MF partition: {path}")
            keys = [f"{side}_{scale}_key" for side in SIDES for scale in SCALES]
            if part[keys].eq("").any().any():
                raise ValueError(f"Empty embedding lookup in {path}")
            stats[split] = {"source_rows": len(frame), "not_active_MF": int((~mf).sum()),
                            "eval_augmented_excluded": int((mf & ~keep).sum()), "selected_rows": len(part),
                            "labels": {label: int(part.label.eq(label).sum()) for label in LABELS},
                            "combinatorial_rows": int(part.n_mutations.gt(1).sum()), "source_sha256": sha256(path)}
            selected.append(part)
        frame = pd.concat(selected, ignore_index=True)
        if frame.sample_id.duplicated().any():
            raise ValueError(f"Sample IDs overlap across partitions: {family}")
        overlaps = {}
        for i, left in enumerate(SPLITS):
            for right in SPLITS[i+1:]:
                a, b = frame[frame.split.eq(left)], frame[frame.split.eq(right)]
                genotype_overlap = set(zip(a.protein_id, a.mutations)) & set(zip(b.protein_id, b.mutations))
                protein_overlap = set(a.protein_id) & set(b.protein_id)
                overlaps[f"{left}/{right}"] = {"genotypes": len(genotype_overlap), "proteins": len(protein_overlap)}
                if genotype_overlap or (family == "hard" and protein_overlap):
                    raise ValueError(f"Unexpected split overlap {family}/{left}/{right}")
        conflicting = frame.groupby(["protein_id", "mutations", "matched_go_id"]).label.nunique().gt(1)
        audit[family] = {"partitions": stats, "overlaps": overlaps,
                         "conflicting_input_groups_retained": int(conflicting.sum())}
        tables[family] = frame
    return tables, {"families": audit, "ontology": ontology["source"],
                    "namespace_sha256": sha256(namespaces_path)}


def pool_window(window, mask):
    """Mean valid offsets PER SITE, then equal mean across mutation sites.

    Training pools in this order. Pooling the per-offset multisite summary would
    weight terminal and interior sites unequally and is deliberately avoided.
    """
    window, mask = np.asarray(window, dtype=np.float32), np.asarray(mask)
    if window.ndim == 2:
        window, mask = window[None], mask[None]
    if (window.ndim != 3 or window.shape[1] != 7 or mask.shape != window.shape[:2]
            or mask.dtype.kind != "b" or not mask.any(axis=1).all() or not mask[:, 3].all()
            or not np.isfinite(window).all() or np.any(window[~mask] != 0)):
        raise ValueError("Invalid window shape, mask, center, values or padding")
    site_means = (window * mask[..., None]).sum(axis=1) / mask.sum(axis=1)[:, None]
    return site_means.mean(axis=0).astype(np.float32)


def required_keys(tables):
    keys, counts = {s: set() for s in SCALES}, {s: {} for s in SCALES}
    for frame in tables.values():
        for scale in SCALES:
            for side in SIDES:
                for key, count in zip(frame[f"{side}_{scale}_key"], frame.n_mutations):
                    if key in counts[scale] and counts[scale][key] != int(count) and scale != "global":
                        raise ValueError(f"Lookup has inconsistent mutation count: {scale}/{key}")
                    counts[scale][key] = int(count)
                    keys[scale].add(key)
    return {scale: sorted(value) for scale, value in keys.items()}, counts


def read_vector(handle, scale, key, count, in_dim):
    if scale == "window":
        if count > 1:
            window = handle[f"per_site/{key}"][:]
            mask = handle[f"per_site_mask/{key}"][:]
            if window.shape[0] != count:
                raise ValueError(f"Wrong per-site window count: {key}")
        else:
            window, mask = handle[key][:], handle[f"mask/{key}"][:]
        result = pool_window(window, mask)
    else:
        result = np.asarray(handle[key][:], dtype=np.float32)
        if scale == "mut" and count > 1:
            site = np.asarray(handle[f"per_site/{key}"][:], dtype=np.float32)
            if site.shape != (count, in_dim) or not np.isfinite(site).all():
                raise ValueError(f"Wrong per-site mutation vectors: {key}")
            if not np.allclose(result, site.mean(axis=0), rtol=2e-3, atol=2e-3):
                raise ValueError(f"Mutation-site summary disagrees with per_site: {key}")
    if result.shape != (in_dim,) or not np.isfinite(result).all() or not np.any(result):
        raise ValueError(f"Invalid vector: {scale}/{key}")
    return result


def read_window_tokens(handle, key, in_dim):
    """Read centered seven-token window [7, D] (float16) and boolean mask [7] for pair_mean/esim."""
    window = np.asarray(handle[key][:], dtype=np.float32)
    mask = np.asarray(handle[f"mask/{key}"][:])
    if (window.shape != (7, in_dim) or mask.shape != (7,)
            or mask.dtype.kind != "b" or not mask[3]
            or not np.isfinite(window[mask]).all()):
        raise ValueError(f"Invalid seven-token window/mask: {key}")
    window = window.copy()
    window[~mask] = 0.0
    return window.astype(np.float16), mask.astype(bool)


def validate_h5(handles, expected_checkpoint=None, stage_config=None):
    fingerprints = set()
    for scale, handle in handles.items():
        attrs = handle.attrs
        if not bool(attrs.get("complete", False)) or int(attrs.get("max_seq_len", 0)) != 1022:
            raise ValueError(f"Not a complete First1022 mean input: {scale}")
        if stage_config is None:
            if attrs.get("representation_protocol") != "contvar-fixed-first1022-v1" or attrs.get("encoder_mode") != "mean":
                raise ValueError(f"Expected a First1022 mean package or a verified encoder-stage export: {scale}")
        else:
            if (attrs.get("representation_protocol") != STAGE_PROTOCOL or attrs.get("global_pooling") != "mean"
                    or attrs.get("encoder_stage") != stage_config["stage"] or attrs.get("center_long_sequences", True)
                    or attrs.get("checkpoint_sha256") != stage_config["checkpoint_sha256"]
                    or json.loads(attrs.get("config_json", "{}")) != stage_config):
                raise ValueError(f"Encoder stage, pooling or checkpoint conflicts with the export: {scale}")
        fingerprint = str(attrs.get("checkpoint_sha256", ""))
        if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
            raise ValueError(f"Missing checkpoint SHA256: {scale}")
        fingerprints.add(fingerprint)
        if expected_checkpoint and fingerprint != expected_checkpoint:
            raise ValueError(f"Head checkpoint and backbone embeddings differ: {scale}")
        if scale == "window" and (int(attrs.get("window_len", 0)) != 7 or int(attrs.get("center_index", -1)) != 3):
            raise ValueError("Expected centered window-7 metadata")
    if len(fingerprints) != 1:
        raise ValueError("Different encoder checkpoints across H5 inputs")
    return next(iter(fingerprints))


def load_go(path, requested):
    # Supplied Anc2Vec stores IDs as an object array; this is a trusted local artifact.
    with np.load(path, allow_pickle=True) as source:
        ids, vectors = source["go_ids"], np.asarray(source["embeddings"], dtype=np.float32)
    ids = [str(go) for go in ids]
    if len(set(ids)) != len(ids) or vectors.shape != (len(ids), 200):
        raise ValueError("Expected unique GO IDs and 200-D Anc2Vec vectors")
    lookup = dict(zip(ids, range(len(ids))))
    if set(requested) - lookup.keys():
        raise ValueError(f"Missing Anc2Vec IDs: {sorted(set(requested)-lookup.keys())[:10]}")
    selected = vectors[[lookup[go] for go in requested]]
    if not np.isfinite(selected).all() or not selected.any(axis=1).all():
        raise ValueError("Invalid/zero Anc2Vec vectors")
    return selected


class FeatureStore:
    def __init__(self, cache_dir, arm, load_window_tokens=False):
        self.cache_dir, self.arm = Path(cache_dir), arm
        self.arrays, self.lookups = {}, {}
        self.window_tokens, self.window_masks = None, None
        with h5py.File(self.cache_dir / "features.h5", "r") as handle:
            if not handle.attrs.get("complete") or handle.attrs.get("format") not in (FORMAT, CACHE_FORMAT):
                raise ValueError("Incomplete or incompatible feature cache")
            for scale in SCALES:
                self.arrays[scale] = torch.from_numpy(handle[f"{scale}/{arm}"][:])
                self.lookups[scale] = dict(zip(handle[f"{scale}/keys"].asstr()[:], range(len(self.arrays[scale]))))
            self.go = torch.from_numpy(handle["go/vectors"][:])
            self.go_lookup = dict(zip(handle["go/keys"].asstr()[:], range(len(self.go))))
            self.checkpoint_sha256 = str(handle.attrs.get("checkpoint_sha256", ""))
        self.dim = sum(2 * values.shape[1] for values in self.arrays.values()) + self.go.shape[1]
        if load_window_tokens:
            token_path = self.cache_dir / "window_tokens.h5"
            if not token_path.is_file():
                raise FileNotFoundError(f"Missing raw seven-token window cache: {token_path}")
            with h5py.File(token_path, "r") as handle:
                if not handle.attrs.get("complete") or int(handle.attrs.get("window_size", 0)) != 7:
                    raise ValueError(f"Incomplete or invalid window_tokens cache: {token_path}")
                token_keys = list(handle["window/keys"].asstr()[:])
                if token_keys != list(self.lookups["window"].keys()):
                    raise ValueError("window_tokens.h5 keys disagree with features.h5 window keys")
                self.window_tokens = torch.from_numpy(handle["window/tokens"][:])
                self.window_masks = torch.from_numpy(handle["window/mask"][:])

    def indices(self, frame):
        result = {}
        for side in SIDES:
            for scale in SCALES:
                result[f"{side}_{scale}"] = torch.tensor([self.lookups[scale][key] for key in frame[f"{side}_{scale}_key"]], dtype=torch.long)
        result["go"] = torch.tensor([self.go_lookup[key] for key in frame.matched_go_id], dtype=torch.long)
        return result

    def batch(self, indices, rows):
        return torch.cat([self.arrays[scale][indices[f"{side}_{scale}"][rows]] for side in SIDES for scale in SCALES]
                         + [self.go[indices["go"][rows]]], dim=1)

    def window_batch(self, indices, rows):
        if self.window_tokens is None or self.window_masks is None:
            raise RuntimeError("FeatureStore was opened without load_window_tokens=True")
        wt_idx = indices["wt_window"][rows]
        var_idx = indices["var_window"][rows]
        return (self.window_tokens[wt_idx].float(),
                self.window_tokens[var_idx].float(),
                self.window_masks[wt_idx],
                self.window_masks[var_idx])


def fit_normalization(store, indices, train_rows):
    """Train-only statistics, WT/VAR sharing statistics WITHIN each scale."""
    means, stds = {}, {}
    for scale in SCALES:
        ids = torch.cat([indices[f"{side}_{scale}"][train_rows] for side in SIDES])
        weights = torch.bincount(ids, minlength=len(store.arrays[scale])).double()
        # Small CPU float64 accumulations; do not gather an entire duplicated feature matrix.
        values = store.arrays[scale].double()
        mean = (weights[:, None] * values).sum(0) / weights.sum()
        variance = (weights[:, None] * (values-mean).square()).sum(0) / weights.sum()
        means[scale], stds[scale] = mean.float(), variance.sqrt().clamp(min=1e-6).float()
    ids = indices["go"][train_rows]
    weights = torch.bincount(ids, minlength=len(store.go)).double()
    values = store.go.double()
    mean = (weights[:, None] * values).sum(0) / weights.sum()
    std = ((weights[:, None] * (values-mean).square()).sum(0) / weights.sum()).sqrt().clamp(min=1e-6)
    return (torch.cat([means[s] for _ in SIDES for s in SCALES] + [mean.float()]),
            torch.cat([stds[s] for _ in SIDES for s in SCALES] + [std.float()]))


class ConcatMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, dropout, mean=None, std=None):
        super().__init__()
        self.register_buffer("mean", torch.zeros(input_dim) if mean is None else mean.clone())
        self.register_buffer("std", torch.ones(input_dim) if std is None else std.clone())
        layers, width = [], input_dim
        for hidden in hidden_dims:
            layers.extend((nn.Linear(width, hidden), nn.GELU(), nn.Dropout(dropout)))
            width = hidden
        self.net = nn.Sequential(*layers, nn.Linear(width, 3))

    def forward(self, x):
        return self.net((x-self.mean) / self.std)


def classification_metrics(y, probabilities, normalized=True):
    y = np.asarray(y, dtype=int)
    probabilities = np.asarray(probabilities)
    if not len(y) or probabilities.shape != (len(y), 3) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid classification evaluation inputs")
    prediction = probabilities.argmax(1)
    cm = np.bincount(3*y+prediction, minlength=9).reshape(3, 3)
    tp = cm.diagonal()
    denominator = cm.sum(0)+cm.sum(1)
    f1 = np.divide(2*tp, denominator, out=np.zeros(3, dtype=float), where=denominator>0)
    recall = np.divide(tp, cm.sum(1), out=np.zeros(3, dtype=float), where=cm.sum(1)>0)
    result = {"n": len(y), "macro_f1": float(f1.mean()), "accuracy": float(tp.sum()/len(y)),
              "confusion_counts": cm.tolist()}
    if normalized:
        result["nll"] = float(-np.log(np.clip(probabilities[np.arange(len(y)), y], 1e-12, 1.)).mean())
    for i, label in enumerate(LABELS):
        result[label.lower()+"_f1"] = float(f1[i])
        result[label.lower()+"_recall"] = float(recall[i])
        result[label.lower()+"_support"] = int(cm.sum(1)[i])
    return result


def batches(rows, batch_size, generator=None):
    if generator is not None:
        rows = rows[torch.randperm(len(rows), generator=generator)]
    for start in range(0, len(rows), batch_size):
        yield rows[start:start+batch_size]


@torch.inference_mode()
def evaluate(model, store, indices, labels, rows, batch_size, device):
    model.eval()
    probabilities = []
    for chunk in batches(rows, batch_size):
        logits = model(store.batch(indices, chunk).to(device))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite decoder logits")
        probabilities.append(logits.softmax(-1).cpu().numpy())
    probs = np.concatenate(probabilities)
    return classification_metrics(labels[rows].numpy(), probs), probs


def resolve_device(value):
    if value == "auto":
        value = "cuda:0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if value.isdigit():
        value = "cuda:"+value
    device = torch.device(value)
    if device.type == "cuda" and (not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count()):
        raise ValueError(f"Unavailable CUDA device: {device}")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    if device.type not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Unsupported device: {device}")
    return device


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def smoke_subset(frame, limit):
    if not limit:
        return frame
    # Round-robin labels for an executable smoke test, NOT a scientific sample.
    pieces = []
    for split in SPLITS:
        groups = [frame[frame.split.eq(split) & frame.label.eq(label)] for label in LABELS]
        selected = []
        for offset in range(max(len(g) for g in groups)):
            for group in groups:
                if offset < len(group):
                    selected.append(group.index[offset])
                    if len(selected) == limit:
                        break
            if len(selected) == limit:
                break
        pieces.append(frame.loc[sorted(selected)])
    return pd.concat(pieces, ignore_index=True)
