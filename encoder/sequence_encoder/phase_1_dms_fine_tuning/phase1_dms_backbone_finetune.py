"""
Phase 1 DMS backbone fine-tuning with 3 multi-scale heads:
  1. Global Head       : TripletMarginLoss on whole-sequence mean-pooled embeddings
  2. Mutation-Site Head: Pairwise Contrastive Loss on the exact mutated residue (pos)
  3. Local Window Head : Pairwise Contrastive Loss on the [pos-k .. pos+k] local context window
                         (default k=3 -> 7-residue window, center included; supports 'mean' and 'distance' pooling)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from go_model import load_esm2_model, tokenize_sequences
    from dms_data import (
        DMSTripletSequenceDataset,
        build_phase1_families,
        build_validation_records,
    )
except ImportError:
    import sys
    REPO_ROOT = Path(__file__).resolve().parents[1]
    PHASE0_DIR = REPO_ROOT / "phase_0_go_pretrained"
    PHASE1_DIR = REPO_ROOT / "phase_1_dms_fine_tuning"
    for path in (PHASE0_DIR, PHASE1_DIR):
        if str(path) not in sys.path:
            sys.path.append(str(path))
    from go_model import load_esm2_model, tokenize_sequences
    from dms_data import (
        DMSTripletSequenceDataset,
        build_phase1_families,
        build_validation_records,
    )


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 256, deep: bool = False):
        super().__init__()
        if deep:
            self.net = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


def pick_device(cuda_id=None):
    if cuda_id is not None:
        cuda_id = str(cuda_id).strip()
        if cuda_id.lower() == "cpu":
            return "cpu"
        if cuda_id.lower() == "mps":
            if torch.backends.mps.is_available():
                return "mps"
            raise RuntimeError("MPS requested but not available on this system.")
        idx = cuda_id.replace("cuda:", "")
        if not idx.isdigit():
            raise ValueError(f"Invalid --cuda: {cuda_id}")
        idx = int(idx)
        if idx >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA:{idx} requested but only {torch.cuda.device_count()} visible")
        return f"cuda:{idx}"

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def freeze_esm_except_last_n(esm_model, last_trainable_layers: int):
    n_layers = esm_model.num_layers
    freeze_before = max(0, n_layers - last_trainable_layers)
    for param in esm_model.parameters():
        param.requires_grad = False

    for name, param in esm_model.named_parameters():
        if "layers." in name:
            layer_idx = int(name.split("layers.")[1].split(".")[0])
            if layer_idx >= freeze_before:
                param.requires_grad = True
        elif any(x in name for x in ("embed_tokens", "contact_head", "lm_head")):
            continue

    for name, param in esm_model.named_parameters():
        if "emb_layer_norm_after" in name:
            param.requires_grad = True

    print(f"[INFO] ESM fine-tuning: train last {last_trainable_layers}/{n_layers} layers")
    print(f"[INFO] Froze first {freeze_before} layers")


def configure_adaptation(model, args):
    if args.finetune_mode == "lora":
        from lora_esm import inject_lora
        config = inject_lora(model, args.last_trainable_layers, args.lora_rank,
                             args.lora_alpha, args.lora_dropout)
        print(f"[LoRA] {config}")
        return config
    return dict(method="last_layers", last_layers=args.last_trainable_layers,
                final_layer_norm_trainable=True)


def load_phase0_backbone(backbone_path: str, esm_model_name: str, device: str, last_trainable_layers: int, finetune_mode="last_layers"):
    model, alphabet = load_esm2_model(esm_model_name)
    ckpt = torch.load(backbone_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["esm_state_dict"])
    if finetune_mode == "last_layers":
        freeze_esm_except_last_n(model, last_trainable_layers)
    else:
        model.requires_grad_(False)
    model = model.to(device)
    return model, alphabet


def collate_triplets(batch):
    return {
        "family_key": [x["family_key"] for x in batch],
        "wt_sequence": [x["wt_sequence"] for x in batch],
        "pos_sequence": [x["pos_sequence"] for x in batch],
        "neg_sequence": [x["neg_sequence"] for x in batch],
        "pos_position": [x["pos_position"] for x in batch],
        "neg_position": [x["neg_position"] for x in batch],
        "pos_mutation": [x["pos_mutation"] for x in batch],
        "neg_mutation": [x["neg_mutation"] for x in batch],
    }


def encode_sequences(esm_model, alphabet, sequences, device, max_seq_len):
    labeled = [(str(i), seq) for i, seq in enumerate(sequences)]
    tokens = tokenize_sequences(labeled, alphabet, max_len=max_seq_len).to(device)
    results = esm_model(tokens, repr_layers=[esm_model.num_layers], return_contacts=False)
    token_emb = results["representations"][esm_model.num_layers]

    padding_mask = (tokens != alphabet.padding_idx).float()
    padding_mask[:, 0] = 0
    residue_list = []
    for i in range(tokens.shape[0]):
        valid_positions = (tokens[i] != alphabet.padding_idx).nonzero(as_tuple=True)[0]
        last_valid = valid_positions[-1].item()
        padding_mask[i, last_valid] = 0
        residue_list.append(token_emb[i, 1:last_valid, :])

    pooled = (token_emb * padding_mask.unsqueeze(-1)).sum(dim=1) / padding_mask.sum(dim=1, keepdim=True).clamp(min=1)
    return pooled, residue_list


def _normalize_positions(pos_or_list) -> list[int]:
    if isinstance(pos_or_list, (list, tuple)):
        return [int(p) for p in pos_or_list]
    return [int(pos_or_list)]


def extract_mut_site_vec(residue_seq: torch.Tensor, pos_or_list) -> torch.Tensor | None:
    """Extract mutation-site vector(s) at 0-based position(s); averages if multiple positions."""
    L = len(residue_seq)
    positions = [p for p in _normalize_positions(pos_or_list) if 0 <= p < L]
    if not positions:
        return None
    if len(positions) == 1:
        return residue_seq[positions[0]]
    return residue_seq[positions].mean(dim=0)


def pool_local_window(
    residue_seq: torch.Tensor,
    pos_or_list,
    window_k: int = 3,
    window_pool: str = "mean",
    window_tau: float = 2.0,
) -> torch.Tensor | None:
    """
    Pool a [pos - window_k .. pos + window_k] local context window (center included).
    For k=3 -> 7 residues (3 left + center + 3 right), boundary-clamped so N/C-terminal
    truncation only averages over valid existing residues.

    Supports:
      - window_pool == 'mean'    : Equal-weighted mean over valid window residues.
      - window_pool == 'distance': Exponential distance-decay weights exp(-|offset| / tau)
                                   centered on the mutated residue.
    """
    L = len(residue_seq)
    positions = [p for p in _normalize_positions(pos_or_list) if 0 <= p < L]
    if not positions:
        return None

    pooled_per_site = []
    for pos0 in positions:
        start = max(0, pos0 - window_k)
        end = min(L, pos0 + window_k + 1)  # exclusive
        win_slice = residue_seq[start:end]  # [W_eff, D]

        if window_pool == "mean":
            pooled_per_site.append(win_slice.mean(dim=0))
        elif window_pool == "distance":
            offsets = torch.arange(start, end, device=residue_seq.device, dtype=residue_seq.dtype) - float(pos0)
            weights = torch.exp(-offsets.abs() / max(window_tau, 1e-4))
            weights = weights / weights.sum().clamp(min=1e-8)
            pooled_per_site.append((win_slice * weights.unsqueeze(-1)).sum(dim=0))
        else:
            raise ValueError(f"Unsupported window_pool: {window_pool}")

    if len(pooled_per_site) == 1:
        return pooled_per_site[0]
    return torch.stack(pooled_per_site, dim=0).mean(dim=0)


def gather_local_pairs(local_head, wt_residues, pos_residues, neg_residues, pos_positions, neg_positions):
    wt_pos_vecs, pos_vecs = [], []
    wt_neg_vecs, neg_vecs = [], []

    for i in range(len(wt_residues)):
        wt_p = extract_mut_site_vec(wt_residues[i], pos_positions[i])
        mut_p = extract_mut_site_vec(pos_residues[i], pos_positions[i])
        if wt_p is not None and mut_p is not None:
            wt_pos_vecs.append(wt_p)
            pos_vecs.append(mut_p)

        wt_n = extract_mut_site_vec(wt_residues[i], neg_positions[i])
        mut_n = extract_mut_site_vec(neg_residues[i], neg_positions[i])
        if wt_n is not None and mut_n is not None:
            wt_neg_vecs.append(wt_n)
            neg_vecs.append(mut_n)

    if wt_pos_vecs:
        z_wt_pos = local_head(torch.stack(wt_pos_vecs))
        z_pos = local_head(torch.stack(pos_vecs))
    else:
        z_wt_pos = z_pos = None

    if wt_neg_vecs:
        z_wt_neg = local_head(torch.stack(wt_neg_vecs))
        z_neg = local_head(torch.stack(neg_vecs))
    else:
        z_wt_neg = z_neg = None

    return z_wt_pos, z_pos, z_wt_neg, z_neg


def gather_window_pairs(
    window_head,
    wt_residues,
    pos_residues,
    neg_residues,
    pos_positions,
    neg_positions,
    window_k: int,
    window_pool: str,
    window_tau: float,
):
    wt_pos_vecs, pos_vecs = [], []
    wt_neg_vecs, neg_vecs = [], []

    for i in range(len(wt_residues)):
        wt_p = pool_local_window(wt_residues[i], pos_positions[i], window_k, window_pool, window_tau)
        mut_p = pool_local_window(pos_residues[i], pos_positions[i], window_k, window_pool, window_tau)
        if wt_p is not None and mut_p is not None:
            wt_pos_vecs.append(wt_p)
            pos_vecs.append(mut_p)

        wt_n = pool_local_window(wt_residues[i], neg_positions[i], window_k, window_pool, window_tau)
        mut_n = pool_local_window(neg_residues[i], neg_positions[i], window_k, window_pool, window_tau)
        if wt_n is not None and mut_n is not None:
            wt_neg_vecs.append(wt_n)
            neg_vecs.append(mut_n)

    if wt_pos_vecs:
        z_wt_pos = window_head(torch.stack(wt_pos_vecs))
        z_pos = window_head(torch.stack(pos_vecs))
    else:
        z_wt_pos = z_pos = None

    if wt_neg_vecs:
        z_wt_neg = window_head(torch.stack(wt_neg_vecs))
        z_neg = window_head(torch.stack(neg_vecs))
    else:
        z_wt_neg = z_neg = None

    return z_wt_pos, z_pos, z_wt_neg, z_neg


def local_contrastive_loss(z_wt_pos, z_pos, z_wt_neg, z_neg, margin, fallback_device):
    losses = []
    if z_wt_pos is not None and z_pos is not None:
        d_pos = torch.sqrt(((z_wt_pos - z_pos) ** 2).sum(dim=-1) + 1e-8)
        losses.append((d_pos ** 2).mean())
    if z_wt_neg is not None and z_neg is not None:
        d_neg = torch.sqrt(((z_wt_neg - z_neg) ** 2).sum(dim=-1) + 1e-8)
        losses.append((F.relu(margin - d_neg) ** 2).mean())
    if losses:
        return sum(losses) / len(losses)
    return torch.tensor(0.0, device=fallback_device)


def _count_pairwise_hardness(z_wt_pos, z_pos, z_wt_neg, z_neg, margin: float):
    easy_b = hard_b = n_b = 0
    if z_wt_pos is not None and z_pos is not None:
        d_ap = torch.sqrt(((z_wt_pos - z_pos) ** 2).sum(dim=-1) + 1e-8)
        easy_b += int((d_ap < margin / 3).sum())
        hard_b += int((d_ap >= margin).sum())
        n_b += d_ap.shape[0]
    if z_wt_neg is not None and z_neg is not None:
        d_an = torch.sqrt(((z_wt_neg - z_neg) ** 2).sum(dim=-1) + 1e-8)
        easy_b += int((d_an >= margin).sum())
        hard_b += int((d_an < margin / 3).sum())
        n_b += d_an.shape[0]
    semi_b = max(0, n_b - easy_b - hard_b)
    return easy_b, semi_b, hard_b


def evaluate_phase1(
    esm_model,
    alphabet,
    global_head,
    local_head,
    window_head,
    val_records,
    device,
    max_seq_len,
    batch_size,
    margin,
    window_k: int = 3,
    window_pool: str = "mean",
    window_tau: float = 2.0,
):
    if not val_records:
        return {}

    esm_model.eval()
    global_head.eval()
    local_head.eval()
    if window_head is not None:
        window_head.eval()

    d_global_all = []
    d_local_all = []
    d_window_all = []
    labels_all = []
    family_all = []
    per_family = {}
    z_wt_g_list = []
    z_mut_g_list = []

    with torch.no_grad():
        for start in range(0, len(val_records), batch_size):
            batch = val_records[start:start + batch_size]
            wt_seqs = [x["wt_sequence"] for x in batch]
            mut_seqs = [x["mut_sequence"] for x in batch]
            positions = [x["position"] for x in batch]

            pooled, residues = encode_sequences(
                esm_model, alphabet, wt_seqs + mut_seqs, device, max_seq_len
            )
            B = len(batch)
            wt_pooled, mut_pooled = pooled[:B], pooled[B:]
            wt_residues, mut_residues = residues[:B], residues[B:]

            z_wt_g = global_head(wt_pooled)
            z_mut_g = global_head(mut_pooled)
            z_wt_g_list.append(z_wt_g.cpu().numpy())
            z_mut_g_list.append(z_mut_g.cpu().numpy())

            wt_local_vecs, mut_local_vecs, valid_meta_l = [], [], []
            wt_win_vecs, mut_win_vecs, valid_meta_w = [], [], []

            for i, pos0 in enumerate(positions):
                wt_l = extract_mut_site_vec(wt_residues[i], pos0)
                mut_l = extract_mut_site_vec(mut_residues[i], pos0)
                if wt_l is not None and mut_l is not None:
                    wt_local_vecs.append(wt_l)
                    mut_local_vecs.append(mut_l)
                    valid_meta_l.append(i)

                if window_head is not None and window_pool != "none":
                    wt_w = pool_local_window(wt_residues[i], pos0, window_k, window_pool, window_tau)
                    mut_w = pool_local_window(mut_residues[i], pos0, window_k, window_pool, window_tau)
                    if wt_w is not None and mut_w is not None:
                        wt_win_vecs.append(wt_w)
                        mut_win_vecs.append(mut_w)
                        valid_meta_w.append(i)

            d_global = torch.sqrt(((z_mut_g - z_wt_g) ** 2).sum(dim=-1) + 1e-8).cpu().numpy()

            d_local = np.full(B, np.nan, dtype=np.float32)
            if wt_local_vecs:
                z_wt_l = local_head(torch.stack(wt_local_vecs))
                z_mut_l = local_head(torch.stack(mut_local_vecs))
                d_local_valid = torch.sqrt(((z_mut_l - z_wt_l) ** 2).sum(dim=-1) + 1e-8).cpu().numpy()
                for j, orig_i in enumerate(valid_meta_l):
                    d_local[orig_i] = d_local_valid[j]

            d_window = np.full(B, np.nan, dtype=np.float32)
            if wt_win_vecs and window_head is not None:
                z_wt_w = window_head(torch.stack(wt_win_vecs))
                z_mut_w = window_head(torch.stack(mut_win_vecs))
                d_win_valid = torch.sqrt(((z_mut_w - z_wt_w) ** 2).sum(dim=-1) + 1e-8).cpu().numpy()
                for j, orig_i in enumerate(valid_meta_w):
                    d_window[orig_i] = d_win_valid[j]

            for i, rec in enumerate(batch):
                label = int(rec["label"])
                family = rec["family_key"]
                dg = float(d_global[i])
                dl = float(d_local[i]) if not np.isnan(d_local[i]) else 0.0
                dw = float(d_window[i]) if not np.isnan(d_window[i]) else 0.0
                d_global_all.append(dg)
                d_local_all.append(dl)
                d_window_all.append(dw)
                labels_all.append(label)
                family_all.append(family)
                fam_stats = per_family.setdefault(
                    family, {"pos_g": [], "neg_g": [], "pos_l": [], "neg_l": [], "pos_w": [], "neg_w": []}
                )
                if label == 1:
                    fam_stats["pos_g"].append(dg)
                    fam_stats["pos_l"].append(dl)
                    fam_stats["pos_w"].append(dw)
                else:
                    fam_stats["neg_g"].append(dg)
                    fam_stats["neg_l"].append(dl)
                    fam_stats["neg_w"].append(dw)

    labels = np.asarray(labels_all, dtype=np.int64)
    d_global = np.asarray(d_global_all, dtype=np.float32)
    d_local = np.asarray(d_local_all, dtype=np.float32)
    d_window = np.asarray(d_window_all, dtype=np.float32)
    pos_mask = labels == 1
    neg_mask = labels == 0

    metrics = {}
    if len(np.unique(labels)) >= 2:
        from sklearn.metrics import roc_auc_score
        metrics["auroc_g"] = float(roc_auc_score(labels, -d_global))
        metrics["auroc_l"] = float(roc_auc_score(labels, -d_local))
        metrics["auroc_w"] = float(roc_auc_score(labels, -d_window)) if window_head is not None else 0.5
    else:
        metrics["auroc_g"] = 0.5
        metrics["auroc_l"] = 0.5
        metrics["auroc_w"] = 0.5

    if window_head is not None:
        metrics["auroc_mean3"] = (metrics["auroc_g"] + metrics["auroc_l"] + metrics["auroc_w"]) / 3.0
    else:
        metrics["auroc_mean3"] = (metrics["auroc_g"] + metrics["auroc_l"]) / 2.0

    metrics["d_pos_g"] = float(d_global[pos_mask].mean()) if pos_mask.any() else 0.0
    metrics["d_neg_g"] = float(d_global[neg_mask].mean()) if neg_mask.any() else 0.0
    metrics["margin_g"] = metrics["d_neg_g"] - metrics["d_pos_g"]

    metrics["d_pos_l"] = float(d_local[pos_mask].mean()) if pos_mask.any() else 0.0
    metrics["d_neg_l"] = float(d_local[neg_mask].mean()) if neg_mask.any() else 0.0
    metrics["margin_l"] = metrics["d_neg_l"] - metrics["d_pos_l"]

    metrics["d_pos_w"] = float(d_window[pos_mask].mean()) if pos_mask.any() else 0.0
    metrics["d_neg_w"] = float(d_window[neg_mask].mean()) if neg_mask.any() else 0.0
    metrics["margin_w"] = metrics["d_neg_w"] - metrics["d_pos_w"]

    triplet_losses_g, triplet_losses_l, triplet_losses_w = [], [], []
    for fam_stats in per_family.values():
        for dp in fam_stats["pos_g"]:
            for dn in fam_stats["neg_g"]:
                triplet_losses_g.append(max(0.0, dp - dn + margin))
        for dp in fam_stats["pos_l"]:
            for dn in fam_stats["neg_l"]:
                triplet_losses_l.append(max(0.0, dp - dn + margin))
        for dp in fam_stats["pos_w"]:
            for dn in fam_stats["neg_w"]:
                triplet_losses_w.append(max(0.0, dp - dn + margin))

    metrics["val_loss_g"] = float(np.mean(triplet_losses_g)) if triplet_losses_g else 0.0
    metrics["val_loss_l"] = float(np.mean(triplet_losses_l)) if triplet_losses_l else 0.0
    metrics["val_loss_w"] = float(np.mean(triplet_losses_w)) if triplet_losses_w else 0.0
    if window_head is not None:
        metrics["val_loss"] = (metrics["val_loss_g"] + metrics["val_loss_l"] + metrics["val_loss_w"]) / 3.0
    else:
        metrics["val_loss"] = (metrics["val_loss_g"] + metrics["val_loss_l"]) / 2.0

    z_wt_np = np.concatenate(z_wt_g_list, axis=0)
    z_mut_np = np.concatenate(z_mut_g_list, axis=0)

    if pos_mask.any():
        diff_pos = z_wt_np[pos_mask] - z_mut_np[pos_mask]
        metrics["alignment"] = float((diff_pos ** 2).sum(axis=-1).mean())
        metrics["cos_pos"] = float((z_wt_np[pos_mask] * z_mut_np[pos_mask]).sum(axis=-1).mean())
    else:
        metrics["alignment"] = 0.0
        metrics["cos_pos"] = 0.0

    if neg_mask.any():
        metrics["cos_neg"] = float((z_wt_np[neg_mask] * z_mut_np[neg_mask]).sum(axis=-1).mean())
    else:
        metrics["cos_neg"] = 0.0

    gram = z_wt_np @ z_wt_np.T
    sq_dists_u = np.clip(2.0 - 2.0 * gram, 0.0, None)
    metrics["uniformity"] = float(np.log(np.mean(np.exp(-2.0 * sq_dists_u)) + 1e-30))
    metrics["emb_std"] = float(z_wt_np.std(axis=0).mean())

    acc_g_correct = 0
    acc_g_total = 0
    for fam_stats in per_family.values():
        if fam_stats["pos_g"] and fam_stats["neg_g"]:
            acc_g_correct += int(float(np.mean(fam_stats["pos_g"])) < float(np.mean(fam_stats["neg_g"])))
            acc_g_total += 1
    metrics["acc_g"] = acc_g_correct / acc_g_total if acc_g_total > 0 else 0.5

    return metrics


def save_phase1_checkpoint(path, esm_model, global_head, local_head, window_head, args, epoch: int, val_metrics: dict):
    payload = {
        "esm_state_dict": esm_model.state_dict(),
        "global_head_state_dict": global_head.state_dict(),
        "local_head_state_dict": local_head.state_dict(),
        "esm_dim": esm_model.embed_dim,
        "out_dim": args.out_dim,
        "esm_model_name": args.esm_model,
        "last_trainable_layers": args.last_trainable_layers,
        "window_k": args.window_k,
        "window_pool": args.window_pool,
        "window_tau": args.window_tau,
        "select_by": args.select_by,
        "epoch": epoch,
        "val_metrics": val_metrics,
        "adaptation": getattr(args, "adaptation_config", {"method": "last_layers"}),
        "seed": getattr(args, "seed", None),
        "training_provenance": getattr(args, "training_provenance", {}),
    }
    if getattr(args, "finetune_mode", "last_layers") == "lora":
        from lora_esm import merged_state_dict, adapter_state_dict
        payload["esm_state_dict"] = merged_state_dict(esm_model)
        payload["lora_adapter_state_dict"] = adapter_state_dict(esm_model)
        payload["lora_merged"] = True
    if window_head is not None:
        payload["window_head_state_dict"] = window_head.state_dict()
    torch.save(payload, path)


def main():
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Phase 1 DMS backbone fine-tuning (Global + Mut-Site + Local Window)")
    parser.add_argument("--backbone", required=True, help="Phase 0 backbone_best.pt (or full_model_best.pt)")
    parser.add_argument("--esm_model", default="esm2_t33_650M_UR50D")
    parser.add_argument("--triplet_json", default=str(repo_root / "triplet_data.json"))
    parser.add_argument(
        "--reference_csv",
        default=str(repo_root / "data" / "raw" / "DMS_ProteinGym_substitutions" / "0_DMS_substitutions_reference_file.csv"),
    )
    parser.add_argument(
        "--proteins_csv",
        default=None,
        help="Variant/WT sequence table, e.g. proteins 2.csv. Primary Phase 1 sequence source if provided.",
    )
    parser.add_argument("--split_json", default=None, required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr_backbone", type=float, default=5e-6)
    parser.add_argument("--lr_global_head", type=float, default=1e-4)
    parser.add_argument("--lr_local_head", type=float, default=1e-4)
    parser.add_argument("--lr_window_head", type=float, default=1e-4)
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument("--out_dim", type=int, default=256)
    parser.add_argument("--last_trainable_layers", type=int, default=8)
    parser.add_argument("--finetune_mode", choices=["last_layers", "lora"], default="last_layers")
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16.)
    parser.add_argument("--lora_dropout", type=float, default=.05)
    parser.add_argument("--seed", type=int, default=None, help="Explicit seed for new controlled experiments")
    parser.add_argument("--strict_dms_split", action="store_true",
                        help="Audit and canonicalize the declared protein-disjoint DMS split; fail on unresolved families")
    parser.add_argument("--max_seq_len", type=int, default=1022)
    parser.add_argument(
        "--window_k",
        type=int,
        default=3,
        help="Half-window radius k around mutated residue (default: 3 -> 7-residue window [p-3..p+3], center included)",
    )
    parser.add_argument(
        "--window_pool",
        choices=["mean", "distance", "none"],
        default="mean",
        help="Pooling strategy for the local window head: 'mean' (equal weights), 'distance' (exp(-|d|/tau)), or 'none' (disable 3rd head)",
    )
    parser.add_argument(
        "--window_tau",
        type=float,
        default=2.0,
        help="Distance decay temperature tau for --window_pool distance (w_d = exp(-|d|/tau))",
    )
    parser.add_argument(
        "--select_by",
        choices=["auroc_mean3", "auroc_g", "val_loss"],
        default="auroc_mean3",
        help="Validation criterion for selecting phase1_backbone_best.pt (default: auroc_mean3 = (auroc_g + auroc_l + auroc_w)/3)",
    )
    parser.add_argument("--limit_families", type=int, default=None)
    parser.add_argument("--cuda", default=None)
    parser.add_argument("--min_lr", type=float, default=1e-6, help="Cosine annealing eta_min for all param groups")
    parser.add_argument("--project_name", default="contvar-phase1-dms-backbone")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--no_wandb", action="store_true")
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
    use_window_head = args.window_pool != "none"
    W = 2 * args.window_k + 1
    if args.run_name is None:
        args.run_name = f"phase1_win{W}_{args.window_pool}" if use_window_head else "phase1_no_window"

    device = pick_device(args.cuda)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("[CONFIG] ContVAR Phase 1 DMS Fine-Tuning (3-Head Multi-Scale Encoder)")
    print("=" * 78)
    print(f"[INFO] Device               : {device}")
    print(f"[INFO] Phase 0 init ckpt    : {Path(args.backbone).resolve()}")
    print(f"[INFO] DMS triplet JSON     : {Path(args.triplet_json).resolve()}")
    print(f"[INFO] DMS split JSON       : {Path(args.split_json).resolve()}")
    print(f"[INFO] DMS reference CSV    : {Path(args.reference_csv).resolve() if args.reference_csv else None}")
    print(f"[INFO] DMS proteins CSV     : {Path(args.proteins_csv).resolve() if args.proteins_csv else None}")
    print(f"[INFO] Output checkpoint dir: {out_dir.resolve()}")
    print(f"[INFO] Window head enabled  : {use_window_head} (k={args.window_k} -> {W} residues [p-{args.window_k}..p+{args.window_k}], center included)")
    print(f"[INFO] Window pooling mode  : {args.window_pool}" + (f" (tau={args.window_tau})" if args.window_pool == "distance" else ""))
    print(f"[INFO] Best ckpt criterion  : {args.select_by}")
    print("=" * 78)

    from pair_attention_data import sha, write_json
    original_split = args.split_json
    if args.strict_dms_split:
        from pair_attention_data import load_dms
        load_dms(args.triplet_json, args.split_json, args.reference_csv, args.proteins_csv,
                 out_dir / "dms_audit")
        args.split_json = str(out_dir / "dms_audit" / "canonical_dms_split.json")
    args.training_provenance = {
        key: sha(path) for key, path in {
            "phase0_checkpoint": args.backbone, "triplet_json": args.triplet_json,
            "declared_split": original_split, "effective_split": args.split_json,
            "reference_csv": args.reference_csv, "proteins_csv": args.proteins_csv,
        }.items() if path
    }
    families, skipped = build_phase1_families(
        args.triplet_json,
        args.reference_csv,
        args.split_json,
        args.limit_families,
        proteins_csv=args.proteins_csv,
    )
    print(f"[INFO] Phase1 families loaded: {len(families)}")
    if skipped:
        print(f"[WARN] Skipped families: {len(skipped)}")

    train_ds = DMSTripletSequenceDataset(families, seed=args.seed if args.seed is not None else 42)
    val_records = build_validation_records(families)
    print(f"[INFO] Train triplets: {len(train_ds)}")
    print(f"[INFO] Val records   : {len(val_records)}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_triplets
    )

    esm_model, alphabet = load_phase0_backbone(
        args.backbone, args.esm_model, "cpu", args.last_trainable_layers, args.finetune_mode
    )
    args.adaptation_config = configure_adaptation(esm_model.cpu(), args)
    esm_model.to(device)
    write_json(out_dir / "training_config.json", vars(args))
    global_head = ProjectionHead(esm_model.embed_dim, args.out_dim, deep=True).to(device)
    local_head = ProjectionHead(esm_model.embed_dim, args.out_dim, deep=False).to(device)
    window_head = ProjectionHead(esm_model.embed_dim, args.out_dim, deep=False).to(device) if use_window_head else None

    backbone_params = [p for p in esm_model.parameters() if p.requires_grad]
    n_total_esm = sum(p.numel() for p in esm_model.parameters())
    n_train_esm = sum(p.numel() for p in backbone_params)
    n_head_g = sum(p.numel() for p in global_head.parameters())
    n_head_l = sum(p.numel() for p in local_head.parameters())
    n_head_w = sum(p.numel() for p in window_head.parameters()) if window_head is not None else 0

    if use_window_head:
        offsets_demo = torch.arange(-args.window_k, args.window_k + 1, dtype=torch.float32)
        if args.window_pool == "mean":
            w_demo = torch.full_like(offsets_demo, 1.0 / len(offsets_demo))
        else:
            w_demo = torch.exp(-offsets_demo.abs() / max(args.window_tau, 1e-4))
            w_demo = w_demo / w_demo.sum()
        w_str = ", ".join(f"{int(o):+d}:{w:.3f}" for o, w in zip(offsets_demo, w_demo))
    else:
        w_str = "DISABLED"

    print("-" * 78)
    print("[ARCHITECTURE & LOSS VALIDATION SUMMARY]")
    print(f"  * Backbone       : {args.esm_model} | Total params: {n_total_esm:,} | Trainable ({args.finetune_mode}): {n_train_esm:,}")
    print(f"  * Head 1 (Global): MLP(1280->256->256->256, L2-norm) [{n_head_g:,} params] | Loss: TripletMarginLoss(margin={args.margin})")
    print(f"  * Head 2 (Mut)   : MLP(1280->256->256, L2-norm)      [{n_head_l:,} params] | Loss: PairwiseContrastive(margin={args.margin}) on pos")
    if window_head is not None:
        print(f"  * Head 3 (Window): MLP(1280->256->256, L2-norm)      [{n_head_w:,} params] | Loss: PairwiseContrastive(margin={args.margin}) on [pos-{args.window_k}..pos+{args.window_k}]")
        print(f"  * Window Weights : [{w_str}] (center mutation at offset +0 INCLUDED)")
        print("  * Total Loss     : (Loss_global + Loss_mut + Loss_window) / 3.0")
    else:
        print("  * Head 3 (Window): DISABLED")
        print("  * Total Loss     : (Loss_global + Loss_mut) / 2.0")
    print(f"  * Best Checkpoint: selected by '{args.select_by}' -> saved to {out_dir / 'phase1_backbone_best.pt'}")
    print("-" * 78)
    first_batch_logged = False
    param_groups = [
        {"params": backbone_params, "lr": args.lr_backbone},
        {"params": global_head.parameters(), "lr": args.lr_global_head},
        {"params": local_head.parameters(), "lr": args.lr_local_head},
    ]
    if window_head is not None:
        param_groups.append({"params": window_head.parameters(), "lr": args.lr_window_head})

    optimizer = torch.optim.AdamW(param_groups)
    triplet_loss_fn = nn.TripletMarginLoss(margin=args.margin, p=2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.min_lr
    )

    use_wandb = HAS_WANDB and not args.no_wandb
    if use_wandb:
        wandb.init(
            project=args.project_name,
            name=args.run_name,
            config={
                **vars(args),
                "window_size": W,
                "center_mutation_included_in_window": True,
                "task": "DMS-based 3-scale encoder adaptation (Global + Mut-Site + Local Window)",
                "encoder_label": f"Phase 0 (GO) -> Phase 1 (DMS, win={W}, pool={args.window_pool}, adaptation={args.finetune_mode})",
                "trainable_backbone_parameters": n_train_esm,
                "total_backbone_parameters": n_total_esm,
            },
        )

    best_score = -float("inf")
    best_global_auroc = -float("inf")
    best_epoch = 0
    best_backbone_path = out_dir / "phase1_backbone_best.pt"
    best_full_path = out_dir / "phase1_full_best.pt"
    best_global_backbone_path = out_dir / "phase1_backbone_best_global_auroc.pt"

    for epoch in range(1, args.epochs + 1):
        esm_model.train()
        global_head.train()
        local_head.train()
        if window_head is not None:
            window_head.train()

        total_loss = total_loss_g = total_loss_l = total_loss_w = 0.0
        total_easy_g = total_semi_hard_g = total_hard_g = 0
        total_easy_l = total_semi_hard_l = total_hard_l = 0
        total_easy_w = total_semi_hard_w = total_hard_w = 0
        total_emb_std = 0.0
        n_batches = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}", leave=False):
            wt_seqs = batch["wt_sequence"]
            pos_seqs = batch["pos_sequence"]
            neg_seqs = batch["neg_sequence"]
            pos_positions = batch["pos_position"]
            neg_positions = batch["neg_position"]

            pooled, residues = encode_sequences(
                esm_model,
                alphabet,
                wt_seqs + pos_seqs + neg_seqs,
                device,
                args.max_seq_len,
            )
            B = len(wt_seqs)
            wt_pooled, pos_pooled, neg_pooled = pooled[:B], pooled[B:2*B], pooled[2*B:]
            wt_residues, pos_residues, neg_residues = residues[:B], residues[B:2*B], residues[2*B:]

            # 1. Global Head (Triplet Loss)
            z_wt_g = global_head(wt_pooled)
            z_pos_g = global_head(pos_pooled)
            z_neg_g = global_head(neg_pooled)
            loss_g = triplet_loss_fn(z_wt_g, z_pos_g, z_neg_g)

            # 2. Mutation-Site Head (Pairwise Contrastive Loss)
            z_wt_pos_l, z_pos_l, z_wt_neg_l, z_neg_l = gather_local_pairs(
                local_head, wt_residues, pos_residues, neg_residues, pos_positions, neg_positions
            )
            loss_l = local_contrastive_loss(
                z_wt_pos_l, z_pos_l, z_wt_neg_l, z_neg_l, args.margin, fallback_device=wt_pooled.device
            )

            # 3. Local Context Window Head (Pairwise Contrastive Loss on [p-k..p+k])
            if window_head is not None:
                z_wt_pos_w, z_pos_w, z_wt_neg_w, z_neg_w = gather_window_pairs(
                    window_head,
                    wt_residues,
                    pos_residues,
                    neg_residues,
                    pos_positions,
                    neg_positions,
                    window_k=args.window_k,
                    window_pool=args.window_pool,
                    window_tau=args.window_tau,
                )
                loss_w = local_contrastive_loss(
                    z_wt_pos_w, z_pos_w, z_wt_neg_w, z_neg_w, args.margin, fallback_device=wt_pooled.device
                )
                loss = (loss_g + loss_l + loss_w) / 3.0
            else:
                z_wt_pos_w = z_pos_w = z_wt_neg_w = z_neg_w = None
                loss_w = torch.tensor(0.0, device=wt_pooled.device)
                loss = (loss_g + loss_l) / 2.0

            if not first_batch_logged:
                print(
                    f"[SANITY CHECK — First Training Batch]\n"
                    f"  batch_size={B} | wt_pooled={tuple(wt_pooled.shape)} | z_wt_g={tuple(z_wt_g.shape)}\n"
                    f"  z_wt_pos_l={tuple(z_wt_pos_l.shape) if z_wt_pos_l is not None else None} | "
                    f"z_wt_pos_w={tuple(z_wt_pos_w.shape) if z_wt_pos_w is not None else None}\n"
                    f"  initial losses -> G={loss_g.item():.4f}, L={loss_l.item():.4f}, W={loss_w.item():.4f}, Total={loss.item():.4f}"
                )
                first_batch_logged = True

            with torch.no_grad():
                d_ap_g = torch.sqrt(((z_wt_g - z_pos_g) ** 2).sum(dim=-1) + 1e-8)
                d_an_g = torch.sqrt(((z_wt_g - z_neg_g) ** 2).sum(dim=-1) + 1e-8)
                easy_g_b = int((d_an_g >= d_ap_g + args.margin).sum())
                hard_g_b = int((d_an_g <= d_ap_g).sum())
                total_easy_g += easy_g_b
                total_hard_g += hard_g_b
                total_semi_hard_g += B - easy_g_b - hard_g_b

                easy_l_b, semi_l_b, hard_l_b = _count_pairwise_hardness(
                    z_wt_pos_l, z_pos_l, z_wt_neg_l, z_neg_l, args.margin
                )
                total_easy_l += easy_l_b
                total_semi_hard_l += semi_l_b
                total_hard_l += hard_l_b

                if window_head is not None:
                    easy_w_b, semi_w_b, hard_w_b = _count_pairwise_hardness(
                        z_wt_pos_w, z_pos_w, z_wt_neg_w, z_neg_w, args.margin
                    )
                    total_easy_w += easy_w_b
                    total_semi_hard_w += semi_w_b
                    total_hard_w += hard_w_b

                all_g_emb = torch.cat([z_wt_g, z_pos_g, z_neg_g], dim=0)
                total_emb_std += float(all_g_emb.std(dim=0).mean())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_loss_g += loss_g.item()
            total_loss_l += loss_l.item()
            total_loss_w += loss_w.item()
            n_batches += 1

        avg_loss = total_loss / max(1, n_batches)
        avg_loss_g = total_loss_g / max(1, n_batches)
        avg_loss_l = total_loss_l / max(1, n_batches)
        avg_loss_w = total_loss_w / max(1, n_batches)
        avg_emb_std = total_emb_std / max(1, n_batches)
        lr_global = optimizer.param_groups[1]["lr"]
        lr_local = optimizer.param_groups[2]["lr"]
        lr_window = optimizer.param_groups[3]["lr"] if window_head is not None else 0.0

        val_metrics = evaluate_phase1(
            esm_model,
            alphabet,
            global_head,
            local_head,
            window_head,
            val_records,
            device,
            args.max_seq_len,
            args.batch_size,
            args.margin,
            window_k=args.window_k,
            window_pool=args.window_pool,
            window_tau=args.window_tau,
        )

        if args.select_by == "auroc_mean3":
            val_score = val_metrics.get("auroc_mean3", 0.0)
        elif args.select_by == "auroc_g":
            val_score = val_metrics.get("auroc_g", 0.0)
        else:
            val_score = -val_metrics.get("val_loss", 0.0)

        print(
            f"[EPOCH {epoch:02d}/{args.epochs}] "
            f"loss={avg_loss:.4f} (G={avg_loss_g:.4f}, L={avg_loss_l:.4f}, W={avg_loss_w:.4f}) | "
            f"val_auroc: G={val_metrics.get('auroc_g', 0.):.4f} "
            f"L={val_metrics.get('auroc_l', 0.):.4f} "
            f"W={val_metrics.get('auroc_w', 0.):.4f} "
            f"Mean3={val_metrics.get('auroc_mean3', 0.):.4f}"
        )

        scheduler.step()

        if use_wandb:
            log_dict = {
                "epoch": epoch,
                "train/loss": avg_loss,
                "train/loss_g": avg_loss_g,
                "train/loss_l": avg_loss_l,
                "train/loss_w": avg_loss_w,
                "train/easy_g": total_easy_g,
                "train/semi_hard_g": total_semi_hard_g,
                "train/hard_g": total_hard_g,
                "train/easy_l": total_easy_l,
                "train/semi_hard_l": total_semi_hard_l,
                "train/hard_l": total_hard_l,
                "train/easy_w": total_easy_w,
                "train/semi_hard_w": total_semi_hard_w,
                "train/hard_w": total_hard_w,
                "train/emb_std": avg_emb_std,
                "train/lr_backbone": optimizer.param_groups[0]["lr"],
                "train/lr_global": lr_global,
                "train/lr_local": lr_local,
                "train/lr_window": lr_window,
            }
            for k_m, v_m in val_metrics.items():
                log_dict[f"val/{k_m}"] = v_m
            wandb.log(log_dict)

        latest_backbone_path = out_dir / "phase1_backbone_latest.pt"
        latest_full_path = out_dir / "phase1_full_latest.pt"
        save_phase1_checkpoint(latest_backbone_path, esm_model, global_head, local_head, window_head, args, epoch, val_metrics)
        save_phase1_checkpoint(latest_full_path, esm_model, global_head, local_head, window_head, args, epoch, val_metrics)

        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch
            save_phase1_checkpoint(best_backbone_path, esm_model, global_head, local_head, window_head, args, epoch, val_metrics)
            save_phase1_checkpoint(best_full_path, esm_model, global_head, local_head, window_head, args, epoch, val_metrics)
            print(
                f"[SAVE] New best Phase1 checkpoint -> {best_backbone_path} "
                f"({args.select_by}={best_score:.4f} at epoch {epoch})"
            )

        val_auroc_g = val_metrics.get("auroc_g", 0.0)
        if val_auroc_g > best_global_auroc:
            best_global_auroc = val_auroc_g
            save_phase1_checkpoint(best_global_backbone_path, esm_model, global_head, local_head, window_head, args, epoch, val_metrics)

    if use_wandb:
        wandb.finish()

    summary = {
        "adaptation": args.adaptation_config,
        "training_provenance": args.training_provenance,
        "seed": args.seed,
        "select_by": args.select_by,
        "best_val_score": best_score,
        "best_val_auroc_g": best_global_auroc,
        "best_epoch": best_epoch,
        "window_k": args.window_k,
        "window_size": W,
        "center_mutation_included_in_window": True,
        "window_pool": args.window_pool,
        "window_tau": args.window_tau,
        "best_backbone": str(best_backbone_path),
        "best_full": str(best_full_path),
        "best_global_auroc_backbone": str(best_global_backbone_path),
        "train_triplets": len(train_ds),
        "val_records": len(val_records),
    }
    with open(out_dir / "phase1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] Phase 1 fine-tuning complete. Summary written to {out_dir / 'phase1_summary.json'}")


if __name__ == "__main__":
    main()
