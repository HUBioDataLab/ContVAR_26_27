#!/usr/bin/env python3
"""
Extract paired multi-scale sequence embeddings (Global + Mutation-Site + Local Context Window)
from the ContVAR ESM-2 sequence encoder backbone for both single and combinatorial (V5) variants.

WT and VAR use one shared, explicit crop plan. Long-protein WT keys include
crop context; a protein-only WT global key is never reused across crops.
Use the emitted *_lookup.tsv rather than reconstructing keys from protein IDs.
Combinatorial outputs retain mean summaries, per_site arrays and masks.
Distant sites use matched multiple crops; they do not capture cross-crop epistasis.
Old H5s cannot be resumed under this protocol. Use repair_paired_embeddings.py
for a separate incremental repair with the existing trained checkpoint.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
try:
    from tqdm import tqdm
except ImportError:  # Planning/auditing also works in minimal decoder environments.
    def tqdm(iterable, **kwargs):
        return iterable

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from phase_2_decoder.config import pick_device


def load_esm2_model(model_name):
    from phase_2_decoder.build_embeddings import load_esm2_model as loader
    return loader(model_name)


def load_backbone_if_given(model, backbone, device):
    from phase_2_decoder.build_embeddings import load_backbone_if_given as loader
    return loader(model, backbone, device)

SNP_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")
SPLITS = ("train", "val", "test")
FAMILIES = ("easy", "hard")


def parse_single_snp(snp: str) -> tuple[str, int, str] | None:
    m = SNP_RE.match(str(snp).strip())
    if m is None:
        return None
    return m.group(1), int(m.group(2)), m.group(3)


def parse_mutation_spec(mut_str: str) -> list[tuple[str, int, str]] | None:
    """Parse single ('S176A') or semicolon-separated combinatorial ('Y2545A;K2548S;K2549A') mutations."""
    parts = [p.strip() for p in str(mut_str).split(";") if p.strip()]
    if not parts:
        return None
    parsed = []
    for p in parts:
        item = parse_single_snp(p)
        if item is None or item[1] < 1 or any(old[1] == item[1] for old in parsed):
            return None
        parsed.append(item)
    return parsed


def load_sequences(path: str) -> dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        return {k: str(v) for k, v in raw.items()}
    return {e["Entry"]: e["Sequence"] for e in raw if e.get("Entry") and e.get("Sequence")}


def apply_mutations(seq: str, mut_list: list[tuple[str, int, str]]) -> str:
    """Apply one or multiple 1-based amino acid substitutions simultaneously."""
    seq_chars = list(seq)
    for _, pos, mut_aa in mut_list:
        seq_chars[pos - 1] = mut_aa
    return "".join(seq_chars)


def positions_fit_in_single_crop(positions: list[int], max_len: int, k: int) -> bool:
    if not positions:
        return True
    span = (max(positions) + k) - max(1, min(positions) - k) + 1
    return span <= max_len


def crop_sequence_around_positions(
    seq: str, positions: list[int], max_len: int, center_long: bool
) -> tuple[str, int]:
    """Return (cropped_seq, offset_0based) where 1-based original pos maps to pos - offset_0based."""
    L = len(seq)
    if L <= max_len or not center_long:
        return seq[:max_len], 0
    center = int(round((min(positions) + max(positions)) / 2.0))
    half = max_len // 2
    start = max(0, min(center - 1 - half, L - max_len))
    return seq[start : start + max_len], start


def extract_window_from_tokens(
    token_emb_i: torch.Tensor,
    eff_len: int,
    local_pos_1based: int,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Slice [2k+1, D] centered at 1-based `local_pos_1based` from `token_emb_i` ([L_pad+2, D]).
    token_emb_i has BOS at index 0, residues at 1..eff_len, and EOS at eff_len+1.
    """
    D = token_emb_i.shape[-1]
    W = 2 * k + 1
    win = np.zeros((W, D), dtype=np.float32)
    mask = np.zeros((W,), dtype=bool)

    for offset in range(-k, k + 1):
        res_idx = local_pos_1based + offset
        w_idx = offset + k
        if 1 <= res_idx <= eff_len:
            win[w_idx] = token_emb_i[res_idx].numpy()
            mask[w_idx] = True

    return win, mask


def masked_mean_windows(windows: np.ndarray, masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute position-wise masked mean across m windows of shape [m, W, D] with masks [m, W].
    Returns (mean_window [W, D], combined_mask [W]).
    """
    if windows.shape[0] == 1:
        return windows[0], masks[0]
    m_float = masks.astype(np.float32)[:, :, None]  # [m, W, 1]
    denom = np.clip(m_float.sum(axis=0), 1.0, None)  # [W, 1]
    mean_win = (windows.astype(np.float32) * m_float).sum(axis=0) / denom
    combined_mask = masks.any(axis=0)
    return mean_win, combined_mask


def forward_multiscale_batch(
    model,
    batch_converter,
    alphabet,
    batch_items: list[tuple[str, str, list[int]]],
    device: torch.device,
    max_len: int,
    k: int,
    center_long: bool = False,
    crop_ranges: list[tuple[int, int]] | None = None,
):
    """
    Run ESM-2 forward pass and return:
      - pooled_global: [B, D] float32 numpy array
      - mut_sites:     list of [n_pos_i, D] float32 numpy arrays
      - windows:       list of [n_pos_i, 2k+1, D] float32 numpy arrays
      - masks:         list of [n_pos_i, 2k+1] bool numpy arrays
    """
    assert alphabet.prepend_bos and alphabet.append_eos, (
        "ESM alphabet must have prepend_bos and append_eos enabled."
    )

    if crop_ranges is None:
        cropped_info = [
            crop_sequence_around_positions(seq, positions, max_len, center_long)
            for _, seq, positions in batch_items
        ]
    else:
        if len(crop_ranges) != len(batch_items):
            raise ValueError("One explicit crop range is required for each batch item")
        cropped_info = []
        for (_, seq, positions), (start, end) in zip(batch_items, crop_ranges):
            if not (0 <= start < end <= len(seq) and end - start <= max_len):
                raise ValueError(f"Invalid explicit crop: {(start, end)}")
            if not all(start < pos <= end for pos in positions):
                raise ValueError("A requested mutation is outside its explicit crop")
            cropped_info.append((seq[start:end], start))
    labeled = [(key, c_seq) for (key, _, _), (c_seq, _) in zip(batch_items, cropped_info)]

    _, _, tokens = batch_converter(labeled)
    tokens = tokens.to(device)

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        results = model(tokens, repr_layers=[model.num_layers], return_contacts=False)
    token_emb = results["representations"][model.num_layers].float().cpu()

    tokens_cpu = tokens.cpu()
    padding_mask = (tokens_cpu != alphabet.padding_idx).float()
    padding_mask[:, 0] = 0.0
    lengths = (tokens_cpu != alphabet.padding_idx).sum(dim=1)
    padding_mask[torch.arange(tokens_cpu.shape[0]), lengths - 1] = 0.0
    mask_3d = padding_mask.unsqueeze(-1)
    pooled_global = ((token_emb * mask_3d).sum(dim=1) / mask_3d.sum(dim=1).clamp(min=1.0)).numpy()

    mut_sites, windows, masks = [], [], []
    for i, ((key, _, positions), (c_seq, offset)) in enumerate(zip(batch_items, cropped_info)):
        eff_len = len(c_seq)
        m_list, w_list, k_list = [], [], []
        for p in positions:
            local_p = p - offset
            if not (1 <= local_p <= eff_len):
                raise ValueError(
                    f"{key}: pos={p} (local={local_p}) outside effective sequence length {eff_len}."
                )
            m_list.append(token_emb[i, local_p, :].numpy())
            w_arr, m_arr = extract_window_from_tokens(token_emb[i], eff_len, local_p, k)
            w_list.append(w_arr)
            k_list.append(m_arr)

        mut_sites.append(np.stack(m_list, axis=0))
        windows.append(np.stack(w_list, axis=0))
        masks.append(np.stack(k_list, axis=0))

    return pooled_global, mut_sites, windows, masks


def collect_jobs(dataset_dir: Path, sequences: dict[str, str], max_seq_len: int, center_long: bool):
    """
    Scan V4 or V5 split TSV files and build:
      - wt_jobs        : {protein_id: sorted[unique_positions]}
      - wt_combo_groups: {protein_id: set of tuple(positions) for combinatorial rows}
      - var_jobs       : [(var_key, protein_id, mut_str, [(wt_aa, pos, mut_aa), ...])]
      - audit_stats    : detailed counters for logging & validation
    """
    from collections import Counter

    wt_pos = defaultdict(set)
    wt_combos = defaultdict(set)
    var = {}

    tsv_files = []
    for fam in FAMILIES:
        for split in SPLITS:
            p1 = dataset_dir / f"{fam}_{split}.tsv"
            p2 = dataset_dir / f"stage1_{fam}_{split}.tsv"
            if p1.exists():
                tsv_files.append(p1)
            elif p2.exists():
                tsv_files.append(p2)

    if not tsv_files:
        raise FileNotFoundError(f"No split TSV files found under {dataset_dir}")

    total_rows = 0
    kept_rows = 0
    bad_notation_rows = 0
    missing_seq_rows = 0
    missing_proteins = set()
    all_dataset_proteins = set()
    mismatch_rows = 0
    dropped_long_rows = 0
    centered_long_rows = 0
    row_mut_counts = Counter()

    for tsv_path in tsv_files:
        with open(tsv_path, "r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            has_mutations_col = "mutations" in (reader.fieldnames or [])
            for row in reader:
                total_rows += 1
                pid = row["protein_id"]
                all_dataset_proteins.add(pid)
                mut_str = (row.get("mutations") or row.get("snp") or "").strip() if has_mutations_col else row["snp"].strip()
                parsed_list = parse_mutation_spec(mut_str)
                if parsed_list is None:
                    bad_notation_rows += 1
                    continue
                if pid not in sequences:
                    missing_seq_rows += 1
                    missing_proteins.add(pid)
                    continue
                seq = sequences[pid]
                if any(pos > len(seq) or seq[pos - 1] != wt_aa for wt_aa, pos, _ in parsed_list):
                    mismatch_rows += 1
                    continue
                if any(pos > max_seq_len for _, pos, _ in parsed_list):
                    if not center_long:
                        dropped_long_rows += 1
                        continue
                    centered_long_rows += 1

                kept_rows += 1
                positions = [pos for _, pos, _ in parsed_list]
                row_mut_counts[len(positions)] += 1
                for pos in positions:
                    wt_pos[pid].add(pos)
                if len(positions) > 1:
                    wt_combos[pid].add(tuple(positions))

                var_key = f"{pid}_{mut_str}"
                var[var_key] = (pid, mut_str, parsed_list)

    wt_jobs = {p: sorted(s) for p, s in wt_pos.items()}
    var_jobs = [(k, v[0], v[1], v[2]) for k, v in sorted(var.items())]
    var_mut_counts = Counter(len(v[3]) for v in var_jobs)

    audit_stats = {
        "tsv_files": [p.name for p in tsv_files],
        "total_rows": total_rows,
        "kept_rows": kept_rows,
        "all_dataset_proteins": len(all_dataset_proteins),
        "missing_proteins_count": len(missing_proteins),
        "missing_proteins_sample": sorted(missing_proteins)[:10],
        "missing_seq_rows": missing_seq_rows,
        "bad_notation_rows": bad_notation_rows,
        "mismatch_rows": mismatch_rows,
        "dropped_long_rows": dropped_long_rows,
        "centered_long_rows": centered_long_rows,
        "row_mut_counts": dict(sorted(row_mut_counts.items())),
        "var_mut_counts": dict(sorted(var_mut_counts.items())),
    }
    return wt_jobs, wt_combos, var_jobs, audit_stats


def _existing_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with h5py.File(path, "r") as h5:
        return set(h5.keys())


def _write(h5_or_grp, key: str, arr: np.ndarray):
    if key in h5_or_grp:
        del h5_or_grp[key]
    h5_or_grp.create_dataset(key, data=arr)


def main():
    repo_root = THIS_DIR.parents[1]
    p = argparse.ArgumentParser(
        description="Extract Global + Mutation-Site + Unpooled Local Window embeddings (Single & V5 Combinatorial)"
    )
    p.add_argument(
        "--out_prefix",
        default=str(repo_root / "data" / "embeddings" / "phase3_seq_phase1"),
        help="Output prefix -> writes {prefix}_global.h5, {prefix}_local.h5, {prefix}_window.h5",
    )
    p.add_argument(
        "--dataset_dir",
        default=str(repo_root / "data" / "splits" / "multiclass"),
        help="Directory containing {easy,hard}_{train,val,test}.tsv (supports both V4 and V5 combinatorial TSVs)",
    )
    p.add_argument(
        "--sequences_json",
        default=str(repo_root / "data" / "sequences" / "uniprot_dict.json"),
    )
    p.add_argument(
        "--esm_model",
        default="esm2_t33_650M_UR50D",
        choices=["esm2_t6_8M_UR50D", "esm2_t12_35M_UR50D", "esm2_t30_150M_UR50D", "esm2_t33_650M_UR50D"],
    )
    p.add_argument(
        "--backbone",
        default=None,
        help="Path to fine-tuned encoder checkpoint (.pt containing esm_state_dict).",
    )
    p.add_argument(
        "--allow_raw_esm",
        action="store_true",
        help="Explicitly allow running without a fine-tuned --backbone checkpoint.",
    )
    p.add_argument(
        "--window_k",
        type=int,
        default=16,
        help="Half-window radius k around mutation site -> extracts [2k+1, D] (default: 16 -> 33 residues)",
    )
    p.add_argument(
        "--window_dtype",
        choices=["float16", "float32"],
        default="float16",
        help="Storage dtype for _window.h5 (float16 is ~5-8 GB, float32 is ~10-16 GB for k=16)",
    )
    p.add_argument(
        "--center_long_sequences",
        action="store_true",
        help="If set, crop sequences > max_seq_len centered on the mutation(s) instead of dropping pos > 1022",
    )
    p.add_argument("--jobs", choices=["wt", "variant", "both"], default="both")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--max_seq_len", type=int, default=1022)
    p.add_argument("--cuda", default=None)
    p.add_argument("--limit", type=int, default=None, help="Limit variant pairs for an incomplete smoke test")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--prepared_dir", default=None,
                   help="Optional existing prepared TSVs to rebind to the new paired lookup keys")
    p.add_argument("--prepared_out_dir", default=None,
                   help="NEW directory for rebound prepared TSVs (default: {out_prefix}_prepared)")
    args = p.parse_args()

    if not args.backbone and not args.allow_raw_esm:
        raise SystemExit(
            "[ERROR] --backbone checkpoint was not provided! "
            "Pass --backbone /path/to/phase1_backbone_best.pt (or --allow_raw_esm if intentional)."
        )
    if args.backbone and not Path(args.backbone).is_file():
        raise SystemExit(f"[ERROR] --backbone checkpoint not found: {args.backbone}")
    if not Path(args.sequences_json).is_file():
        raise SystemExit(f"[ERROR] --sequences_json not found: {args.sequences_json}")
    if not Path(args.dataset_dir).is_dir():
        raise SystemExit(f"[ERROR] --dataset_dir not found: {args.dataset_dir}")

    # The paired implementation owns crop planning, context-specific keys,
    # provenance, resumability and the decoder lookup manifest.
    from paired_embeddings import run_main
    run_main(args)


if __name__ == "__main__":
    main()
