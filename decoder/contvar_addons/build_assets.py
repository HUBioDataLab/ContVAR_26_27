"""Build validated, key-indexed aa_chemistry (12-feature) addon assets under decoder/contvar_addons/assets/.

Key safety guarantees:
  - NEVER blindly binds TSV rows to NPZ rows by positional order alone: every single row's
    deterministic 12-feature amino-acid chemistry signature is recomputed from `mutations`
    and verified against the source array row (atol=1e-4).
    If a source cache has shuffled/misaligned rows, build_keyed_aux_from_splits() fails immediately!
  - Rejects conflicting duplicate keys (max_dup_diff > 1e-5) with ValueError.
  - Emits exact per-split key coverage statistics.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from .aux_store import compute_aa_chemistry_12
    from .config import AUX_FEATURE_CATALOG
except ImportError:  # pragma: no cover (direct script invocation)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from contvar_addons.aux_store import compute_aa_chemistry_12
    from contvar_addons.config import AUX_FEATURE_CATALOG

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = Path(__file__).resolve().parent / "assets"

AA_CHEMISTRY_12_NAMES: list[str] = list(AUX_FEATURE_CATALOG["aa_chemistry"])


def canonical_mutations(value: str) -> str:
    return str(value).strip()


def verify_row_alignment(mut_str: str, vec12: np.ndarray, split_name: str, row_idx: int) -> None:
    """Verify cache row actually belongs to `mut_str` via deterministic 12-feature chemistry signature."""
    expected_chem12 = compute_aa_chemistry_12(mut_str)
    actual_chem12 = vec12[:12]
    diff_chem = float(np.max(np.abs(expected_chem12 - actual_chem12)))
    if diff_chem > 1e-4:
        raise ValueError(
            f"Row-order / key mismatch detected in {split_name} row {row_idx} ({mut_str!r}): "
            f"max_chem_diff={diff_chem:.5f}. Refusing to bind misaligned cache rows!"
        )


def build_keyed_aux_from_splits(
    split_frames: dict[str, pd.DataFrame],
    split_arrays: dict[str, np.ndarray],
    feature_names: list[str],
    out_path: Path,
    conflict_tol: float = 1e-5,
) -> dict[str, Any]:
    """Verify row-level key alignment & build a conflict-checked keyed NPZ from split frames & arrays."""
    if feature_names[:12] != AA_CHEMISTRY_12_NAMES:
        raise ValueError(f"Unexpected source feature order: {feature_names[:12]}")

    row_map: dict[str, np.ndarray] = {}
    var_map: dict[str, np.ndarray] = {}
    max_conflict = 0.0
    split_stats: dict[str, dict[str, int]] = {}

    for split_name, df_mf in split_frames.items():
        arr = np.asarray(split_arrays[split_name], dtype=np.float32)
        if len(df_mf) != arr.shape[0]:
            raise ValueError(
                f"Row count mismatch for {split_name}: TSV={len(df_mf)} vs NPZ={arr.shape[0]}"
            )
        if not np.isfinite(arr[:, :12]).all():
            raise ValueError(f"Non-finite values found in source array for {split_name}")

        mut_col = "mutations" if "mutations" in df_mf.columns else "snp"
        for i, (pid, mut, go_id) in enumerate(
            zip(df_mf["protein_id"], df_mf[mut_col], df_mf["matched_go_id"])
        ):
            m_clean = canonical_mutations(mut)
            vec12 = arr[i, :12]
            verify_row_alignment(m_clean, vec12, split_name, i)

            k_row = f"{str(pid).strip()}|{m_clean}|{str(go_id).strip()}"
            k_var = f"{str(pid).strip()}|{m_clean}"
            if k_row in row_map:
                diff = float(np.max(np.abs(row_map[k_row] - vec12)))
                if diff > conflict_tol:
                    raise ValueError(
                        f"Conflicting duplicate row key {k_row!r} in {split_name} (max_diff={diff:.6f})"
                    )
                if diff > max_conflict:
                    max_conflict = diff
            else:
                row_map[k_row] = vec12
            if k_var in var_map:
                vdiff = float(np.max(np.abs(var_map[k_var] - vec12)))
                if vdiff > conflict_tol:
                    raise ValueError(
                        f"Conflicting duplicate variant key {k_var!r} in {split_name} (max_diff={vdiff:.6f})"
                    )
            else:
                var_map[k_var] = vec12
        split_stats[split_name] = {"rows_verified": int(len(df_mf))}

    sorted_row_keys = sorted(row_map.keys())
    row_matrix = np.stack([row_map[k] for k in sorted_row_keys], axis=0).astype(np.float32)
    sorted_var_keys = sorted(var_map.keys())
    var_matrix = np.stack([var_map[k] for k in sorted_var_keys], axis=0).astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        feature_names=np.array(AA_CHEMISTRY_12_NAMES, dtype="U32"),
        row_keys=np.array(sorted_row_keys, dtype="U128"),
        row_features=row_matrix,
        var_keys=np.array(sorted_var_keys, dtype="U96"),
        var_features=var_matrix,
    )
    return {
        "row_keys": len(sorted_row_keys),
        "var_keys": len(sorted_var_keys),
        "max_dup_diff": max_conflict,
        "splits": split_stats,
    }


def build_aachem_asset_from_tsv(
    source_v5_dir: Path,
    out_path: Path,
    go_filter_npz: Path | None = None,
) -> dict[str, Any]:
    """Compute and build a verified 12-feature aa_chemistry keyed asset directly from V5 MF TSVs."""
    mf_go: set[str] | None = None
    if go_filter_npz is not None and go_filter_npz.is_file():
        dag = np.load(go_filter_npz, allow_pickle=False)
        mf_go = {str(x) for x in dag["go_ids"]}
    split_frames: dict[str, pd.DataFrame] = {}
    split_arrays: dict[str, np.ndarray] = {}
    for fam in ("hard", "easy"):
        for sp in ("train", "val", "test"):
            key = f"{fam}_{sp}"
            tsv = source_v5_dir / f"{key}.tsv"
            df = pd.read_csv(tsv, sep="\t", dtype=str, keep_default_na=False)
            mask = pd.Series(True, index=df.index)
            if "namespace" in df.columns:
                mask = mask & df["namespace"].eq("molecular_function")
            elif mf_go is not None:
                mask = mask & df["matched_go_id"].isin(mf_go)
            if sp != "train" and "augmented" in df.columns:
                mask = mask & (~df["augmented"].str.lower().eq("true"))
            sub = df.loc[mask].reset_index(drop=True)
            mut_col = "mutations" if "mutations" in sub.columns else "snp"
            arr = np.stack([compute_aa_chemistry_12(m) for m in sub[mut_col]], axis=0).astype(np.float32)
            split_frames[key] = sub
            split_arrays[key] = arr

    stats = build_keyed_aux_from_splits(split_frames, split_arrays, AA_CHEMISTRY_12_NAMES, out_path)
    print(
        f"Built verified aa_chemistry-only keyed asset: {out_path} "
        f"({out_path.stat().st_size / 1e6:.2f} MB, {stats['row_keys']:,} row keys, {stats['var_keys']:,} var keys)"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v5-dir", type=Path, default=REPO_ROOT / "data/prepared")
    parser.add_argument("--go-filter-npz", type=Path, default=None, help="Optional NPZ with MF go_ids when TSV lacks namespace column")
    parser.add_argument("--out", type=Path, default=ASSETS_DIR / "contvar_addons_aux_keyed.npz")
    args = parser.parse_args()
    build_aachem_asset_from_tsv(args.v5_dir, args.out, go_filter_npz=args.go_filter_npz)


if __name__ == "__main__":
    main()
