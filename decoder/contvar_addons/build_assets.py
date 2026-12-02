"""Build compact, key-indexed addon assets under decoder/contvar_addons/assets/.

Produces three self-contained, split-independent NPZ files:
  1. contvar_addons_aux_keyed.npz
     - Keyed by canonical "protein_id|mutations|matched_go_id" (39 split-invariant features)
     - Plus variant-level fallback "protein_id|mutations" (27 GO-independent features)
     - Covers 100.00% of both V5 Full and canonical first1022 (HARD & EASY) MF cohorts.
     - Note: The 4 DETANGO features (indices 39..42) are NEVER stored statically;
       they are always fit strictly on the active run's train split to guarantee zero leakage.
  2. mf_go_dag.npz
     - Official 14,001-node Molecular Function GO-DAG (p2c_edge_index, c2p_edge_index).
  3. go_terms_pubmedbert_mf.npz
     - Compressed float16 PubMedBERT definition embeddings for all 14,001 MF GO terms.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = Path(__file__).resolve().parent / "assets"

INVARIANT_39_NAMES = [
    # Group 1: Sequence-Biophysical (15)
    "grantham_dist", "blosum62",
    "delta_charge", "abs_delta_charge",
    "delta_hydro", "abs_delta_hydro",
    "delta_volume", "abs_delta_volume",
    "delta_polarity",
    "is_pro_gly_change", "is_aromatic_change", "is_cys_change",
    "rel_position", "is_alanine", "log_n_mutations",
    # Group 2: ESM-2 Evolutionary (3)
    "esm2_llr_mean", "esm2_llr_min", "esm2_wt_entropy",
    # Group 3: AlphaFold 3D Geometry (6 — note cn_8A_core is index 26 in legacy R6)
    "af_plddt", "af_plddt_win7", "af_rsa_proxy_10A", "af_cn_14A", "has_af_struct",
    # Group 4: ProteinMPNN 3D Stability (3) + AlphaFold cn_8A_core (index 26)
    "mpnn_ddg_mean", "mpnn_ddg_min", "mpnn_entropy", "cn_8A_core",
    # Group 5: UniProt 3D Functional Sites + Domain-GO Grounding (12)
    "in_act_site", "in_binding_site", "in_site", "in_domain", "in_region",
    "in_disulfide", "in_ptm", "prox1d_func_site", "prox3d_func_site",
    "prox3d_ptm", "domain_go_sim", "domain_go_rel",
]


def canonical_mutations(value: str) -> str:
    """Sort semicolon-separated mutations canonically if needed; preserve exact order first."""
    return str(value).strip()


def build_assets(
    source_aux_r6: Path,
    source_go_dag: Path,
    source_pubmedbert: Path,
    source_v5_dir: Path,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    dag = np.load(source_go_dag, allow_pickle=True)
    mf_go = {str(x) for x in dag["go_ids"]}

    r6 = np.load(source_aux_r6, allow_pickle=True)
    r6_names = [str(x) for x in r6["feature_names"]]
    if r6_names[:39] != INVARIANT_39_NAMES:
        raise ValueError(f"Unexpected R6 feature order: {r6_names[:39]}")

    row_map: dict[str, np.ndarray] = {}
    var_map: dict[str, np.ndarray] = {}
    max_conflict = 0.0

    for fam in ("hard", "easy"):
        for sp in ("train", "val", "test"):
            tsv = source_v5_dir / f"{fam}_{sp}.tsv"
            df = pd.read_csv(tsv, sep="\t", dtype=str, keep_default_na=False)
            mask = df["matched_go_id"].isin(mf_go)
            if sp != "train" and "augmented" in df.columns:
                mask = mask & (~df["augmented"].str.lower().eq("true"))
            df_mf = df.loc[mask].reset_index(drop=True)
            arr = r6[f"{fam}_{sp}"].astype(np.float32)
            if len(df_mf) != arr.shape[0]:
                raise ValueError(
                    f"Row count mismatch for {fam}_{sp}: TSV={len(df_mf)} vs NPZ={arr.shape[0]}"
                )
            mut_col = "mutations" if "mutations" in df_mf.columns else "snp"
            for i, (pid, mut, go_id) in enumerate(
                zip(df_mf["protein_id"], df_mf[mut_col], df_mf["matched_go_id"])
            ):
                k_row = f"{pid}|{canonical_mutations(mut)}|{go_id}"
                k_var = f"{pid}|{canonical_mutations(mut)}"
                vec39 = arr[i, :39]
                if k_row in row_map:
                    diff = float(np.max(np.abs(row_map[k_row] - vec39)))
                    if diff > max_conflict:
                        max_conflict = diff
                else:
                    row_map[k_row] = vec39
                if k_var not in var_map:
                    var_map[k_var] = vec39[:27]

    sorted_row_keys = sorted(row_map.keys())
    row_matrix = np.stack([row_map[k] for k in sorted_row_keys], axis=0).astype(np.float32)

    sorted_var_keys = sorted(var_map.keys())
    var_matrix = np.stack([var_map[k] for k in sorted_var_keys], axis=0).astype(np.float32)

    aux_out = out_dir / "contvar_addons_aux_keyed.npz"
    np.savez_compressed(
        aux_out,
        feature_names=np.array(INVARIANT_39_NAMES, dtype="U32"),
        row_keys=np.array(sorted_row_keys, dtype="U128"),
        row_features=row_matrix,
        var_keys=np.array(sorted_var_keys, dtype="U96"),
        var_features=var_matrix,
    )

    dag_out = out_dir / "mf_go_dag.npz"
    np.savez_compressed(
        dag_out,
        go_ids=dag["go_ids"],
        p2c_edge_index=dag["p2c_edge_index"],
        c2p_edge_index=dag["c2p_edge_index"],
    )

    pb = np.load(source_pubmedbert, allow_pickle=True)
    pb_out = out_dir / "go_terms_pubmedbert_mf.npz"
    np.savez_compressed(
        pb_out,
        go_ids=pb["go_ids"],
        embeddings=pb["embeddings"].astype(np.float16),
    )

    print(
        f"Built keyed addon assets in {out_dir}:\n"
        f"  {aux_out.name}: {aux_out.stat().st_size / 1e6:.2f} MB "
        f"({len(sorted_row_keys):,} row keys, {len(sorted_var_keys):,} var keys, max_dup_diff={max_conflict:.2e})\n"
        f"  {dag_out.name}: {dag_out.stat().st_size / 1e6:.2f} MB ({len(dag['go_ids']):,} GO nodes)\n"
        f"  {pb_out.name}: {pb_out.stat().st_size / 1e6:.2f} MB ({pb['embeddings'].shape})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--aux-r6",
        type=Path,
        default=REPO_ROOT / "data/auxiliary/mf_auxiliary_bundle_r6.npz",
    )
    parser.add_argument(
        "--go-dag",
        type=Path,
        default=REPO_ROOT / "data/auxiliary/mf_go_dag.npz",
    )
    parser.add_argument(
        "--pubmedbert",
        type=Path,
        default=REPO_ROOT / "data/embeddings/go_terms_pubmedbert_mf.npz",
    )
    parser.add_argument(
        "--v5-dir",
        type=Path,
        default=REPO_ROOT / "data/prepared",
    )
    parser.add_argument("--out", type=Path, default=ASSETS_DIR)
    args = parser.parse_args()
    build_assets(args.aux_r6, args.go_dag, args.pubmedbert, args.v5_dir, args.out)


if __name__ == "__main__":
    main()
