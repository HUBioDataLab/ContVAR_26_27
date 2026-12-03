#!/usr/bin/env python3
"""
Round 3 Auxiliary 3D Structure & Stability Cache Builder (MF-Only).

1. Polite, resumable AlphaFold DB (v6) backbone fetcher (--workers 4, persistent Session):
   - Saves compact backbone coordinates (N, CA, C, O), pLDDT, residue numbers, and sequence
     to data/auxiliary/af_backbones/{pid}.npz (~12 KB/protein).
   - Tracks confirmed HTTP 404s in data/auxiliary/af_404_ids.json so retries skip real 404s.
2. Official ProteinMPNN (v_48_020.pt) 3D inverse-folding stability (ddG proxy) on GPU:
   - Averages 3 deterministic decoding orders per backbone (zero-shot, ~40 ms/protein on RTX 4060).
   - Computes mpnn_ddg = log P(mut | 3D backbone) - log P(wt | 3D backbone) and site entropy.
3. Builds data/auxiliary/mf_auxiliary_bundle_r3.npz (27 features):
   - [0..14]:  15 sequence-biophysical features (reused from mf_auxiliary_bundle.npz)
   - [15..17]: 3 ESM-2 650M LLR/entropy features (reused from mf_auxiliary_bundle.npz)
   - [18..22]: 5 AlphaFold 3D geometry features at full coverage (pLDDT, win7_pLDDT, RSA_10A, CN_14A, has_af)
   - [23..26]: 4 NEW 3D features (mpnn_ddg_mean, mpnn_ddg_min, mpnn_entropy, cn_8A_core)
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import tarfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data"
AUX_DIR = DATA_DIR / "auxiliary"
BB_DIR = AUX_DIR / "af_backbones"
MPNN_DIR = REPO_ROOT / "decoder" / "third_party" / "protein_mpnn"

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(MPNN_DIR))

from prepare_auxiliary_caches import load_all_mf_splits, parse_subs

MPNN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
AA_TO_MPNN = {aa: i for i, aa in enumerate(MPNN_ALPHABET)}
AA3_TO_1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}

_thread_local = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": "ContVAR-Research/1.0"})
        adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8)
        s.mount("https://", adapter)
        _thread_local.session = s
    return _thread_local.session


def parse_pdb_backbone(pdb_text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, str] | None:
    """Parse N, CA, C, O backbone coords [L, 4, 3], pLDDT [L], res_nums [L], and 1-letter seq."""
    atoms: dict[int, dict[str, tuple[float, float, float]]] = {}
    plddt_map: dict[int, float] = {}
    aa_map: dict[int, str] = {}

    for line in pdb_text.splitlines():
        if not line.startswith("ATOM  "):
            continue
        atom_name = line[12:16].strip()
        if atom_name not in ("N", "CA", "C", "O"):
            continue
        alt = line[16:17].strip()
        if alt not in ("", "A"):
            continue
        try:
            rnum = int(line[22:26].strip())
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            bfac = float(line[60:66])
            res3 = line[17:20].strip()
        except ValueError:
            continue
        if rnum not in atoms:
            atoms[rnum] = {}
            aa_map[rnum] = AA3_TO_1.get(res3, "X")
        atoms[rnum][atom_name] = (x, y, z)
        if atom_name == "CA":
            plddt_map[rnum] = bfac

    valid_rnums = [r for r in sorted(atoms.keys()) if "CA" in atoms[r]]
    if len(valid_rnums) < 10:
        return None

    L = len(valid_rnums)
    coords = np.zeros((L, 4, 3), dtype=np.float32)
    plddts = np.zeros((L,), dtype=np.float32)
    rnums = np.array(valid_rnums, dtype=np.int32)
    seq_chars = []

    for i, r in enumerate(valid_rnums):
        am = atoms[r]
        ca = am["CA"]
        coords[i, 0] = am.get("N", ca)
        coords[i, 1] = ca
        coords[i, 2] = am.get("C", ca)
        coords[i, 3] = am.get("O", ca)
        plddts[i] = plddt_map.get(r, 70.0)
        seq_chars.append(aa_map.get(r, "X"))

    return coords, plddts, rnums, "".join(seq_chars)


def fetch_one_af_backbone(pid: str) -> tuple[str, str]:
    """Return (pid, status) where status in {'ok', '404', 'err'}."""
    out_npz = BB_DIR / f"{pid}.npz"
    if out_npz.exists():
        return pid, "ok"

    sess = _get_session()
    url = f"https://alphafold.ebi.ac.uk/files/AF-{pid}-F1-model_v6.pdb"
    for attempt in range(3):
        try:
            r = sess.get(url, timeout=18)
            if r.status_code == 200 and len(r.text) > 500:
                parsed = parse_pdb_backbone(r.text)
                if parsed is not None:
                    coords, plddts, rnums, seq_str = parsed
                    np.savez_compressed(
                        out_npz,
                        coords=coords.astype(np.float16),
                        plddt=plddts.astype(np.float16),
                        rnums=rnums,
                        seq=np.array(seq_str),
                    )
                    return pid, "ok"
                return pid, "404"
            if r.status_code == 404:
                return pid, "404"
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.2 * (attempt + 1))
                continue
            return pid, "err"
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return pid, "err"


def step1b_extract_from_tar(tar_path: Path, pids: list[str]) -> None:
    """Stream matching AF-{pid}-F1-model_v*.pdb.gz directly from an AlphaFold bulk proteome .tar without unpacking."""
    BB_DIR.mkdir(parents=True, exist_ok=True)
    needed = {p for p in pids if not (BB_DIR / f"{p}.npz").exists()}
    print(f"[Step 1 | Bulk Tar] Opening {tar_path.name} | Missing MF proteins to match={len(needed)}", flush=True)
    if not needed:
        return

    pat = re.compile(r"AF-([A-Z0-9]+)-F1-model_v\d+\.pdb\.gz$")
    n_ok = 0
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tqdm(tf, desc="Scanning AF tar", unit="file"):
            m = pat.search(member.name)
            if not m:
                continue
            pid = m.group(1)
            if pid not in needed:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            try:
                pdb_text = gzip.decompress(fobj.read()).decode("utf-8", errors="ignore")
                parsed = parse_pdb_backbone(pdb_text)
                if parsed is not None:
                    coords, plddts, rnums, seq_str = parsed
                    np.savez_compressed(
                        BB_DIR / f"{pid}.npz",
                        coords=coords.astype(np.float16),
                        plddt=plddts.astype(np.float16),
                        rnums=rnums,
                        seq=np.array(seq_str),
                    )
                    needed.discard(pid)
                    n_ok += 1
            except Exception:
                continue

    total_ok = sum((BB_DIR / f"{p}.npz").exists() for p in pids)
    print(f"  [Bulk Tar Done] Extracted {n_ok} new backbones | Total cached={total_ok}/{len(pids)} ({100.0*total_ok/max(1,len(pids)):.1f}%)", flush=True)


def step1_fetch_alphafold(pids: list[str], workers: int, retry_404: bool) -> None:
    BB_DIR.mkdir(parents=True, exist_ok=True)
    f404_path = AUX_DIR / "af_404_ids.json"
    known_404: set[str] = set(json.loads(f404_path.read_text(encoding="utf-8"))) if (f404_path.exists() and not retry_404) else set()

    todo = [p for p in pids if not (BB_DIR / f"{p}.npz").exists() and p not in known_404]
    already = sum((BB_DIR / f"{p}.npz").exists() for p in pids)
    print(f"[Step 1/3 | AlphaFold v6] Total unique MF proteins={len(pids)} | Cached={already} | Known 404={len(known_404)} | To fetch={len(todo)}", flush=True)

    if not todo:
        return

    n_ok, n_404, n_err = 0, 0, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fetch_one_af_backbone, p) for p in todo]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="AlphaFold v6", unit="prot"):
            pid, st = fut.result()
            if st == "ok":
                n_ok += 1
            elif st == "404":
                n_404 += 1
                known_404.add(pid)
            else:
                n_err += 1
            if (n_ok + n_404 + n_err) % 250 == 0:
                f404_path.write_text(json.dumps(sorted(known_404)), encoding="utf-8")

    f404_path.write_text(json.dumps(sorted(known_404)), encoding="utf-8")
    total_ok = sum((BB_DIR / f"{p}.npz").exists() for p in pids)
    print(f"  [AlphaFold Done] Newly fetched={n_ok}, 404={n_404}, transient_err={n_err} | Total cached={total_ok}/{len(pids)} ({100.0*total_ok/max(1,len(pids)):.1f}%)", flush=True)


def step2_score_proteinmpnn(
    protein_to_subs: dict[str, set[tuple[str, int, str]]],
    n_orders: int = 3,
) -> dict[str, list[float]]:
    cache_path = AUX_DIR / "proteinmpnn_ddg_cache.json"
    cache: dict[str, list[float]] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    todo: dict[str, list[tuple[str, int, str]]] = {}
    for pid, subs in protein_to_subs.items():
        if not (BB_DIR / f"{pid}.npz").exists():
            continue
        missing = [s for s in subs if f"{pid}|{s[0]}{s[1]}{s[2]}" not in cache]
        if missing:
            todo[pid] = missing

    print(f"[Step 2/3 | ProteinMPNN] Cached entries={len(cache)} | Proteins to score={len(todo)}", flush=True)
    if not todo:
        return cache

    from protein_mpnn_utils import ProteinMPNN

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = MPNN_DIR / "v_48_020.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = ProteinMPNN(
        num_letters=21, node_features=128, edge_features=128, hidden_dim=128,
        num_encoder_layers=3, num_decoder_layers=3, augment_eps=0.0,
        k_neighbors=int(ckpt["num_edges"]),
    ).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    def save_ckpt():
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        tmp.replace(cache_path)

    done = 0
    with torch.no_grad():
        for pid, subs in tqdm(todo.items(), desc="ProteinMPNN ddG", unit="prot"):
            z = np.load(BB_DIR / f"{pid}.npz", allow_pickle=True)
            coords = z["coords"].astype(np.float32)  # [L, 4, 3]
            rnums = z["rnums"].astype(np.int32)
            seq_str = str(z["seq"].item())
            L = len(rnums)
            if L < 10 or L > 3500:
                continue

            rnum_to_idx = {int(r): i for i, r in enumerate(rnums)}
            X = torch.from_numpy(coords).unsqueeze(0).to(device)  # [1, L, 4, 3]
            S = torch.tensor([[AA_TO_MPNN.get(ch, 20) for ch in seq_str]], dtype=torch.long, device=device)
            mask = torch.ones((1, L), dtype=torch.float32, device=device)
            chain_M = torch.ones((1, L), dtype=torch.float32, device=device)
            res_idx = torch.from_numpy(rnums).long().unsqueeze(0).to(device)
            chain_enc = torch.ones((1, L), dtype=torch.float32, device=device)

            lp_sum = torch.zeros((L, 21), dtype=torch.float32, device=device)
            for o in range(n_orders):
                gen = torch.Generator(device=device)
                gen.manual_seed(1000 + o)
                randn = torch.randn((1, L), generator=gen, device=device)
                lp_sum += model(X, S, mask, chain_M, res_idx, chain_enc, randn)[0]
            log_probs = (lp_sum / float(n_orders)).cpu().numpy()  # [L, 21]
            probs = np.exp(log_probs[:, :20])
            probs = probs / np.clip(probs.sum(axis=-1, keepdims=True), 1e-8, None)

            for wt, pos, mut in subs:
                idx = rnum_to_idx.get(pos)
                if idx is None:
                    continue
                wi = AA_TO_MPNN.get(wt, 20)
                mi = AA_TO_MPNN.get(mut, 20)
                if wi >= 20 or mi >= 20:
                    continue
                ddg = float(log_probs[idx, mi] - log_probs[idx, wi])
                ent = float(-(probs[idx] * np.log(np.clip(probs[idx], 1e-12, 1.0))).sum())
                cache[f"{pid}|{wt}{pos}{mut}"] = [ddg, ent]

            done += 1
            if done % 200 == 0:
                save_ckpt()

    save_ckpt()
    print(f"  [ProteinMPNN Done] Total scored substitution entries={len(cache)}", flush=True)
    return cache


def compute_geom_cache(pids_needed: set[str]) -> dict[str, dict[int, tuple[float, float, float, float, float]]]:
    """Precompute per-residue (plddt, win7_plddt, rsa_10A, cn_14A, cn_8A) for all cached backbones."""
    geom: dict[str, dict[int, tuple[float, float, float, float, float]]] = {}
    for pid in tqdm(sorted(pids_needed), desc="3D Geometry", unit="prot"):
        npz_path = BB_DIR / f"{pid}.npz"
        if not npz_path.exists():
            continue
        z = np.load(npz_path, allow_pickle=True)
        ca = z["coords"][:, 1, :].astype(np.float32)  # [L, 3]
        plddt = z["plddt"].astype(np.float32) / 100.0
        rnums = z["rnums"].astype(np.int32)
        L = len(rnums)
        if L < 5:
            continue

        diff = ca[:, None, :] - ca[None, :, :]
        dist2 = np.sum(diff * diff, axis=-1)
        cn8 = np.maximum(0.0, (dist2 < 64.0).sum(axis=1) - 1.0) / 15.0
        cn10 = np.maximum(0.0, (dist2 < 100.0).sum(axis=1) - 1.0)
        cn14 = np.maximum(0.0, (dist2 < 196.0).sum(axis=1) - 1.0) / 50.0
        rsa10 = np.clip(1.0 - cn10 / 22.0, 0.0, 1.0)

        # 7-residue window mean pLDDT
        win7 = np.empty(L, dtype=np.float32)
        for i in range(L):
            lo, hi = max(0, i - 3), min(L, i + 4)
            win7[i] = float(plddt[lo:hi].mean())

        geom[pid] = {
            int(rnums[i]): (float(plddt[i]), float(win7[i]), float(rsa10[i]), float(cn14[i]), float(cn8[i]))
            for i in range(L)
        }
    return geom


def step3_build_r3_bundle(
    splits: dict[str, pd.DataFrame],
    mpnn_cache: dict[str, list[float]],
) -> None:
    old_bundle = np.load(AUX_DIR / "mf_auxiliary_bundle.npz", allow_pickle=True)
    pids_needed: set[str] = set()
    for df in splits.values():
        pids_needed.update(df["protein_id"].astype(str).unique())

    print(f"[Step 3/3 | Build 27-Feature R3 Bundle] Computing 3D geometry for cached backbones...", flush=True)
    geom = compute_geom_cache(pids_needed)

    feature_names = list(old_bundle["feature_names"][:23]) + [
        "mpnn_ddg_mean", "mpnn_ddg_min", "mpnn_entropy", "cn_8A_core",
    ]
    out_dict: dict[str, Any] = {"feature_names": np.array(feature_names)}

    for split_key, df in splits.items():
        base18 = old_bundle[split_key][:, :18].astype(np.float32)
        n = len(df)
        extra9 = np.zeros((n, 9), dtype=np.float32)  # [plddt, win7, rsa10, cn14, has_af, ddg_mean, ddg_min, mpnn_ent, cn8]

        mut_col = "mutations" if "mutations" in df.columns else "snp"
        pids = df["protein_id"].astype(str).tolist()
        muts = df[mut_col].astype(str).tolist()
        snps = df["snp"].astype(str).tolist()

        for i in range(n):
            pid = pids[i]
            subs = parse_subs(muts[i], snps[i])
            if not subs:
                continue
            gmap = geom.get(pid)
            if gmap is not None:
                vals = [gmap[pos] for _, pos, _ in subs if pos in gmap]
                if vals:
                    arr = np.array(vals, dtype=np.float32)
                    extra9[i, 0] = float(arr[:, 0].mean())  # plddt
                    extra9[i, 1] = float(arr[:, 1].mean())  # win7_plddt
                    extra9[i, 2] = float(arr[:, 2].mean())  # rsa_10A
                    extra9[i, 3] = float(arr[:, 3].mean())  # cn_14A
                    extra9[i, 4] = 1.0                      # has_af
                    extra9[i, 8] = float(arr[:, 4].mean())  # cn_8A_core

            ddgs, ents = [], []
            for wt, pos, mut in subs:
                v = mpnn_cache.get(f"{pid}|{wt}{pos}{mut}")
                if v is not None:
                    ddgs.append(v[0])
                    ents.append(v[1])
            if ddgs:
                extra9[i, 5] = float(np.mean(ddgs))  # mpnn_ddg_mean
                extra9[i, 6] = float(np.min(ddgs))   # mpnn_ddg_min
                extra9[i, 7] = float(np.mean(ents))  # mpnn_entropy

        full27 = np.concatenate([base18, extra9], axis=1)
        out_dict[split_key] = full27
        af_cov = 100.0 * float((extra9[:, 4] > 0.5).mean())
        mp_cov = 100.0 * float((extra9[:, 7] > 0.0).mean())
        print(f"  {split_key:11s}: shape={full27.shape} | AF 3D cov={af_cov:.1f}% | ProteinMPNN ddG cov={mp_cov:.1f}%", flush=True)

    out_path = AUX_DIR / "mf_auxiliary_bundle_r3.npz"
    np.savez_compressed(out_path, **out_dict)
    print(f"SAVED ROUND 3 AUXILIARY BUNDLE -> {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4, help="Polite concurrency for AlphaFold DB v6")
    p.add_argument("--mpnn-orders", type=int, default=3, help="Deterministic decoding orders to average in ProteinMPNN")
    p.add_argument("--from-tar", type=Path, default=None, help="Path to bulk AlphaFold proteome .tar (e.g. UP000005640_9606_HUMAN_v6.tar)")
    p.add_argument("--retry-404", action="store_true", help="Also retry previously 404 AlphaFold IDs")
    p.add_argument("--skip-fetch", action="store_true", help="Skip AlphaFold HTTP download step")
    args = p.parse_args()

    splits = load_all_mf_splits()
    protein_to_subs: dict[str, set[tuple[str, int, str]]] = defaultdict(set)
    for df in splits.values():
        mut_col = "mutations" if "mutations" in df.columns else "snp"
        for pid, mstr, sstr in zip(df["protein_id"].astype(str), df[mut_col].astype(str), df["snp"].astype(str)):
            for sub in parse_subs(mstr, sstr):
                protein_to_subs[pid].add(sub)

    all_pids = sorted(protein_to_subs.keys())
    if args.from_tar is not None:
        step1b_extract_from_tar(args.from_tar, all_pids)
    if not args.skip_fetch:
        step1_fetch_alphafold(all_pids, workers=args.workers, retry_404=args.retry_404)
    mpnn_cache = step2_score_proteinmpnn(protein_to_subs, n_orders=args.mpnn_orders)
    step3_build_r3_bundle(splits, mpnn_cache)


if __name__ == "__main__":
    main()
