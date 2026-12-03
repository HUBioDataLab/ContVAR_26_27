#!/usr/bin/env python3
"""
Round 6 Feature & Ontology Cache Builder (HARD & EASY MF-Only, Zero Leakage).

Builds three complementary, literature-backed biological signal upgrades:
  1. Option 1 — UniProt Functional Sites + 3D Å Distance + Residue-to-GO Domain Grounding (12 features):
       - Batch-fetches wild-type UniProt annotations (100 accessions/request, ~60-90s total, resumable):
         Active site, Binding site, Site, Domain, Region, Disulfide bond, Modified residue (NO Mutagenesis -> zero leakage!).
       - Computes exact 3D CA proximity (exp(-d_3D/8A)) from each mutation to nearest Active/Binding/Site & PTM
         using our cached AlphaFold backbones (data/auxiliary/af_backbones/*.npz).
       - Computes Residue-to-GO Domain Grounding: cosine similarity between PubMedBERT(mutated domain/site text)
         and PubMedBERT(queried MF GO term) -> directly targets Proof 2 (Multi-GO conflicting mutations)!
  2. Option 2 — DETANGO / FunC-ESMs Stability-Conservation Deconvolution (4 features):
       - Fits degree-2 Ridge regression f(MPNN_ddG, RSA, CN8, CN14, pLDDT) -> ESM2_LLR STRICTLY on train.
       - Produces stability-deconvolved functional residual r_func = ESM2_LLR - f(stability), |r_func|,
         FunC-ESMs SBI (conserved yet fold-stable) score, and Destabilizing-LOF score.
  3. Option 3 — Official MF Gene Ontology DAG Cache (data/auxiliary/mf_go_dag.npz):
       - Extracts directed is_a / part_of edges over all MF GO terms from data/go-basic.json.gz
         for our 2-layer Residual Ontology-DAG GNN.

Outputs:
  - data/auxiliary/uniprot_sites_cache.json
  - data/auxiliary/mf_auxiliary_bundle_r6.npz  (43 features: [0..26] R3 + [27..38] UniProt/3D/DomainGO + [39..42] DETANGO)
  - data/auxiliary/mf_go_dag.npz
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data"
AUX_DIR = DATA_DIR / "auxiliary"
BB_DIR = AUX_DIR / "af_backbones"
PUBMED_NPZ = DATA_DIR / "embeddings" / "go_terms_pubmedbert_mf.npz"
UNIPROT_CACHE = AUX_DIR / "uniprot_sites_cache.json"
OUT_BUNDLE = AUX_DIR / "mf_auxiliary_bundle_r6.npz"
OUT_DAG = AUX_DIR / "mf_go_dag.npz"

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare_auxiliary_caches import load_all_mf_splits, parse_subs
from prepare_pubmedbert_go import MODEL_ID as PUBMED_MODEL_ID, build_or_load_pubmedbert_go

UNIPROT_FIELDS = "accession,ft_act_site,ft_binding,ft_site,ft_domain,ft_region,ft_disulfid,ft_mod_res"


# ---------------------------------------------------------------------------
# STEP 1: Fast Batch UniProt Wild-Type Functional Site Fetcher (100/req)
# ---------------------------------------------------------------------------
def _parse_entry_features(entry: dict[str, Any]) -> dict[str, Any]:
    out = {
        "act_site": [],   # list of [start, end, desc]
        "binding": [],
        "site": [],
        "domain": [],
        "region": [],
        "disulfid": [],
        "ptm": [],
    }
    tmap = {
        "Active site": "act_site",
        "Binding site": "binding",
        "Site": "site",
        "Domain": "domain",
        "Region": "region",
        "Disulfide bond": "disulfid",
        "Modified residue": "ptm",
    }
    for ft in entry.get("features", []):
        key = tmap.get(ft.get("type", ""))
        if key is None:
            continue
        loc = ft.get("location", {})
        s = loc.get("start", {}).get("value")
        e = loc.get("end", {}).get("value")
        if s is None or e is None:
            continue
        try:
            si, ei = int(s), int(e)
        except (ValueError, TypeError):
            continue
        desc = str(ft.get("description", "")).strip()
        if not desc and "ligand" in ft:
            desc = str(ft["ligand"].get("name", "")).strip()
        out[key].append([si, ei, desc[:120]])
    return out


def fetch_uniprot_sites_batch(pids: list[str], batch_size: int = 100) -> dict[str, Any]:
    cache: dict[str, Any] = {}
    if UNIPROT_CACHE.exists():
        cache = json.loads(UNIPROT_CACHE.read_text(encoding="utf-8"))
        print(f"  [UniProt] Loaded existing cache with {len(cache):,} proteins.", flush=True)

    todo = [p for p in pids if p not in cache]
    print(f"[Step 1/4 | UniProt Batch Fetch] Total={len(pids):,} | Cached={len(pids)-len(todo):,} | To fetch={len(todo):,}", flush=True)
    if not todo:
        return cache

    sess = requests.Session()
    sess.headers.update({"User-Agent": "ContVAR-Research/1.0"})
    url = "https://rest.uniprot.org/uniprotkb/accessions"

    n_batches = (len(todo) + batch_size - 1) // batch_size
    for b_idx in tqdm(range(n_batches), desc="UniProt batch", unit="req"):
        chunk = todo[b_idx * batch_size : (b_idx + 1) * batch_size]
        ok = False
        for attempt in range(4):
            try:
                r = sess.get(url, params={"accessions": ",".join(chunk), "fields": UNIPROT_FIELDS, "format": "json"}, timeout=25)
                if r.status_code == 200:
                    data = r.json()
                    found_accs = set()
                    for entry in data.get("results", []):
                        acc = str(entry.get("primaryAccession", "")).strip()
                        parsed = _parse_entry_features(entry)
                        if acc:
                            cache[acc] = parsed
                            found_accs.add(acc)
                        for sec in entry.get("secondaryAccessions", []):
                            if sec in chunk and sec not in cache:
                                cache[sec] = parsed
                                found_accs.add(sec)
                    for pid in chunk:
                        if pid not in cache:
                            cache[pid] = None
                    ok = True
                    break
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                # Fallback: some invalid accession in chunk can cause 400 -> split smaller or skip
                if r.status_code == 400 and len(chunk) > 1:
                    for sub_i in range(0, len(chunk), 10):
                        sub_c = chunk[sub_i : sub_i + 10]
                        rs = sess.get(url, params={"accessions": ",".join(sub_c), "fields": UNIPROT_FIELDS, "format": "json"}, timeout=20)
                        if rs.status_code == 200:
                            for entry in rs.json().get("results", []):
                                acc = str(entry.get("primaryAccession", "")).strip()
                                if acc:
                                    cache[acc] = _parse_entry_features(entry)
                        for pid in sub_c:
                            cache.setdefault(pid, None)
                    ok = True
                    break
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        if not ok:
            for pid in chunk:
                cache.setdefault(pid, None)
        if (b_idx + 1) % 20 == 0:
            tmp = UNIPROT_CACHE.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache), encoding="utf-8")
            tmp.replace(UNIPROT_CACHE)

    tmp = UNIPROT_CACHE.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache), encoding="utf-8")
    tmp.replace(UNIPROT_CACHE)
    n_valid = sum(1 for p in pids if cache.get(p) is not None)
    print(f"  [UniProt Done] Valid functional entries={n_valid:,}/{len(pids):,} ({100.0*n_valid/max(1,len(pids)):.1f}%)", flush=True)
    return cache


# ---------------------------------------------------------------------------
# STEP 2: Encode Unique UniProt Domain/Site Descriptions with PubMedBERT
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_unique_descriptions(uniprot_cache: dict[str, Any], device: torch.device) -> dict[str, np.ndarray]:
    desc_set: set[str] = set()
    for val in uniprot_cache.values():
        if not isinstance(val, dict):
            continue
        for k in ("act_site", "binding", "site", "domain", "region"):
            for _, _, d in val.get(k, []):
                if d:
                    desc_set.add(d)
    descs = sorted(desc_set)
    print(f"[Step 2/4 | Domain-GO Grounding] Encoding {len(descs):,} unique UniProt functional descriptions with PubMedBERT...", flush=True)
    if not descs:
        return {}

    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(PUBMED_MODEL_ID)
    enc = AutoModel.from_pretrained(PUBMED_MODEL_ID, torch_dtype=torch.float16 if device.type == "cuda" else torch.float32).to(device).eval()
    vecs = []
    bs = 256
    for i in tqdm(range(0, len(descs), bs), desc="PubMedBERT UniProt", unit="batch"):
        inp = tok(descs[i : i + bs], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
        out = enc(**inp).last_hidden_state.float()
        mask = inp["attention_mask"].unsqueeze(-1).float()
        pooled = F.normalize((out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0), p=2, dim=-1)
        vecs.append(pooled.cpu().numpy().astype(np.float32))
    mat = np.concatenate(vecs, axis=0)
    del enc, tok
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {d: mat[i] for i, d in enumerate(descs)}


# ---------------------------------------------------------------------------
# STEP 3: Compute 12 UniProt/3D-Site/Domain-GO Features + 4 DETANGO Features
# ---------------------------------------------------------------------------
def compute_uniprot_12_for_splits(
    splits: dict[str, pd.DataFrame],
    uniprot_cache: dict[str, Any],
    desc_emb: dict[str, np.ndarray],
    go_pm_map: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    12 new biological features per row:
      [0] in_act_site       (hits Active site)
      [1] in_binding_site   (hits Binding site)
      [2] in_site           (hits Site)
      [3] in_domain         (inside named Domain)
      [4] in_region         (inside functional Region)
      [5] in_disulfide      (hits Disulfide bond cysteines)
      [6] in_ptm            (hits Modified residue / PTM)
      [7] prox1d_func_site  (exp(-min_1D_dist_to_act_or_binding / 10))
      [8] prox3d_func_site  (exp(-min_3D_dist_A_to_act_or_binding / 8.0), 0 if no AF/site)
      [9] prox3d_ptm        (exp(-min_3D_dist_A_to_ptm / 8.0), 0 if no AF/PTM)
     [10] domain_go_sim     (max cosine sim between mutated domain/site desc and queried GO term)
     [11] domain_go_rel     (domain_go_sim - mean_all_protein_domains_go_sim -> highlights SPECIFIC hit!)
    """
    # Preload CA coordinates & rnum maps for cached AlphaFold proteins needed
    pids_needed = set()
    for df in splits.values():
        pids_needed.update(df["protein_id"].astype(str).unique())

    ca_cache: dict[str, tuple[np.ndarray, dict[int, int]]] = {}
    for pid in pids_needed:
        p = BB_DIR / f"{pid}.npz"
        if p.exists():
            z = np.load(p, allow_pickle=True)
            ca = z["coords"][:, 1, :].astype(np.float32)
            rnums = z["rnums"].astype(np.int32)
            ca_cache[pid] = (ca, {int(r): i for i, r in enumerate(rnums)})

    out_by_split: dict[str, np.ndarray] = {}
    for skey, df in splits.items():
        n = len(df)
        arr = np.zeros((n, 12), dtype=np.float32)
        mut_col = "mutations" if "mutations" in df.columns else "snp"
        pids = df["protein_id"].astype(str).tolist()
        muts = df[mut_col].astype(str).tolist()
        snps = df["snp"].astype(str).tolist()
        goids = df["matched_go_id"].astype(str).tolist()

        for i in range(n):
            pid = pids[i]
            uinfo = uniprot_cache.get(pid)
            if not isinstance(uinfo, dict):
                continue
            subs = parse_subs(muts[i], snps[i])
            if not subs:
                continue
            positions = [pos for _, pos, _ in subs]

            in_act = in_bind = in_site = in_dom = in_reg = in_dis = in_ptm = 0.0
            hit_descs: list[str] = []
            all_descs: list[str] = []
            func_pos: list[int] = []
            ptm_pos: list[int] = []

            for s, e, d in uinfo["act_site"]:
                func_pos.extend([s, e])
                if d:
                    all_descs.append(d)
                if any(s <= p <= e for p in positions):
                    in_act = 1.0
                    if d:
                        hit_descs.append(d)
            for s, e, d in uinfo["binding"]:
                func_pos.extend([s, e])
                if d:
                    all_descs.append(d)
                if any(s <= p <= e for p in positions):
                    in_bind = 1.0
                    if d:
                        hit_descs.append(d)
            for s, e, d in uinfo["site"]:
                func_pos.extend([s, e])
                if d:
                    all_descs.append(d)
                if any(s <= p <= e for p in positions):
                    in_site = 1.0
                    if d:
                        hit_descs.append(d)
            for s, e, d in uinfo["domain"]:
                if d:
                    all_descs.append(d)
                if any(s <= p <= e for p in positions):
                    in_dom = 1.0
                    if d:
                        hit_descs.append(d)
            for s, e, d in uinfo["region"]:
                if d:
                    all_descs.append(d)
                if any(s <= p <= e for p in positions):
                    in_reg = 1.0
                    if d:
                        hit_descs.append(d)
            for s, e, _ in uinfo["disulfid"]:
                if any(p == s or p == e for p in positions):
                    in_dis = 1.0
            for s, e, _ in uinfo["ptm"]:
                ptm_pos.append(s)
                if any(s <= p <= e for p in positions):
                    in_ptm = 1.0

            prox1d = 0.0
            if func_pos:
                d1 = min(abs(p - fp) for p in positions for fp in func_pos)
                prox1d = float(np.exp(-d1 / 10.0))

            prox3d_func = 0.0
            prox3d_ptm = 0.0
            if pid in ca_cache:
                ca, rmap = ca_cache[pid]
                p_idx = [rmap[p] for p in positions if p in rmap]
                if p_idx:
                    p_xyz = ca[p_idx]  # [M, 3]
                    if func_pos:
                        f_idx = [rmap[fp] for fp in set(func_pos) if fp in rmap]
                        if f_idx:
                            d3 = float(np.linalg.norm(p_xyz[:, None, :] - ca[f_idx][None, :, :], axis=-1).min())
                            prox3d_func = float(np.exp(-d3 / 8.0))
                    if ptm_pos:
                        t_idx = [rmap[tp] for tp in set(ptm_pos) if tp in rmap]
                        if t_idx:
                            d3t = float(np.linalg.norm(p_xyz[:, None, :] - ca[t_idx][None, :, :], axis=-1).min())
                            prox3d_ptm = float(np.exp(-d3t / 8.0))

            dom_go_sim = 0.0
            dom_go_rel = 0.0
            go_v = go_pm_map.get(goids[i])
            if go_v is not None and hit_descs:
                h_vecs = [desc_emb[d] for d in set(hit_descs) if d in desc_emb]
                if h_vecs:
                    sims = [float(np.dot(v, go_v)) for v in h_vecs]
                    dom_go_sim = max(sims)
                    a_vecs = [desc_emb[d] for d in set(all_descs) if d in desc_emb]
                    if a_vecs:
                        all_sims = [float(np.dot(v, go_v)) for v in a_vecs]
                        dom_go_rel = dom_go_sim - float(np.mean(all_sims))

            arr[i] = [
                in_act, in_bind, in_site, in_dom, in_reg, in_dis, in_ptm,
                prox1d, prox3d_func, prox3d_ptm, dom_go_sim, dom_go_rel,
            ]
        out_by_split[skey] = arr
        cov_site = 100.0 * float(((arr[:, 0] + arr[:, 1] + arr[:, 2] + arr[:, 3] + arr[:, 4]) > 0).mean())
        cov_3d = 100.0 * float((arr[:, 8] > 0).mean())
        cov_dg = 100.0 * float((arr[:, 10] > 0).mean())
        print(f"  [UniProt12] {skey:11s}: in_any_site/dom={cov_site:.1f}% | 3D_func_dist={cov_3d:.1f}% | domain_go_sim={cov_dg:.1f}%", flush=True)
    return out_by_split


def compute_detango_4(r3_tr: np.ndarray, r3_va: np.ndarray, r3_te: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit stability -> ESM2_LLR model STRICTLY on train (AF+MPNN covered rows) and extract 4 features:
      [0] detango_func_resid  = esm2_llr - f(mpnn_ddg, mpnn_ent, rsa, cn8, cn14, plddt)
      [1] detango_abs_resid   = |detango_func_resid|
      [2] func_esm_sbi        = conserved YET fold-stable score (FunC-ESMs SBI / allosteric quadrant)
      [3] func_esm_destab     = conserved AND fold-destabilizing score (destabilizing LOF quadrant)
    """
    stab_cols = [18, 20, 21, 23, 24, 25, 26]  # plddt, rsa10, cn14, ddg_mean, ddg_min, mpnn_ent, cn8
    cov_tr = (r3_tr[:, 22] > 0.5) & (r3_tr[:, 25] > 0.0)
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_tr = poly.fit_transform(r3_tr[cov_tr][:, stab_cols])
    y_tr = r3_tr[cov_tr, 15]  # esm2_llr_mean
    reg = Ridge(alpha=10.0).fit(X_tr, y_tr)
    r2 = float(reg.score(X_tr, y_tr))
    print(f"  [DETANGO] Train stability->LLR R^2={r2:.3f} (fit on {int(cov_tr.sum()):,} covered rows)", flush=True)

    outs = []
    for arr in (r3_tr, r3_va, r3_te):
        n = len(arr)
        feat = np.zeros((n, 4), dtype=np.float32)
        cov = (arr[:, 22] > 0.5) & (arr[:, 25] > 0.0)
        if cov.any():
            pred_llr = reg.predict(poly.transform(arr[cov][:, stab_cols]))
            resid = (arr[cov, 15] - pred_llr).astype(np.float32)
            llr = arr[cov, 15]
            ddg = arr[cov, 23]
            feat[cov, 0] = resid
            feat[cov, 1] = np.abs(resid)
            # Conserved (-llr > 0.5) & fold-preserved (-ddg small) -> SBI / GOF / functional site
            feat[cov, 2] = np.maximum(0.0, -llr - 0.5) * np.exp(-np.maximum(0.0, -ddg) / 2.0)
            # Conserved (-llr > 0.5) & fold-breaking (-ddg > 1.0) -> Destabilizing LOF
            feat[cov, 3] = np.maximum(0.0, -llr - 0.5) * np.maximum(0.0, -ddg - 1.0)
        outs.append(feat)
    return outs[0], outs[1], outs[2]


# ---------------------------------------------------------------------------
# STEP 4: Build Official MF GO DAG Cache (for 2-Layer Residual Ontology GNN)
# ---------------------------------------------------------------------------
def build_mf_go_dag(mf_ids: set[str]) -> None:
    print(f"[Step 4/4 | MF GO DAG] Extracting directed is_a / part_of edges from go-basic.json.gz...", flush=True)
    with gzip.open(DATA_DIR / "go-basic.json.gz", "rt", encoding="utf-8") as f:
        graph = json.load(f)["graphs"][0]

    go_list = sorted(mf_ids)
    go_to_idx = {g: i for i, g in enumerate(go_list)}
    p2c_src, p2c_dst = [], []
    c2p_src, c2p_dst = [], []

    for edge in graph.get("edges", []):
        pred = str(edge.get("pred", ""))
        if pred not in ("is_a", "part_of") and not pred.endswith(("is_a", "part_of")):
            continue
        sub = str(edge.get("sub", "")).rsplit("/", 1)[-1].replace("_", ":")
        obj = str(edge.get("obj", "")).rsplit("/", 1)[-1].replace("_", ":")
        if sub in go_to_idx and obj in go_to_idx and sub != obj:
            ci, pi = go_to_idx[sub], go_to_idx[obj]
            p2c_src.append(pi); p2c_dst.append(ci)  # parent -> child (propagates common parent info to rare/unseen leaf!)
            c2p_src.append(ci); c2p_dst.append(pi)  # child -> parent

    np.savez_compressed(
        OUT_DAG,
        go_ids=np.array(go_list),
        p2c_edge_index=np.array([p2c_src, p2c_dst], dtype=np.int32),
        c2p_edge_index=np.array([c2p_src, c2p_dst], dtype=np.int32),
    )
    print(f"  Saved MF GO DAG -> {OUT_DAG} (nodes={len(go_list):,}, directed edges={len(p2c_src):,})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch-size", type=int, default=100)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mf_ids = set(json.loads((DATA_DIR / "mf_go_ids.json").read_text(encoding="utf-8")))
    splits = load_all_mf_splits()

    all_pids = sorted({str(pid) for df in splits.values() for pid in df["protein_id"].unique()})
    uniprot_cache = fetch_uniprot_sites_batch(all_pids, batch_size=args.batch_size)
    go_pm_map = build_or_load_pubmedbert_go(device, mf_ids)
    desc_emb = encode_unique_descriptions(uniprot_cache, device)

    print("[Step 3/4 | Assemble 43-Feature R6 Bundle] Computing UniProt3D+DomainGO (12) + DETANGO (4)...", flush=True)
    uni12 = compute_uniprot_12_for_splits(splits, uniprot_cache, desc_emb, go_pm_map)
    r3_bundle = np.load(AUX_DIR / "mf_auxiliary_bundle_r3.npz", allow_pickle=True)

    feature_names = list(r3_bundle["feature_names"]) + [
        "in_act_site", "in_binding_site", "in_site", "in_domain", "in_region", "in_disulfide", "in_ptm",
        "prox1d_func_site", "prox3d_func_site", "prox3d_ptm", "domain_go_sim", "domain_go_rel",
        "detango_func_resid", "detango_abs_resid", "func_esm_sbi", "func_esm_destab",
    ]
    out_dict: dict[str, Any] = {"feature_names": np.array(feature_names)}

    for fam in ("hard", "easy"):
        r3_tr, r3_va, r3_te = r3_bundle[f"{fam}_train"], r3_bundle[f"{fam}_val"], r3_bundle[f"{fam}_test"]
        dt_tr, dt_va, dt_te = compute_detango_4(r3_tr, r3_va, r3_te)
        for sp, r3_a, dt_a in (("train", r3_tr, dt_tr), ("val", r3_va, dt_va), ("test", r3_te, dt_te)):
            skey = f"{fam}_{sp}"
            full43 = np.concatenate([r3_a.astype(np.float32), uni12[skey], dt_a], axis=1)
            out_dict[skey] = full43

    np.savez_compressed(OUT_BUNDLE, **out_dict)
    print(f"SAVED ROUND 6 43-FEATURE BUNDLE -> {OUT_BUNDLE}", flush=True)
    build_mf_go_dag(mf_ids)


if __name__ == "__main__":
    main()
