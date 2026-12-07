#!/usr/bin/env python3
"""Encode official MF Gene Ontology term names & definitions with PubMedBERT.

Reads `data/go-basic.json.gz`, builds `"<name>. <definition> Synonyms: ..."` strings for all
Molecular Function GO terms, and encodes them with
`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` into
`data/embeddings/go_terms_pubmedbert_mf.npz` (L2-normalized 768-d float16).
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data"
PUBMED_NPZ = DATA_DIR / "embeddings" / "go_terms_pubmedbert_mf.npz"
MODEL_ID = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"


def build_or_load_pubmedbert_go(device: torch.device, mf_ids: set[str]) -> dict[str, np.ndarray]:
    if PUBMED_NPZ.exists():
        z = np.load(PUBMED_NPZ, allow_pickle=True)
        gids = [str(x) for x in z["go_ids"]]
        embs = z["embeddings"].astype(np.float32)
        print(
            f"  [PubMedBERT GO] Loaded cached {len(gids):,} MF GO text embeddings "
            f"({embs.shape[1]}-d) from {PUBMED_NPZ.name}",
            flush=True,
        )
        return {g: embs[i] for i, g in enumerate(gids)}

    print("  [PubMedBERT GO] Parsing names & definitions from data/go-basic.json.gz...", flush=True)
    with gzip.open(DATA_DIR / "go-basic.json.gz", "rt", encoding="utf-8") as f:
        graph = json.load(f)["graphs"][0]

    go_texts: dict[str, str] = {}
    for node in graph["nodes"]:
        raw_id = str(node.get("id", ""))
        if "GO_" not in raw_id:
            continue
        gid = raw_id.rsplit("/", 1)[-1].replace("_", ":")
        meta = node.get("meta", {})
        lbl = str(node.get("lbl", "")).strip()
        defn = str(meta.get("definition", {}).get("val", "")).strip()
        syns = [str(s.get("val", "")).strip() for s in meta.get("synonyms", []) if s.get("val")][:3]
        text = f"{lbl}. {defn}" if defn else lbl
        if syns:
            text = f"{text} Synonyms: {', '.join(syns)}."
        if gid in mf_ids:
            go_texts[gid] = text
        for bpv in meta.get("basicPropertyValues", []):
            if str(bpv.get("pred", "")).endswith("hasAlternativeId"):
                alt = str(bpv.get("val", "")).strip()
                if alt in mf_ids and alt not in go_texts:
                    go_texts[alt] = text

    for gid in mf_ids:
        if gid not in go_texts:
            go_texts[gid] = gid

    go_list = sorted(go_texts.keys())
    texts = [go_texts[g] for g in go_list]
    print(f"  Encoding {len(go_list):,} MF GO definitions with {MODEL_ID} on {device}...", flush=True)

    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    enc = (
        AutoModel.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        )
        .to(device)
        .eval()
    )

    vecs = []
    bs = 128
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), bs), desc="PubMedBERT GO", unit="batch"):
            batch_t = texts[i : i + bs]
            inp = tok(batch_t, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            out = enc(**inp).last_hidden_state
            mask = inp["attention_mask"].unsqueeze(-1).float()
            pooled = (out.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            pooled = F.normalize(pooled, p=2, dim=-1)
            vecs.append(pooled.cpu().numpy().astype(np.float32))

    emb_mat = np.concatenate(vecs, axis=0)
    PUBMED_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PUBMED_NPZ, go_ids=np.array(go_list), embeddings=emb_mat.astype(np.float16))
    return {g: emb_mat[i] for i, g in enumerate(go_list)}
