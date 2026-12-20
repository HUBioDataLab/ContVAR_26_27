# ContVAR (2026–2027): Predicting Function-Specific Effects of Single Amino Acid Substitutions

**Hacettepe University — Department of Computer Engineering (BBM479)**  
**Laboratory:** [HUBioDataLab](https://github.com/HUBioDataLab)  
**Supervisor:** Prof. Dr. Tunca Doğan  
**Team Members:** Ömer Taha Gögen, İsmet Yiğit Arı, Gayem Oran, Nihat Guliyev

---

## 1. Project Overview

**ContVAR** predicts how amino acid substitutions affect a specific protein function. Given a **wild-type (WT) protein**, a **variant**, and a target **Gene Ontology (GO) term**, the model classifies the functional consequence into:
- **LOF (Loss of Function)** (`label_idx = 0`)
- **GOF (Gain of Function)** (`label_idx = 1`)
- **NEUTRAL (No detectable effect)** (`label_idx = 2`)

```text
(WT Protein, Variant, Target GO Term)
        │
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│ 1. Multi-Scale Protein Encoders (encoder/)                           │
│    Active sequence stages: ESM-2 raw → Phase 0 (GO) → Phase 1 (DMS)  │
│    Fixed First-1022 · Mean Global Pooling · Window-7 Local Context   │
│    • Global [1280]  • Mutation Site [1280]  • Local Window [7, 1280] │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ 2. Local-Context Joint GO-Conditioned Decoder (decoder/)             │
│    6 decoders: {Multiclass, Parallel} × Joint × {Mean, Pair-Mean,    │
│    ESIM} evaluated across EASY & HARD Molecular Function splits      │
│    ──► Predicts: LOF | GOF | NEUTRAL + slide-ready HTML/PNG reports  │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 2. Repository Structure

```text
ContVAR_26_27/
├── encoder/
│   ├── sequence_encoder/               # ESM-2 650M multi-stage encoder (First-1022, window-7, mean pooling)
│   │   ├── phase_0_go_pretrained/      # Phase 0 GO semantic triplet pre-training
│   │   ├── phase_1_dms_fine_tuning/    # Phase 1 3-head DMS fine-tuning (Global + Mut + Window-7)
│   │   ├── phase_2_decoder/            # WT GO prediction & ESM utilities
│   │   ├── encoder_stage_comparison.py # Matched stage extraction (default: esm_raw, phase0, phase1)
│   │   ├── run_encoder_stages_server.sh# Default server launcher for esm_raw / phase0 / phase1 (mean)
│   │   ├── first1022_pipeline.py       # Fixed First-1022 window-7 pipeline & verification
│   │   └── tests/                      # Encoder unit & protocol tests
│   │
│   └── graph_encoder/                  # Structure-based graph encoder (GATv2 + ESM-2 node features)
│
├── decoder/                            # Active Local-Context Joint GO-Conditioned Decoder suite
│   ├── run_stage_matrix.py             # Stage × Split (EASY/HARD) × 6 local-context joint decoders
│   ├── run_experiment.py               # Single-stage cache prep, training, evaluation & checkpoint I/O
│   ├── common_io.py                    # Frozen feature & 7-token window cache store
│   ├── vendor/paired_go_model.py       # PairedGODecoder (mean, pair_mean, esim; multiclass & parallel)
│   ├── make_presentation_report.py     # Generates slide-ready PNGs + presentation_report/index.html
│   ├── ontology/go_namespaces.json     # Active GO namespace lookup
│   ├── example_load.py                 # Quick verification script to inspect WT/VAR/Window/GO batches
│   └── tests/test_attention.py         # Decoder unit & roundtrip tests
│
├── data/                               # Local datasets & embeddings (git-ignored; see data/README.md)
└── docs/
    └── proposal.pdf                    # BBM479 Project Proposal Report
```

> **Archived / Disabled-by-Default Encoder Experiments:** `Phase 1 LoRA` (`phase1_lora`, `run_lora_stages_server.sh`) and `Pair-Attention Global Pooling` (`run_pair_attention_server.sh`) are kept in `encoder/sequence_encoder/` for reproducibility only and are **off by default**. See [encoder/sequence_encoder/README.md](encoder/sequence_encoder/README.md).

---

## 3. Quick Start

### Sequence Encoder (Default: `esm_raw`, `phase0`, `phase1` · `mean` pooling · First-1022 · window-7)
```bash
cd encoder/sequence_encoder
bash run_encoder_stages_server.sh extract --cuda 6 --batch_size 4 --resume
bash run_encoder_stages_server.sh export
```

### Local-Context Joint Decoder (6 decoders × EASY & HARD)
```bash
cd decoder
pip install -r requirements.txt
pytest -q tests

python3 run_stage_matrix.py \
  --mode local \
  --family both \
  --stages-dir /path/to/encoder_stages_v1_s42 \
  --device auto
```

See [decoder/README.md](decoder/README.md) for `--reuse-completed`, multi-seed (`--seeds`), and presentation report generation.
