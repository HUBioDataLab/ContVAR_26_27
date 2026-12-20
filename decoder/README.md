# ContVAR — Local-Context Joint GO-Conditioned Decoder

Predicts **LOF, GOF, or NEUTRAL** for a queried Molecular Function (MF) GO term using frozen multi-scale sequence embeddings (**Global**, **Mutation-Site**, and **7-residue Local Context Window**) plus 200-D Anc2Vec GO embeddings.

## Active Experiment Matrix

All decoder conditions use **local context (window-7)** and **joint WT/VAR/GO fusion** (`window_mode="none"` and `pair_mode="score_difference"` are excluded):

| Decoder Name | Head | Pair Mode | Local Window Mode |
|---|---|---|---|
| `multiclass_joint` | `multiclass` | `joint` | `mean` |
| `parallel_joint` | `parallel` | `joint` | `mean` |
| `multiclass_joint_pair_mean` | `multiclass` | `joint` | `pair_mean` |
| `parallel_joint_pair_mean` | `parallel` | `joint` | `pair_mean` |
| `multiclass_joint_esim` | `multiclass` | `joint` | `esim` |
| `parallel_joint_esim` | `parallel` | `joint` | `esim` |

- **Default encoder stages:** `esm_raw`, `phase0`, `phase1` (all `mean`-pooled First-1022 window-7 exports; `phase1_lora` is opt-in via `--stages ... phase1_lora`).
- **Splits:** Both `easy` and `hard` (`--family both` by default).
- **Outputs:** `scores.csv`, `easy_test_macro_f1.{csv,png}`, `hard_test_macro_f1.{csv,png}`, and an automatic slide-ready HTML + PNG report in `presentation_report/index.html`.

## Quick Start

```bash
cd decoder
pip install -r requirements.txt

# Run unit tests (synthetic fixtures; no large data needed)
pytest -q tests

# Run full matrix (3 default stages x easy & hard x 6 local-context joint decoders = 36 fits)
python3 run_stage_matrix.py \
  --mode local \
  --family both \
  --stages-dir /path/to/encoder_stages_v1_s42 \
  --device auto

# Multi-seed or resuming from a previous matrix run
python3 run_stage_matrix.py \
  --mode local \
  --family both \
  --seeds 42 43 44 \
  --stages-dir /path/to/encoder_stages_v1_s42 \
  --reuse-completed output/stage_matrices/<previous_run_dir>

# Regenerate presentation report from any completed run directory
python3 make_presentation_report.py output/stage_matrices/<run_dir>
```

## Notes

- On first run with `pair_mean` or `esim`, a sibling `window_tokens.h5` (`[N, 7, 1280]` float16 + mask) is built automatically inside each stage cache without modifying `features.h5` or `manifest.json`.
- On Apple Silicon (`mps`), `window_mode="esim"` automatically runs on CPU to avoid a PyTorch MPS masked-attention NaN gradient issue (CUDA GPUs run all models on GPU).
