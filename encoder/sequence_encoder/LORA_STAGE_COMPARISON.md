# Sequence encoder: LoRA and matched training-stage features

This is a separate experiment. Existing checkpoints, First1022 embeddings, labels,
splits and decoder code are not overwritten. Global pooling remains **mean**;
no attention-pooling adapter is loaded or trained.

## Four feature sources

| Stage | Weight source | Training performed by this workflow |
|---|---|---|
| `esm_raw` | Original pretrained ESM-2 650M | None |
| `phase0` | Existing GO-pretrained checkpoint | None |
| `phase1` | Existing three-head DMS win7-mean checkpoint | None |
| `phase1_lora` | Same Phase 0 checkpoint, then a new DMS run | Last-eight-layer Q/V LoRA and three heads |

The new LoRA run starts from **Phase 0**, not the old Phase 1 checkpoint.
The original ESM weights, token embeddings, biases and final LayerNorm remain
frozen. Adaptation is `W_eff = W + (alpha/r) B A`, with Q/V targets in layers
25–32 (zero-based), rank 8, alpha 16, dropout 0.05. This adds 327,680 trainable
backbone parameters for the 1280-D model; the three existing projection heads
are trained normally. Zero-initialized B makes the initial function match the
Phase 0 backbone. Adapter initialization preserves the RNG used for head initialization.

The global triplet loss, mutation-site contrastive loss, and seven-residue
window contrastive loss remain unchanged: `(L_global + L_site + L_window)/3`.
The training heads produce normalized 256-D features for these losses. Decoder
exports continue to use **1280-D backbone features**, not the projection heads.
Best checkpoint selection remains DMS-validation `auroc_mean3`; no decoder test
labels enter encoder training or checkpoint selection. Both best and latest
checkpoints are written. LoRA weights are merged into an ordinary `esm_state_dict`
on a CPU copy when saving, without modifying the live training model. A compact
adapter state and parent/checkpoint/data hashes are also included for provenance.
The historical trainer does not implement interrupted-training resume; use tmux.

## What is held fixed

Every stage reads the **same existing mean First1022 package**. It does not rebuild
the dataset, drop additional rows, augment labels, or reshuffle splits. All WT and
VAR global/site/window features are re-encoded at every stage, including raw and
Phase 0. This is not just a comparison of global embeddings.

- Prefix: residues `1..min(L,1022)`; no mutation-centered crop.
- Full retained combinatorial genotype is encoded; any out-of-prefix mutation
  is rejected rather than partially ignored.
- Global: mean over valid residues, excluding special tokens and padding.
- Mutation-site: mean over the mutation positions, with per-site arrays retained.
- Local context: centered seven-residue tokens, center index 3; unavailable
  boundary positions are zero with False masks. Multisite windows retain the
  same per-offset reduction and per-site arrays as the existing package.
- Global/site dimensions: 1280; windows: `[7,1280]`, stored in float16, with
  float32 forwards. GO vectors, prepared/raw tables, sample order and lookup
  keys are byte-identical across exported stages.

The standard dataset currently contains 53,265 genotypes / 13,120 proteins.
Expected prepared rows are EASY 54,178 / 6,032 / 4,921 and HARD
53,489 / 6,562 / 6,471 (train/validation/test). The audit reports actual counts;
it does not hard-code these totals as a substitute for checking the input files.

## Build and transfer the code (on the Mac)

```bash
cd /Users/nazazx/Desktop/Biyoinformatik
./gonderilecek_decoder_baslangic_v1/.venv/bin/python \
  ContVAR_26_27_main_20261208/encoder/sequence_encoder/build_lora_stage_bundle.py \
  --out_dir output/lora_stage_encoder_server_20261212

rsync -av output/lora_stage_encoder_server_20261212/ \
  anzu:~/contvar_lora_encoder_stages/
```

The bundle contains code and small DMS reference files; no embeddings, checkpoints
or Python environment. The builder requires a new destination. No Git commands
are run by these scripts.

## Server steps

```bash
conda activate contvar
cd ~/contvar_lora_encoder_stages

# Only if required packages are missing:
python -m pip install -r lora_requirements.txt

# CPU: validate First1022 input tables and checkpoints, audit DMS splits.
# The LoRA checkpoint may not exist yet; that is reported and is expected.
bash run_lora_stages_server.sh audit

# Use a persistent tmux session before starting GPU work.
tmux new -s contvar-lora

# GPU: train only the new Phase 1 LoRA experiment (20 epochs by default).
bash run_lora_stages_server.sh train --cuda 6

# GPU: extract all four stages, independently resumable.
bash run_lora_stages_server.sh extract --cuda 6 --batch_size 4 --resume

# CPU/disk: validate, then copy each stage into its own decoder-ready package.
bash run_lora_stages_server.sh export
```

The extraction can also be started before LoRA training finishes for the first
three sources by explicitly selecting them:

```bash
bash run_lora_stages_server.sh extract --stages esm_raw phase0 phase1 \
  --cuda 6 --batch_size 4 --resume
bash run_lora_stages_server.sh extract --stages phase1_lora \
  --cuda 6 --batch_size 4 --resume
```

Default paths, all overrideable through the named environment variables:

```text
CONTVAR_ROOT=/media/ubuntu/8TB/omertaha/contvar_phase3
PHASE0_CKPT=/media/ubuntu/8TB/mfurkan/contvar/checkpoints/run_phase_0_epoch_40_continue_full_model_best.pt
PHASE1_CKPT=$CONTVAR_ROOT/checkpoints/phase1_win7_mean/phase1_backbone_best.pt
BASE_PACKAGE=$CONTVAR_ROOT/exports/Drive_V5_First1022_Local_Window_ve_Combinatorial
EXPERIMENT_ROOT=$CONTVAR_ROOT/runs/lora_encoder_stages_v1_s42
LORA_CKPT=$EXPERIMENT_ROOT/training/lora_last8_qv_r8/phase1_backbone_best.pt
WORK_DIR=$EXPERIMENT_ROOT/features
EXPORT_DIR=$CONTVAR_ROOT/exports/encoder_stages_v1_s42
```

The four exported folders are `Drive_V5_First1022_esm_raw_mean`,
`Drive_V5_First1022_phase0_mean`, `Drive_V5_First1022_phase1_mean`, and
`Drive_V5_First1022_phase1_lora_mean`. Each has the existing decoder-compatible
`embeddings_v5_win7_mean/phase3_seq_phase1_{global,local,window}.h5` filenames.
Those legacy inner filenames do not identify the training stage: use the outer
folder, H5 `encoder_stage` attribute and `metadata/package_manifest.json`.
The workflow intentionally recomputes Phase 1 too; it never assumes that old
embeddings with unknown provenance are interchangeable with another stage.

To verify a copied package:

```bash
bash run_lora_stages_server.sh verify-package \
  --package_dir "$CONTVAR_ROOT/exports/encoder_stages_v1_s42/Drive_V5_First1022_phase1_lora_mean"
```

If a server shell does not export CONTVAR_ROOT, use the full absolute path above.
The runner's default variable assignment is internal to its own process.

## Interpretation and controlled comparisons

Training logs go to W&B project `contvar-encoder-lora`. Existing runs are retained.
Feature extraction is not decoder training and does not produce LOF/GOF F1 scores.
For downstream comparison, create **fresh feature caches** and retrain exactly the
same decoder on each package, with the same MF filter, splits, settings and seeds.
Never replace embeddings underneath a decoder cache/checkpoint trained on another stage.
Compare macro-F1, per-class F1/recall and mutation-sensitivity diagnostics. Select
configurations on validation; use the test split for final reporting.

The historical last-eight-layer Phase 1 is useful as a practical baseline, but may
lack recorded parent hash/seed and may have used an older loader. This workflow
cannot retroactively prove an identical training history. For a stronger causal
comparison, the optional command below trains a fresh last-eight-layer reference
using the same current code, strict split audit, seed and losses:

```bash
bash run_lora_stages_server.sh train-reference --cuda 6
# Use its output as PHASE1_CKPT, then choose a new WORK_DIR/EXPORT_DIR for extraction.
```

The LoRA learning rate starts at 1e-4; the fresh full-layer reference uses 5e-6.
The historical reference also trains final LayerNorm, while the LoRA run freezes
it. Thus this tests two adaptation recipes, not a claim that rank reduction alone
causes any observed improvement. A learning-rate sensitivity check and repeated
encoder seeds can follow the initial feasibility run. No speed or F1 improvement
is assumed in advance; all-layer LoRA and Phase 0 LoRA are not included yet.

The strict DMS audit rejects unresolved family keys and protein/identical-WT
overlap between declared DMS splits, and excludes DMS test examples from training.
It does not certify that historical Phase 0 pretraining was independent of every
downstream test protein. Validation has few assay families, so DMS AUROC alone
does not establish a downstream gain.

## Local verification

```bash
python -m pytest encoder/sequence_encoder/tests -q
```

Tests use tiny networks and temporary synthetic data: they check exact frozen
base weights, gradients from all three heads into LoRA, merged/plain inference
equivalence, unchanged split rows/keys, multisite and boundary masks, strict
resume fingerprints and tamper detection. No real GPU training is run locally.
