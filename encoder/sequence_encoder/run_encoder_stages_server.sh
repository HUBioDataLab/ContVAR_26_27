#!/usr/bin/env bash
set -euo pipefail
# Default ContVAR sequence encoder stage runner:
#   Extracts matched First1022 window-7 MEAN-pooled embeddings for:
#     1) esm_raw  (pretrained ESM-2 650M)
#     2) phase0   (GO semantic triplet pre-training)
#     3) phase1   (3-head DMS fine-tuning, mean pooling)
#
# LoRA (phase1_lora) and pair-attention global pooling are archived/disabled by default.
# Usage:
#   bash run_encoder_stages_server.sh audit
#   bash run_encoder_stages_server.sh extract --cuda 6 --batch_size 4 --resume
#   bash run_encoder_stages_server.sh verify
#   bash run_encoder_stages_server.sh export
#   bash run_encoder_stages_server.sh verify-package --package_dir /path/to/Drive_V5_First1022_phase1_mean

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
STEP="${1:?Specify audit, extract, verify, export or verify-package}"
shift
PYTHON_BIN="${PYTHON_BIN:-python}"
CONTVAR_ROOT="${CONTVAR_ROOT:-/media/ubuntu/8TB/omertaha/contvar_phase3}"
SEED="${SEED:-42}"
PHASE0_CKPT="${PHASE0_CKPT:-/media/ubuntu/8TB/mfurkan/contvar/checkpoints/run_phase_0_epoch_40_continue_full_model_best.pt}"
PHASE1_CKPT="${PHASE1_CKPT:-$CONTVAR_ROOT/checkpoints/phase1_win7_mean/phase1_backbone_best.pt}"
BASE_PACKAGE="${BASE_PACKAGE:-$CONTVAR_ROOT/exports/Drive_V5_First1022_Local_Window_ve_Combinatorial}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-$CONTVAR_ROOT/runs/encoder_stages_v1_s${SEED}}"
WORK_DIR="${WORK_DIR:-$EXPERIMENT_ROOT/features}"
EXPORT_DIR="${EXPORT_DIR:-$CONTVAR_ROOT/exports/encoder_stages_v1_s${SEED}}"
TRIPLET_JSON="${TRIPLET_JSON:-$SCRIPT_DIR/triplet_data.json}"
SPLIT_JSON="${SPLIT_JSON:-$SCRIPT_DIR/dms_protein_split.json}"
REFERENCE_CSV="${REFERENCE_CSV:-$SCRIPT_DIR/0_DMS_substitutions_reference_file.csv}"
PROTEINS_CSV="${PROTEINS_CSV:-$SCRIPT_DIR/proteins_2.csv}"

COMMON=(--stages esm_raw phase0 phase1
        --base_package "$BASE_PACKAGE" --work_dir "$WORK_DIR" --export_dir "$EXPORT_DIR"
        --phase0_checkpoint "$PHASE0_CKPT" --phase1_checkpoint "$PHASE1_CKPT")

case "$STEP" in
  audit)
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/encoder_stage_comparison.py" audit "${COMMON[@]}" \
      --triplet_json "$TRIPLET_JSON" --split_json "$SPLIT_JSON" \
      --reference_csv "$REFERENCE_CSV" --proteins_csv "$PROTEINS_CSV" "$@" ;;
  extract|verify|export)
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/encoder_stage_comparison.py" "$STEP" "${COMMON[@]}" "$@" ;;
  verify-package)
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/encoder_stage_comparison.py" verify-package "$@" ;;
  *)
    echo "Unknown step: $STEP (expected: audit, extract, verify, export, verify-package)" >&2
    exit 2 ;;
esac
