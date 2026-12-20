#!/usr/bin/env bash
set -euo pipefail
# User-run server entry point. Existing checkpoints and packages are read-only inputs.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
STEP="${1:?Specify audit, train, train-reference, extract, verify, export or verify-package}"
shift
PYTHON_BIN="${PYTHON_BIN:-python}"
CONTVAR_ROOT="${CONTVAR_ROOT:-/media/ubuntu/8TB/omertaha/contvar_phase3}"
SEED="${SEED:-42}"
PHASE0_CKPT="${PHASE0_CKPT:-/media/ubuntu/8TB/mfurkan/contvar/checkpoints/run_phase_0_epoch_40_continue_full_model_best.pt}"
PHASE1_CKPT="${PHASE1_CKPT:-$CONTVAR_ROOT/checkpoints/phase1_win7_mean/phase1_backbone_best.pt}"
BASE_PACKAGE="${BASE_PACKAGE:-$CONTVAR_ROOT/exports/Drive_V5_First1022_Local_Window_ve_Combinatorial}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-$CONTVAR_ROOT/runs/lora_encoder_stages_v1_s${SEED}}"
LORA_TRAIN_DIR="${LORA_TRAIN_DIR:-$EXPERIMENT_ROOT/training/lora_last8_qv_r8}"
LORA_CKPT="${LORA_CKPT:-$LORA_TRAIN_DIR/phase1_backbone_best.pt}"
REFERENCE_TRAIN_DIR="${REFERENCE_TRAIN_DIR:-$EXPERIMENT_ROOT/training/last8_reference}"
WORK_DIR="${WORK_DIR:-$EXPERIMENT_ROOT/features}"
EXPORT_DIR="${EXPORT_DIR:-$CONTVAR_ROOT/exports/encoder_stages_v1_s${SEED}}"
TRIPLET_JSON="${TRIPLET_JSON:-$SCRIPT_DIR/triplet_data.json}"
SPLIT_JSON="${SPLIT_JSON:-$SCRIPT_DIR/dms_protein_split.json}"
REFERENCE_CSV="${REFERENCE_CSV:-$SCRIPT_DIR/0_DMS_substitutions_reference_file.csv}"
PROTEINS_CSV="${PROTEINS_CSV:-$SCRIPT_DIR/proteins_2.csv}"
DMS_ARGS=(--triplet_json "$TRIPLET_JSON" --split_json "$SPLIT_JSON" --reference_csv "$REFERENCE_CSV" --proteins_csv "$PROTEINS_CSV")
COMMON=(--base_package "$BASE_PACKAGE" --work_dir "$WORK_DIR" --export_dir "$EXPORT_DIR"
        --phase0_checkpoint "$PHASE0_CKPT" --phase1_checkpoint "$PHASE1_CKPT" --phase1_lora_checkpoint "$LORA_CKPT")
case "$STEP" in
  audit)
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/encoder_stage_comparison.py" audit "${COMMON[@]}" "${DMS_ARGS[@]}" "$@" ;;
  train|train-reference)
    if [[ "$STEP" == train ]]; then
      MODE=lora; TRAIN_DIR="$LORA_TRAIN_DIR"; BACKBONE_LR=0.0001; NAME="phase1-lora-last8-qv-r8-mean-s${SEED}"
    else
      MODE=last_layers; TRAIN_DIR="$REFERENCE_TRAIN_DIR"; BACKBONE_LR=0.000005; NAME="phase1-last8-reference-mean-s${SEED}"
    fi
    # The historical trainer is not resumable. Never silently overwrite an old experiment.
    if [[ -e "$TRAIN_DIR" ]]; then
      echo "Training destination already exists: $TRAIN_DIR. Choose a new LORA_TRAIN_DIR/REFERENCE_TRAIN_DIR." >&2; exit 2
    fi
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/phase_1_dms_fine_tuning/phase1_dms_backbone_finetune.py" \
      --backbone "$PHASE0_CKPT" "${DMS_ARGS[@]}" --out_dir "$TRAIN_DIR" \
      --finetune_mode "$MODE" --last_trainable_layers 8 --lora_rank 8 --lora_alpha 16 --lora_dropout 0.05 \
      --lr_backbone "$BACKBONE_LR" --window_pool mean --window_k 3 --max_seq_len 1022 \
      --select_by auroc_mean3 --strict_dms_split --seed "$SEED" --epochs 20 --batch_size 4 \
      --project_name contvar-encoder-lora --run_name "$NAME" "$@" ;;
  extract|verify|export)
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/encoder_stage_comparison.py" "$STEP" "${COMMON[@]}" "$@" ;;
  verify-package)
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/encoder_stage_comparison.py" verify-package "$@" ;;
  *) echo "Unknown step: $STEP" >&2; exit 2 ;;
esac
