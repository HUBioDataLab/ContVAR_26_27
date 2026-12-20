#!/usr/bin/env bash
set -euo pipefail
# Mean is the default. Pair attention requires GLOBAL_POOLING=pair_attention.
# This experimental runner adapts the global head even in mean mode.
# For ordinary mean inference, use run_first1022_server.sh mean instead.
# All experimental artifacts are separate from existing mean checkpoints/data.
# bash run_pair_attention_server.sh audit
# bash run_pair_attention_server.sh cache --cuda 6 --batch_size 4 --resume
# bash run_pair_attention_server.sh train --cuda 6
# bash run_pair_attention_server.sh extract --cuda 6 --batch_size 4 --resume
# bash run_pair_attention_server.sh export
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
STEP="${1:?Specify audit, cache, train, extract, export or verify}"
shift
PYTHON_BIN="${PYTHON_BIN:-python}"
CONTVAR_ROOT="${CONTVAR_ROOT:-/media/ubuntu/8TB/omertaha/contvar_phase3}"
GLOBAL_POOLING="${GLOBAL_POOLING:-mean}"
SEED="${SEED:-42}"
# Keep seed/mode-based paths consistent even when these are supplied as flags.
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed) SEED="${2:?seed value required}"; shift 2 ;;
    --global_pooling) GLOBAL_POOLING="${2:?pooling value required}"; shift 2 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done
case "$GLOBAL_POOLING" in pair_attention|mean) ;; *) echo 'Unsupported GLOBAL_POOLING' >&2; exit 2 ;; esac
case "$SEED" in ''|*[!0-9]*) echo 'SEED must be a nonnegative integer' >&2; exit 2 ;; esac
BACKBONE="${BACKBONE:-$CONTVAR_ROOT/checkpoints/phase1_win7_mean/phase1_backbone_best.pt}"
BASE_PACKAGE="${BASE_PACKAGE:-$CONTVAR_ROOT/exports/Drive_V5_First1022_Local_Window_ve_Combinatorial}"
PAIR_ATTN_ROOT="${PAIR_ATTN_ROOT:-$CONTVAR_ROOT/runs/sequence_pair_attention_v1}"
CACHE_DIR="${CACHE_DIR:-$PAIR_ATTN_ROOT/dms_residue_cache}"
TRAIN_DIR="${TRAIN_DIR:-$PAIR_ATTN_ROOT/${GLOBAL_POOLING}_s${SEED}}"
POOLING_CHECKPOINT="${POOLING_CHECKPOINT:-last}"
case "$POOLING_CHECKPOINT" in last|best) ;; *) echo 'POOLING_CHECKPOINT must be last or best' >&2; exit 2 ;; esac
WORK_DIR="${WORK_DIR:-$PAIR_ATTN_ROOT/inference_${GLOBAL_POOLING}_s${SEED}_${POOLING_CHECKPOINT}}"
EXPORT_DIR="${EXPORT_DIR:-$CONTVAR_ROOT/exports/Drive_V5_First1022_${GLOBAL_POOLING}_s${SEED}_${POOLING_CHECKPOINT}}"
ADAPTER="${ADAPTER:-$TRAIN_DIR/$POOLING_CHECKPOINT.pt}"
TRIPLET_JSON="${TRIPLET_JSON:-$SCRIPT_DIR/triplet_data.json}"
SPLIT_JSON="${SPLIT_JSON:-$SCRIPT_DIR/dms_protein_split.json}"
REFERENCE_CSV="${REFERENCE_CSV:-$SCRIPT_DIR/0_DMS_substitutions_reference_file.csv}"
PROTEINS_CSV="${PROTEINS_CSV:-$SCRIPT_DIR/proteins_2.csv}"
DMS_ARGS=(--triplet_json "$TRIPLET_JSON" --split_json "$SPLIT_JSON" --reference_csv "$REFERENCE_CSV" --proteins_csv "$PROTEINS_CSV")
case "$STEP" in
  audit)
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/pair_attention_encoder.py" audit "${DMS_ARGS[@]}" \
      --backbone "$BACKBONE" --base_package "$BASE_PACKAGE" --report_dir "$PAIR_ATTN_ROOT/audit" ${EXTRA[@]+"${EXTRA[@]}"} ;;
  cache)
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/pair_attention_encoder.py" cache "${DMS_ARGS[@]}" \
      --backbone "$BACKBONE" --cache_dir "$CACHE_DIR" ${EXTRA[@]+"${EXTRA[@]}"} ;;
  train)
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/pair_attention_encoder.py" train \
      --cache_dir "$CACHE_DIR" --out_dir "$TRAIN_DIR" --global_pooling "$GLOBAL_POOLING" --seed "$SEED" ${EXTRA[@]+"${EXTRA[@]}"} ;;
  extract)
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/pair_attention_encoder.py" extract \
      --base_package "$BASE_PACKAGE" --backbone "$BACKBONE" --adapter "$ADAPTER" --work_dir "$WORK_DIR" ${EXTRA[@]+"${EXTRA[@]}"} ;;
  export)
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/pair_attention_encoder.py" export \
      --base_package "$BASE_PACKAGE" --adapter "$ADAPTER" --work_dir "$WORK_DIR" --package_out "$EXPORT_DIR" ${EXTRA[@]+"${EXTRA[@]}"} ;;
  verify)
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/pair_attention_encoder.py" verify --package_out "$EXPORT_DIR" ${EXTRA[@]+"${EXTRA[@]}"} ;;
  *) echo 'Specify audit, cache, train, extract, export or verify' >&2; exit 2 ;;
esac
