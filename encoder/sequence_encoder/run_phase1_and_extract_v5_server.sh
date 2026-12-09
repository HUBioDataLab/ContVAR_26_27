#!/usr/bin/env bash
set -euo pipefail

# Unified Server Pipeline:
#   Step 1: Train 3-Head Phase 1 DMS Sequence Encoder (Global + Mut-Site + 7-residue Local Window)
#   Step 2: Run Multi-Scale Embedding Extraction on splits_v5_combinatorials_merged
#           (producing default mean-reduced + per_site multi-mutation embeddings)
#
# Usage:
#   bash run_phase1_and_extract_v5_server.sh mean --cuda 6
#   bash run_phase1_and_extract_v5_server.sh distance --cuda 2

POOL_MODE="${1:-mean}"
if [[ "$POOL_MODE" == "mean" || "$POOL_MODE" == "distance" || "$POOL_MODE" == "none" ]]; then
  shift || true
else
  POOL_MODE="mean"
fi

CUDA_ID="6"
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cuda)
      CUDA_ID="$2"
      shift 2
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

# 1. Phase 1 Training Paths
PHASE0_CKPT="${PHASE0_CKPT:-/media/ubuntu/8TB/mfurkan/contvar/checkpoints/run_phase_0_epoch_40_continue_full_model_best.pt}"
TRIPLET_JSON="${TRIPLET_JSON:-$SCRIPT_DIR/triplet_data.json}"
SPLIT_JSON="${SPLIT_JSON:-$SCRIPT_DIR/dms_protein_split.json}"

if [[ -f "$SCRIPT_DIR/0_DMS_substitutions_reference_file.csv" ]]; then
  REFERENCE_CSV="$SCRIPT_DIR/0_DMS_substitutions_reference_file.csv"
elif [[ -f "/media/ubuntu/8TB/mfurkan/contvar_data/raw/DMS_ProteinGym_substitutions/0_DMS_substitutions_reference_file.csv" ]]; then
  REFERENCE_CSV="/media/ubuntu/8TB/mfurkan/contvar_data/raw/DMS_ProteinGym_substitutions/0_DMS_substitutions_reference_file.csv"
else
  REFERENCE_CSV="$SCRIPT_DIR/data/raw/DMS_ProteinGym_substitutions/0_DMS_substitutions_reference_file.csv"
fi

if [[ -f "$SCRIPT_DIR/proteins_2.csv" ]]; then
  PROTEINS_CSV="$SCRIPT_DIR/proteins_2.csv"
elif [[ -f "/media/ubuntu/8TB/mfurkan/contvar_data/proteins 2.csv" ]]; then
  PROTEINS_CSV="/media/ubuntu/8TB/mfurkan/contvar_data/proteins 2.csv"
elif [[ -f "/home/omertaha/contvar_yeni_github/data/proteins 2.csv" ]]; then
  PROTEINS_CSV="/home/omertaha/contvar_yeni_github/data/proteins 2.csv"
else
  PROTEINS_CSV="$SCRIPT_DIR/data/proteins 2.csv"
fi

CKPT_DIR="${CKPT_DIR:-/media/ubuntu/8TB/omertaha/contvar_phase3/checkpoints/phase1_win7_${POOL_MODE}}"
TRAINED_BACKBONE="$CKPT_DIR/phase1_backbone_best.pt"

echo "============================================================================"
echo "[STEP 1/2] Training Phase 1 3-Head Encoder (win=7, pool=${POOL_MODE}) on cuda:${CUDA_ID}"
echo "============================================================================"
python3 -u "$SCRIPT_DIR/phase_1_dms_fine_tuning/phase1_dms_backbone_finetune.py" \
  --backbone "$PHASE0_CKPT" \
  --triplet_json "$TRIPLET_JSON" \
  --split_json "$SPLIT_JSON" \
  --reference_csv "$REFERENCE_CSV" \
  --proteins_csv "$PROTEINS_CSV" \
  --out_dir "$CKPT_DIR" \
  --window_k 3 \
  --window_pool "$POOL_MODE" \
  --window_tau 2.0 \
  --select_by auroc_mean3 \
  --epochs "${PHASE1_EPOCHS:-20}" \
  --batch_size "${PHASE1_BATCH_SIZE:-4}" \
  --cuda "$CUDA_ID" \
  --run_name "phase1_win7_${POOL_MODE}" \
  "${EXTRA_ARGS[@]}"

# 2. V5 Multi-Scale Embedding Extraction Paths
if [[ -f "/media/ubuntu/8TB/omertaha/contvar_phase3/sequences/uniprot_dict_v4_full_168112.json" ]]; then
  SEQUENCES_JSON="/media/ubuntu/8TB/omertaha/contvar_phase3/sequences/uniprot_dict_v4_full_168112.json"
elif [[ -f "$REPO_ROOT/data/sequences/uniprot_dict.json" ]]; then
  SEQUENCES_JSON="$REPO_ROOT/data/sequences/uniprot_dict.json"
else
  SEQUENCES_JSON="/media/ubuntu/8TB/mfurkan/contvar_data/raw/uniprot_dict.json"
fi

if [[ -d "/media/ubuntu/8TB/omertaha/contvar_phase3/datasets/splits_v5_combinatorials_merged/multiclass" ]]; then
  V5_DATASET_DIR="/media/ubuntu/8TB/omertaha/contvar_phase3/datasets/splits_v5_combinatorials_merged/multiclass"
elif [[ -d "/home/omertaha/contvar_yeni_github/splits_v5_combinatorials_merged/multiclass" ]]; then
  V5_DATASET_DIR="/home/omertaha/contvar_yeni_github/splits_v5_combinatorials_merged/multiclass"
elif [[ -d "$REPO_ROOT/data/splits_v5_combinatorials_merged/multiclass" ]]; then
  V5_DATASET_DIR="$REPO_ROOT/data/splits_v5_combinatorials_merged/multiclass"
else
  V5_DATASET_DIR="/home/omertaha/contvar_v4_sequence_audit/splits_v4_neutral_augmentation/multiclass"
fi

OUT_PREFIX="${OUT_PREFIX:-/media/ubuntu/8TB/omertaha/contvar_phase3/embeddings_v5_win7_${POOL_MODE}_paired_v2/phase3_seq_phase1}"

echo "============================================================================"
echo "[STEP 2/2] Extracting V5 Multi-Scale Embeddings from $TRAINED_BACKBONE"
echo "============================================================================"
python3 -u "$SCRIPT_DIR/extract_multiscale_embeddings.py" \
  --backbone "$TRAINED_BACKBONE" \
  --sequences_json "$SEQUENCES_JSON" \
  --dataset_dir "$V5_DATASET_DIR" \
  --out_prefix "$OUT_PREFIX" \
  --window_k "${EXTRACT_WINDOW_K:-16}" \
  --window_dtype float16 \
  --center_long_sequences \
  --batch_size "${EXTRACT_BATCH_SIZE:-8}" \
  --cuda "$CUDA_ID" \
  --resume
