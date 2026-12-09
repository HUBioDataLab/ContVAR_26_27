#!/usr/bin/env bash
set -euo pipefail

# Run 3-head Phase 1 DMS fine-tuning on Anzu (Global + Mut-Site + 7-residue Local Window)
# Usage:
#   bash run_phase1_window_server.sh mean --cuda 6
#   bash run_phase1_window_server.sh distance --cuda 6

POOL_MODE="${1:-mean}"
if [[ "$POOL_MODE" == "mean" || "$POOL_MODE" == "distance" || "$POOL_MODE" == "none" ]]; then
  shift || true
else
  POOL_MODE="mean"
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Server paths (auto-detected with fallbacks to existing server locations)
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

# Separate output directory per pooling mode so old checkpoints are NEVER overwritten
OUT_DIR="${OUT_DIR:-/media/ubuntu/8TB/omertaha/contvar_phase3/checkpoints/phase1_win7_${POOL_MODE}}"

exec python3 -u "$SCRIPT_DIR/phase_1_dms_fine_tuning/phase1_dms_backbone_finetune.py" \
  --backbone "$PHASE0_CKPT" \
  --triplet_json "$TRIPLET_JSON" \
  --split_json "$SPLIT_JSON" \
  --reference_csv "$REFERENCE_CSV" \
  --proteins_csv "$PROTEINS_CSV" \
  --out_dir "$OUT_DIR" \
  --window_k 3 \
  --window_pool "$POOL_MODE" \
  --window_tau 2.0 \
  --select_by auroc_mean3 \
  --epochs 20 \
  --batch_size 4 \
  --run_name "phase1_win7_${POOL_MODE}" \
  "$@"
