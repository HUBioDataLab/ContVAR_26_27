#!/usr/bin/env bash
set -euo pipefail
# Never trains. Use each original encoder checkpoint separately (mean/distance).
# Usage: bash run_repair_paired_server.sh mean plan
#        bash run_repair_paired_server.sh mean extract --cuda 6 --resume
#        bash run_repair_paired_server.sh mean merge
POOL_MODE="${1:?Specify mean or distance}"
STEP="${2:?Specify plan, extract or merge}"
shift 2
case "$POOL_MODE" in mean|distance) ;; *) echo 'Expected mean or distance' >&2; exit 2 ;; esac
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONTVAR_ROOT="${CONTVAR_ROOT:-/media/ubuntu/8TB/omertaha/contvar_phase3}"
SOURCE_PREFIX="${SOURCE_PREFIX:-$CONTVAR_ROOT/embeddings_v5_win7_${POOL_MODE}/phase3_seq_phase1}"
PREPARED_DIR="${PREPARED_DIR:-$SCRIPT_DIR/prepared_v5_combinatorials}"
if [[ ! -d "$PREPARED_DIR" ]]; then
  echo 'Set PREPARED_DIR to the existing six prepared_v5_combinatorials TSVs (not raw splits)' >&2
  exit 2
fi
SEQUENCES_JSON="${SEQUENCES_JSON:-$CONTVAR_ROOT/sequences/uniprot_dict_v4_full_168112.json}"
BACKBONE="${BACKBONE:-$CONTVAR_ROOT/checkpoints/phase1_win7_${POOL_MODE}/phase1_backbone_best.pt}"
REPAIR_OUT="${REPAIR_OUT:-$CONTVAR_ROOT/runs/paired_crop_repair_v2_${POOL_MODE}}"
exec python -u "$SCRIPT_DIR/repair_paired_embeddings.py" "$STEP" \
  --prepared_dir "$PREPARED_DIR" \
  --sequences_json "$SEQUENCES_JSON" \
  --source_prefix "$SOURCE_PREFIX" \
  --out_dir "$REPAIR_OUT" \
  --backbone "$BACKBONE" \
  "$@"
