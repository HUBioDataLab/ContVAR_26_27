#!/usr/bin/env bash
set -euo pipefail
# Mean encoder inference only. Never trains or opens old H5s for writing.
# bash run_first1022_server.sh mean plan
# bash run_first1022_server.sh mean extract --cuda 6 --batch_size 4 --resume
# bash run_first1022_server.sh mean export
MODE="${1:?Specify mean}"
STEP="${2:?Specify plan, extract, verify, export or verify-package}"
shift 2
case "$MODE" in mean) ;; *) echo 'This workflow uses only the mean encoder' >&2; exit 2;; esac
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONTVAR_ROOT="${CONTVAR_ROOT:-/media/ubuntu/8TB/omertaha/contvar_phase3}"
INPUT_DIR="${INPUT_DIR:-$SCRIPT_DIR/inputs}"
SEQUENCES_JSON="${SEQUENCES_JSON:-$CONTVAR_ROOT/sequences/uniprot_dict_v4_full_168112.json}"
WORK_DIR="${WORK_DIR:-$CONTVAR_ROOT/runs/first1022_v5}"
EXPORT_DIR="${EXPORT_DIR:-$CONTVAR_ROOT/exports/Drive_V5_First1022_Local_Window_ve_Combinatorial}"
PYTHON_BIN="${PYTHON_BIN:-python}"
case "$STEP" in
  plan)
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/first1022_pipeline.py" plan \
      --input_dir "$INPUT_DIR" --sequences_json "$SEQUENCES_JSON" "$@" ;;
  extract|verify)
    if [[ "$STEP" == extract ]]; then
      BACKBONE="${BACKBONE:-$CONTVAR_ROOT/checkpoints/phase1_win7_${MODE}/phase1_backbone_best.pt}"
      exec "$PYTHON_BIN" -u "$SCRIPT_DIR/first1022_pipeline.py" extract \
        --input_dir "$INPUT_DIR" --sequences_json "$SEQUENCES_JSON" \
        --work_dir "$WORK_DIR" --mode "$MODE" --backbone "$BACKBONE" "$@"
    fi
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/first1022_pipeline.py" verify \
      --input_dir "$INPUT_DIR" --sequences_json "$SEQUENCES_JSON" \
      --work_dir "$WORK_DIR" --mode "$MODE" "$@" ;;
  export)
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/first1022_pipeline.py" export \
      --input_dir "$INPUT_DIR" --sequences_json "$SEQUENCES_JSON" \
      --work_dir "$WORK_DIR" --out_dir "$EXPORT_DIR" "$@" ;;
  verify-package)
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/first1022_pipeline.py" verify-package \
      --package_dir "$EXPORT_DIR" "$@" ;;
  *) echo 'Unknown step' >&2; exit 2 ;;
esac
