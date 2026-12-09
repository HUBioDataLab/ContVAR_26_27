#!/usr/bin/env bash
set -euo pipefail
# Current inference: fixed first 1022 residues; local window radius 3.
# Requires filtered inputs produced by first1022_pipeline.py prepare.
# No training; never resumes legacy mutation-centered H5s.
# INPUT_DIR=/path/to/inputs bash run_extract_server.sh mean --cuda 6 --resume
MODE="${1:-mean}"
case "$MODE" in mean) shift || true ;; distance|both) echo 'Use the mean encoder only' >&2; exit 2 ;; *) MODE=mean ;; esac
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/run_first1022_server.sh" "$MODE" extract "$@"
