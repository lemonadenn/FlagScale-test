#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
CASE="${1:?Usage: bash run_pipeline_service.sh ar_diffusion_baseline|horizonkv [serve options]}"
shift
case "$CASE" in
  ar_diffusion_baseline|horizonkv) ;;
  *) echo "Unknown pipeline: $CASE" >&2; exit 2 ;;
esac
PYTHON_BIN="${PYTHON_BIN:-${HORIZONKV_ENV:-$ROOT/.venvs/horizonkv-worker}/bin/python}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
[[ "$RUN_ID" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid RUN_ID' >&2; exit 2; }
CASE_ROOT="${CASE_ROOT:-$ROOT/benchmarks/correctness/$RUN_ID/$CASE}"
[[ ! -e "$CASE_ROOT" ]] || { echo "Output already exists: $CASE_ROOT" >&2; exit 2; }
mkdir -p "$CASE_ROOT"
CASE_ROOT="$(cd "$CASE_ROOT" && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
cd "$ROOT"
diagnostics=(--correctness-log)
if [[ "${1:-}" == "--performance" ]]; then
  diagnostics=()
  shift
fi
# exec keeps the foreground PID equal to the service PID; SIGINT/SIGTERM closes
# the engine and emits SERVICE_STOP. tee preserves both stdout and stderr.
exec > >(tee "$CASE_ROOT/service.log") 2>&1
exec "$PYTHON_BIN" -u "$SCRIPT_DIR/http_throughput.py" serve \
  --case "$CASE" --gpu "${HORIZONKV_GPU:-0}" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-18600}" \
  --duration 10 --output "$CASE_ROOT" "${diagnostics[@]}" "$@"
