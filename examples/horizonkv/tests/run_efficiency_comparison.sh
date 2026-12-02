#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# HZK_XL0001: persistent services and a client with one outstanding request.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${HORIZONKV_ENV:-$ROOT/.venvs/horizonkv-worker}/bin/python}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
[[ "$RUN_ID" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid RUN_ID' >&2; exit 2; }
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
cd "$ROOT"
options=()
[[ "${DRY_RUN:-0}" == "1" ]] && options+=(--dry-run)
exec "$PYTHON_BIN" -u "$SCRIPT_DIR/http_latency.py" run \
  --output "${OUTPUT_ROOT:-$ROOT/benchmarks/http_latency/$RUN_ID}" \
  --gpu "${HORIZONKV_GPU:-0}" --port "${PORT:-18600}" \
  --duration "${DURATION_SECONDS:-10}" --rounds "${ROUNDS:-3}" \
  --requests "${MEASURE_RUNS:-3}" \
  --baseline-warmup "${BASELINE_WARMUP_RUNS:-1}" \
  --horizonkv-warmup "${HORIZONKV_WARMUP_RUNS:-1}" "${options[@]}" "$@"
