#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venvs/horizonkv-worker/bin/python}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
[[ "$RUN_ID" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid RUN_ID" >&2; exit 1; }
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
exec "$PYTHON_BIN" "$SCRIPT_DIR/http_throughput.py" run \
  --output "$ROOT/benchmarks/http_throughput/$RUN_ID" \
  --duration "${DURATION_SECONDS:-10}" \
  --gpus "${GPUS:-0,1,2,3,4,5,6,7}" \
  --requests "${REQUESTS:-32}" \
  --rounds "${ROUNDS:-1}" \
  --warmup-seconds "${WARMUP_SECONDS:-60}" \
  --timeout "${TIMEOUT_SECONDS:-1800}" \
  --port "${PORT:-18600}" "$@"
