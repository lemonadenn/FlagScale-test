#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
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
exec "$PYTHON_BIN" -u "$SCRIPT_DIR/quality_sampling.py" run \
  --output "${OUTPUT_ROOT:-$ROOT/benchmarks/quality_sampling/$RUN_ID}" \
  --gpu "${HORIZONKV_GPU:-0}" --port "${PORT:-18600}" "${options[@]}" "$@"
