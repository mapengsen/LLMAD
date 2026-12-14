#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
HOST_PYTHON="${HOST_PYTHON:-/root/miniconda3/bin/python}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec "$HOST_PYTHON" -u "$TASK_ROOT/compared_models/scripts/run_comparison_27000.py" \
  --output-root "$TASK_ROOT/outputs/comparison_27000_random90_cv10_20260920" \
  --queue-id 1 --gpu-ids 0,1,2,3,4,5,6,7 "$@"

