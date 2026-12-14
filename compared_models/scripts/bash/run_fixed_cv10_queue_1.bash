#!/usr/bin/env bash
# Version 1: queue 1, eight single-GPU workers; independent of queue 2.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
exec python3 -u "${PROJECT_ROOT}/compared_models/scripts/run_fixed_cv10_grid.py" --queue-id 1 "$@"
