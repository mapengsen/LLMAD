#!/usr/bin/env bash
# Version 1: second independent 80-job queue, one worker on each GPU 0-7.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
exec python3 -u "${PROJECT_ROOT}/compared_models/scripts/run_new_llm_csv_grid.py" --queue-id 2 "$@"
