#!/usr/bin/env bash
set -euo pipefail

# Backward-compatible alias for the unified multi-scale launcher.
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DATA_SCALE=100k
exec bash "${SCRIPT_DIR}/run_numina_scale.sh" "$@"
