#!/usr/bin/env bash
set -euo pipefail

METHOD=${METHOD:-${1:-}}
DATA_SCALE=${DATA_SCALE:-${2:-}}
case "${METHOD}" in
  sft|dft|harmo_saft|asft|prift_mass|ours) ;;
  *) echo "Invalid METHOD=${METHOD}" >&2; exit 2 ;;
esac
case "${DATA_SCALE}" in
  10k|30k|100k) ;;
  *) echo "Invalid DATA_SCALE=${DATA_SCALE}" >&2; exit 2 ;;
esac

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-/root/miniconda3/envs/target_sft_official/bin/python}
TMP_ROOT=${TMP_ROOT:-/tmp/unified_sft_matrix_v1}
ARCHIVE_ROOT=${ARCHIVE_ROOT:-/root/sjw/results/unified_sft_matrix_v1}
TRAIN_ROOT=${TMP_ROOT}/train/${DATA_SCALE}/${METHOD}
EVAL_ROOT=${TMP_ROOT}/eval/${DATA_SCALE}/${METHOD}
ARCHIVE_DIR=${ARCHIVE_ROOT}/${DATA_SCALE}/${METHOD}

[[ ! -e "${ARCHIVE_DIR}" ]] || {
  echo "Refusing to overwrite completed/archive candidate ${ARCHIVE_DIR}" >&2
  exit 1
}
[[ ! -e "${TRAIN_ROOT}" && ! -e "${EVAL_ROOT}" ]] || {
  echo "Refusing to overwrite temporary run state for ${DATA_SCALE}/${METHOD}" >&2
  exit 1
}

echo "[matrix] train start scale=${DATA_SCALE} method=${METHOD}"
METHOD="${METHOD}" DATA_SCALE="${DATA_SCALE}" OUTPUT_DIR="${TRAIN_ROOT}" \
  bash "${SCRIPT_DIR}/run_numina_scale.sh"

MODEL_PATH=$("${PYTHON_BIN}" - "${TRAIN_ROOT}/TRAINING_COMPLETE.json" <<'PY'
import json
import sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).read_text())["checkpoint"])
PY
)
EXPECTED_OBJECTIVE="${METHOD}"
if [[ "${METHOD}" == "ours" ]]; then
  EXPECTED_OBJECTIVE=scope_e
fi

echo "[matrix] eval start scale=${DATA_SCALE} method=${METHOD}"
TRAIN_OUTPUT="${TRAIN_ROOT}" \
MODEL_PATH="${MODEL_PATH}" \
EVAL_ROOT="${EVAL_ROOT}" \
METHOD="${METHOD}" \
EXPECTED_METHOD="${METHOD}" \
EXPECTED_OBJECTIVE="${EXPECTED_OBJECTIVE}" \
DATA_SCALE="${DATA_SCALE}" \
  bash "${SCRIPT_DIR}/run_math_eval_2gpu.sh"

echo "[matrix] archive start scale=${DATA_SCALE} method=${METHOD}"
"${PYTHON_BIN}" "${SCRIPT_DIR}/archive_matrix_run.py" \
  --train-root "${TRAIN_ROOT}" \
  --eval-root "${EVAL_ROOT}" \
  --archive-dir "${ARCHIVE_DIR}"

test -f "${ARCHIVE_DIR}/RESULT.json"
rm -rf "${TRAIN_ROOT}" "${EVAL_ROOT}"
echo "[matrix] complete scale=${DATA_SCALE} method=${METHOD} archive=${ARCHIVE_DIR}"
