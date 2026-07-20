#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-/root/miniconda3/envs/target_sft_official/bin/python}
ARCHIVE_ROOT=${ARCHIVE_ROOT:-/root/sjw/results/unified_sft_matrix_v1}
LOG_ROOT=${LOG_ROOT:-/root/sjw/logs/unified_sft_matrix_v1}
SCALES=${SCALES:-"10k 30k 100k"}
METHODS=${METHODS:-"sft dft harmo_saft asft prift_mass ours"}
LOCK_FILE=${LOCK_FILE:-/tmp/unified_sft_matrix_v1.lock}

mkdir -p "${ARCHIVE_ROOT}" "${LOG_ROOT}"
exec 9>"${LOCK_FILE}"
flock -n 9 || {
  echo "Another Unified-SFT matrix queue is already active" >&2
  exit 1
}

for scale in ${SCALES}; do
  test -f "/root/sjw/data/unified_numina/${scale}/dataset_manifest.json"
  for method in ${METHODS}; do
    archive=${ARCHIVE_ROOT}/${scale}/${method}/RESULT.json
    if [[ -f "${archive}" ]] && \
       [[ "$("${PYTHON_BIN}" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status"))' "${archive}")" == "complete" ]]; then
      echo "[queue] skip completed ${scale}/${method}"
      continue
    fi
    log=${LOG_ROOT}/${scale}_${method}.log
    echo "[queue] launch ${scale}/${method}; log=${log}"
    METHOD="${method}" DATA_SCALE="${scale}" \
      bash "${SCRIPT_DIR}/run_matrix_cell.sh" >"${log}" 2>&1
    "${PYTHON_BIN}" "${SCRIPT_DIR}/summarize_matrix.py" \
      --archive-root "${ARCHIVE_ROOT}"
    echo "[queue] finished ${scale}/${method}"
  done
done

"${PYTHON_BIN}" "${SCRIPT_DIR}/summarize_matrix.py" \
  --archive-root "${ARCHIVE_ROOT}" --require-complete
echo "[queue] full 10K/30K/100K matrix complete"
