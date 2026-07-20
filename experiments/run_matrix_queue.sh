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
STATUS_FILE=${STATUS_FILE:-${ARCHIVE_ROOT}/QUEUE_STATUS.txt}

current_scale=""
current_method=""
queue_finished=0

write_status() {
  local state=$1
  local message=${2:-}
  local completed
  completed=$(find "${ARCHIVE_ROOT}" -name RESULT.json -type f 2>/dev/null | wc -l | tr -d ' ')
  {
    printf 'state=%s\n' "${state}"
    printf 'current_scale=%s\n' "${current_scale}"
    printf 'current_method=%s\n' "${current_method}"
    printf 'completed=%s\n' "${completed}"
    printf 'total=18\n'
    printf 'updated_at=%s\n' "$(date -Iseconds)"
    printf 'message=%s\n' "${message}"
  } >"${STATUS_FILE}.tmp"
  mv "${STATUS_FILE}.tmp" "${STATUS_FILE}"
}

on_exit() {
  local rc=$?
  if [[ ${queue_finished} -eq 0 ]]; then
    write_status failed "queue exited with code ${rc}; inspect ${LOG_ROOT}/${current_scale}_${current_method}.log"
  fi
}
trap on_exit EXIT

mkdir -p "${ARCHIVE_ROOT}" "${LOG_ROOT}"
exec 9>"${LOCK_FILE}"
flock -n 9 || {
  echo "Another Unified-SFT matrix queue is already active" >&2
  exit 1
}
write_status running "matrix queue started"

for scale in ${SCALES}; do
  test -f "/root/sjw/data/unified_numina/${scale}/dataset_manifest.json"
  for method in ${METHODS}; do
    current_scale=${scale}
    current_method=${method}
    archive=${ARCHIVE_ROOT}/${scale}/${method}/RESULT.json
    if [[ -f "${archive}" ]] && \
       [[ "$("${PYTHON_BIN}" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status"))' "${archive}")" == "complete" ]]; then
      echo "[queue] skip completed ${scale}/${method}"
      write_status running "skipped already-complete cell"
      continue
    fi
    log=${LOG_ROOT}/${scale}_${method}.log
    write_status running "training/evaluating current cell"
    echo "[queue] launch ${scale}/${method}; log=${log}"
    METHOD="${method}" DATA_SCALE="${scale}" \
      bash "${SCRIPT_DIR}/run_matrix_cell.sh" >"${log}" 2>&1
    "${PYTHON_BIN}" "${SCRIPT_DIR}/summarize_matrix.py" \
      --archive-root "${ARCHIVE_ROOT}"
    echo "[queue] finished ${scale}/${method}"
    write_status running "cell completed"
  done
done

"${PYTHON_BIN}" "${SCRIPT_DIR}/summarize_matrix.py" \
  --archive-root "${ARCHIVE_ROOT}" --require-complete
current_scale=""
current_method=""
queue_finished=1
write_status complete "full 10K/30K/100K matrix complete"
echo "[queue] full 10K/30K/100K matrix complete"
