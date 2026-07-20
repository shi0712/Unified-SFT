#!/usr/bin/env bash
set -euo pipefail

# Run this script on the workstation that has kubectl access to the training pod.
NAMESPACE=${NAMESPACE:-cs-lzh-ylqx}
POD=${POD:-cs-lzh-ylqx-pytorch-sjw-2gpu-64948d794-vz72m}
REMOTE_REPO=${REMOTE_REPO:-/root/sjw/projects/Unified-SFT-current}
ARCHIVE_ROOT=${ARCHIVE_ROOT:-/root/sjw/results/unified_sft_matrix_v1}
LOG_ROOT=${LOG_ROOT:-/root/sjw/logs/unified_sft_matrix_v1}
PYTHON_BIN=${PYTHON_BIN:-/root/miniconda3/envs/target_sft_official/bin/python}
INTERVAL=${INTERVAL:-20}
ONCE=0

if [[ ${1:-} == "--once" ]]; then
  ONCE=1
fi

command -v kubectl >/dev/null || {
  echo "kubectl is not installed or not on PATH" >&2
  exit 1
}

render() {
  if [[ -t 1 && ${NO_CLEAR:-0} != 1 ]]; then
    clear
  fi
  printf 'Unified-SFT matrix monitor | %s | pod=%s\n\n' "$(date '+%F %T %Z')" "${POD}"
  kubectl exec "${POD}" -n "${NAMESPACE}" -- env \
    REMOTE_REPO="${REMOTE_REPO}" \
    ARCHIVE_ROOT="${ARCHIVE_ROOT}" \
    LOG_ROOT="${LOG_ROOT}" \
    PYTHON_BIN="${PYTHON_BIN}" \
    bash -lc '
      set -u
      if [[ -d "${REMOTE_REPO}" ]]; then
        "${PYTHON_BIN}" "${REMOTE_REPO}/experiments/summarize_matrix.py" \
          --archive-root "${ARCHIVE_ROOT}" >/dev/null 2>&1 || true
      fi

      echo "QUEUE STATUS"
      echo "------------"
      if [[ -f "${ARCHIVE_ROOT}/QUEUE_STATUS.txt" ]]; then
        cat "${ARCHIVE_ROOT}/QUEUE_STATUS.txt"
      else
        echo "state=not_started"
        echo "completed=0"
        echo "total=18"
      fi

      current_scale=$(sed -n "s/^current_scale=//p" "${ARCHIVE_ROOT}/QUEUE_STATUS.txt" 2>/dev/null || true)
      current_method=$(sed -n "s/^current_method=//p" "${ARCHIVE_ROOT}/QUEUE_STATUS.txt" 2>/dev/null || true)
      echo
      echo "GPU STATUS"
      echo "----------"
      nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total \
        --format=csv,noheader,nounits 2>/dev/null | \
        awk -F, "BEGIN {printf \"| GPU | Util | Memory |\\n|---:|---:|---:|\\n\"} {gsub(/^ +| +$/,\"\",\$1); gsub(/^ +| +$/,\"\",\$2); gsub(/^ +| +$/,\"\",\$3); gsub(/^ +| +$/,\"\",\$4); printf \"| %s | %s%% | %s / %s MiB |\\n\",\$1,\$2,\$3,\$4}"

      echo
      echo "RESULT TABLES"
      echo "-------------"
      if [[ -f "${ARCHIVE_ROOT}/MATRIX_RESULTS.md" ]]; then
        cat "${ARCHIVE_ROOT}/MATRIX_RESULTS.md"
      else
        echo "No completed result yet."
      fi

      if [[ -n "${current_scale}" && -n "${current_method}" ]]; then
        log="${LOG_ROOT}/${current_scale}_${current_method}.log"
        echo
        echo "LATEST LOG: ${log}"
        echo "----------------"
        tail -20 "${log}" 2>/dev/null || echo "Log has not been created yet."
      fi
    '
}

while true; do
  render || true
  [[ ${ONCE} -eq 1 ]] && break
  sleep "${INTERVAL}"
done
