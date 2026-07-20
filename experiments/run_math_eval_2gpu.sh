#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
TRAIN_OUTPUT=${TRAIN_OUTPUT:?Set TRAIN_OUTPUT}
EVAL_ROOT=${EVAL_ROOT:?Set EVAL_ROOT}
EXPECTED_METHOD=${EXPECTED_METHOD:-${METHOD:?Set METHOD or EXPECTED_METHOD}}
# Some registered methods (for example upstream ASFT) do not expose an
# objective/geometry field in their completion manifest.  Keep the gate
# optional, while still checking it whenever the caller supplies a value.
EXPECTED_OBJECTIVE=${EXPECTED_OBJECTIVE:-}
EXPECTED_MEASURE=${EXPECTED_MEASURE:-}
EXPECTED_SEED=${EXPECTED_SEED:-1}
DATA_SCALE=${DATA_SCALE:?Set DATA_SCALE to 10k, 30k, or 100k}
LOG_ROOT=${LOG_ROOT:-${EVAL_ROOT}/logs}
WAIT_TIMEOUT_SECONDS=${WAIT_TIMEOUT_SECONDS:-7200}
SENTINEL=${TRAIN_OUTPUT}/TRAINING_COMPLETE.json
WORKER_SCRIPT=${WORKER_SCRIPT:-${REPO_DIR}/experiments/run_math_eval_worker.sh}
MERGE_SCRIPT=${MERGE_SCRIPT:-${REPO_DIR}/experiments/merge_math_eval_workers.sh}

for worker in 0 1 2 3; do
  [[ ! -e "${EVAL_ROOT}/worker_${worker}" ]] || {
    echo "Refusing to overwrite ${EVAL_ROOT}/worker_${worker}" >&2
    exit 1
  }
done
[[ ! -e "${EVAL_ROOT}/EVALUATION_COMPLETE.json" ]] || {
  echo "Refusing to overwrite ${EVAL_ROOT}/EVALUATION_COMPLETE.json" >&2
  exit 1
}

started_at=${SECONDS}
while [[ ! -f "${SENTINEL}" ]]; do
  if (( SECONDS - started_at >= WAIT_TIMEOUT_SECONDS )); then
    echo "Timed out waiting for ${SENTINEL}" >&2
    exit 1
  fi
  sleep 20
done

# The sentinel is written after checkpoint serialization. Give torchrun a
# short grace period to release both CUDA contexts before vLLM starts.
sleep 30
mkdir -p "${LOG_ROOT}"

run_worker() {
  local worker=$1
  local gpu=$2
  echo "[orchestrator] worker=${worker} gpu=${gpu} started"
  TRAIN_OUTPUT="${TRAIN_OUTPUT}" \
    MODEL_PATH="${MODEL_PATH:-}" \
    EVAL_ROOT="${EVAL_ROOT}" \
    EXPECTED_METHOD="${EXPECTED_METHOD}" \
    EXPECTED_OBJECTIVE="${EXPECTED_OBJECTIVE}" \
    EXPECTED_MEASURE="${EXPECTED_MEASURE}" \
    EXPECTED_SEED="${EXPECTED_SEED}" \
    DATA_SCALE="${DATA_SCALE}" \
    EVAL_GPU="${gpu}" \
    bash "${WORKER_SCRIPT}" "${worker}" \
      > "${LOG_ROOT}/worker_${worker}.log" 2>&1
  echo "[orchestrator] worker=${worker} gpu=${gpu} complete"
}

# Start with the two broad development sets. Afterwards each GPU receives a
# disjoint remaining shard, so no model server ever shares a device.
(
  run_worker 0 0
  run_worker 3 0
) &
gpu0_pid=$!
(
  run_worker 1 1
  run_worker 2 1
) &
gpu1_pid=$!

status=0
wait "${gpu0_pid}" || status=$?
wait "${gpu1_pid}" || status=$?
if (( status != 0 )); then
  echo "At least one evaluation worker failed; refusing to merge" >&2
  exit "${status}"
fi

EVAL_ROOT="${EVAL_ROOT}" bash "${MERGE_SCRIPT}"
echo "[orchestrator] six-dataset Avg@16/P@16 evaluation complete"
