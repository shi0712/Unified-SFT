#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^[0-3]$ ]]; then
  echo "Usage: $0 {0|1|2|3}" >&2
  exit 2
fi

WORKER=$1
PYTHON_BIN=${PYTHON_BIN:-/root/miniconda3/envs/rasft/bin/python}
RASFT_REPO=${RASFT_REPO:-/root/sjw/projects/RASFT}
TRAIN_OUTPUT=${TRAIN_OUTPUT:?Set TRAIN_OUTPUT}
MODEL_PATH=${MODEL_PATH:-${TRAIN_OUTPUT}/global_step_390}
EVAL_ROOT=${EVAL_ROOT:?Set EVAL_ROOT}
EXPECTED_METHOD=${EXPECTED_METHOD:?Set EXPECTED_METHOD}
EXPECTED_OBJECTIVE=${EXPECTED_OBJECTIVE:-}
EXPECTED_MEASURE=${EXPECTED_MEASURE:-}
EXPECTED_SEED=${EXPECTED_SEED:-1}
SENTINEL=${TRAIN_OUTPUT}/TRAINING_COMPLETE.json

case "${WORKER}" in
  0) DATA_NAMES=math_oai ;;
  1) DATA_NAMES=minerva_math ;;
  2) DATA_NAMES=olympiadbench ;;
  3) DATA_NAMES=aime24,aime25,amc23 ;;
esac

EVAL_GPU=${EVAL_GPU:-0}
OUTPUT_DIR=${EVAL_ROOT}/worker_${WORKER}

"${PYTHON_BIN}" - "${SENTINEL}" "${MODEL_PATH}" "${EXPECTED_SEED}" \
  "${EXPECTED_METHOD}" "${EXPECTED_OBJECTIVE}" "${EXPECTED_MEASURE}" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
checkpoint = Path(sys.argv[2]).resolve()
required = {
    "status": "complete",
    "method": sys.argv[4],
    "dataset": "AI-MO/NuminaMath-CoT:first-100000",
    "dataset_sha256": "9fd89b398ecaa869e4e9c1df1d6f5a7956ae014c9589258fa94da4aa80164b1b",
    "seed": int(sys.argv[3]),
    "optimizer_steps": 390,
    "global_batch_size": 256,
    "micro_batch_size_per_gpu": 4,
    "max_length": 2048,
    "epochs": 1,
}
for key, expected in required.items():
    if report.get(key) != expected:
        raise SystemExit(
            f"training gate mismatch for {key}: {report.get(key)!r} != {expected!r}"
        )
objective = report.get("objective", report.get("geometry"))
expected_objective = sys.argv[5]
if expected_objective and objective != expected_objective:
    raise SystemExit(
        "training gate mismatch for objective/geometry: "
        f"{objective!r} != {expected_objective!r}"
    )
expected_measure = sys.argv[6]
if expected_measure and report.get("measure") != expected_measure:
    raise SystemExit(
        "training gate mismatch for measure: "
        f"{report.get('measure')!r} != {expected_measure!r}"
    )
if abs(float(report.get("learning_rate")) - 5e-5) > 1e-12:
    raise SystemExit("training gate mismatch for learning_rate")
if Path(report["checkpoint"]).resolve() != checkpoint:
    raise SystemExit("checkpoint path does not match training sentinel")
if not (checkpoint / "model.safetensors").is_file():
    raise SystemExit("checkpoint model.safetensors is missing")
print(f"[eval gate] verified {checkpoint}")
PY

[[ ! -e "${OUTPUT_DIR}" ]] || {
  echo "Refusing to overwrite existing evaluation worker: ${OUTPUT_DIR}" >&2
  exit 1
}

export CUDA_VISIBLE_DEVICES=${EVAL_GPU}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-/root/sjw/.cache/huggingface}
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
export RAY_ADDRESS=local
export TMPDIR=${RAY_JOB_TMPDIR:-/tmp/registered100keval_${WORKER}_$$}
mkdir -p "${TMPDIR}"

cd "${RASFT_REPO}"
bash experiments/run_math_eval.sh "${MODEL_PATH}" "${OUTPUT_DIR}" "${DATA_NAMES}"
"${PYTHON_BIN}" experiments/collect_math_metrics.py \
  "${OUTPUT_DIR}" --metric mean_acc --datasets "${DATA_NAMES}"

"${PYTHON_BIN}" - "${OUTPUT_DIR}" "${DATA_NAMES}" "${WORKER}" <<'PY'
import json
import os
import sys
from pathlib import Path

output = Path(sys.argv[1])
datasets = sys.argv[2].split(",")
metrics = {}
for dataset in datasets:
    payload = json.loads((output / f"{dataset}_metrics.json").read_text())
    if payload.get("num_scores") != payload.get("num_samples") * 16:
        raise SystemExit(f"{dataset}: incomplete Average@16 sample matrix")
    if len(payload.get("all_acc", [])) != 16:
        raise SystemExit(f"{dataset}: expected 16 sampling columns")
    metrics[dataset] = float(payload["mean_acc"])
report = {
    "status": "complete",
    "worker": int(sys.argv[3]),
    "datasets": datasets,
    "mean_acc": metrics,
    "protocol": "Unified-SFT controlled qwen25-math-cot Average@16, temperature=1, top_p=1",
}
temporary = output / "WORKER_COMPLETE.json.tmp"
temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
os.replace(temporary, output / "WORKER_COMPLETE.json")
print(json.dumps(report, indent=2, sort_keys=True))
PY
