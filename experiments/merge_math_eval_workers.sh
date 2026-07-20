#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN=${PYTHON_BIN:-/root/miniconda3/envs/rasft/bin/python}
RASFT_REPO=${RASFT_REPO:-/root/sjw/projects/RASFT}
EVAL_ROOT=${EVAL_ROOT:?Set EVAL_ROOT}

"${PYTHON_BIN}" - "${EVAL_ROOT}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
assignments = {
    "worker_0": ("math_oai",),
    "worker_1": ("minerva_math",),
    "worker_2": ("olympiadbench",),
    "worker_3": ("aime24", "aime25", "amc23"),
}
for worker, datasets in assignments.items():
    sentinel = root / worker / "WORKER_COMPLETE.json"
    if not sentinel.is_file():
        raise SystemExit(f"missing worker sentinel: {sentinel}")
    for dataset in datasets:
        path = root / worker / f"{dataset}_metrics.json"
        if not path.is_file():
            raise SystemExit(f"missing completed metric: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("num_scores") != payload.get("num_samples") * 16:
            raise SystemExit(f"{dataset}: incomplete Average@16 sample matrix")
        if len(payload.get("all_acc", [])) != 16:
            raise SystemExit(f"{dataset}: expected 16 sampling columns")
print("[merge gate] verified six complete Average@16 metric files")
PY

"${PYTHON_BIN}" "${RASFT_REPO}/experiments/collect_split_math_metrics.py" \
  "${EVAL_ROOT}/worker_0" \
  "${EVAL_ROOT}/worker_1" \
  "${EVAL_ROOT}/worker_2" \
  "${EVAL_ROOT}/worker_3" \
  --output_json "${EVAL_ROOT}/EVALUATION_COMPLETE.json"
