#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN=${PYTHON_BIN:-/root/miniconda3/envs/rasft/bin/python}
EVAL_ROOT=${EVAL_ROOT:?Set EVAL_ROOT}

"${PYTHON_BIN}" - "${EVAL_ROOT}" <<'PY'
import json
import math
import os
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
assignments = {
    "worker_0": ("math_oai",),
    "worker_1": ("minerva_math",),
    "worker_2": ("olympiadbench",),
    "worker_3": ("aime24", "aime25", "amc23"),
}
dataset_order = [
    "math_oai",
    "minerva_math",
    "olympiadbench",
    "aime24",
    "aime25",
    "amc23",
]
mean_acc = {}
pass_at_16 = {}
all_acc = {}
sources = {}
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
        if payload.get("num_sampling") != 16:
            raise SystemExit(f"{dataset}: original-grader P@16 is missing")
        if not (0.0 <= float(payload.get("pass_acc", -1.0)) <= 100.0):
            raise SystemExit(f"{dataset}: invalid P@16")
        mean_acc[dataset] = float(payload["mean_acc"])
        pass_at_16[dataset] = float(payload["pass_acc"])
        all_acc[dataset] = [float(value) for value in payload["all_acc"]]
        sources[dataset] = str(path.resolve())

per_draw_mean = [
    statistics.fmean(all_acc[dataset][draw] for dataset in dataset_order)
    for draw in range(16)
]
avg_mean = statistics.fmean(mean_acc.values())
pass_mean = statistics.fmean(pass_at_16.values())
sampling_std = statistics.pstdev(per_draw_mean)
sampling_se = sampling_std / math.sqrt(len(per_draw_mean))
report = {
    "status": "complete",
    "dataset_order": dataset_order,
    "num_sampling_draws": 16,
    "mean_acc": mean_acc,
    "pass_at_16": pass_at_16,
    "six_set_mean_avg_at_16": avg_mean,
    "six_set_mean_pass_at_16": pass_mean,
    "per_draw_six_set_mean": per_draw_mean,
    "sampling_draw_std": sampling_std,
    "sampling_draw_standard_error": sampling_se,
    "sampling_draw_95pct_interval": [
        avg_mean - 1.96 * sampling_se,
        avg_mean + 1.96 * sampling_se,
    ],
    "protocol": "qwen25-math-cot, n=16, temperature=1, top_p=1, original grader scores",
    "sources": sources,
}
target = root / "EVALUATION_COMPLETE.json"
temporary = target.with_suffix(".json.tmp")
temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
os.replace(temporary, target)
print(json.dumps(report, indent=2, sort_keys=True))
PY
