#!/usr/bin/env python3
"""Validate and compact one completed training/evaluation run.

Full generations and the temporary checkpoint are intentionally not copied to
the persistent volume.  The archived boolean score matrices are sufficient to
reconstruct every Avg@16 and P@16 entry exactly, while the training manifest
keeps the model and source hashes needed to reproduce the run.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
from pathlib import Path


DATASET_LOCATIONS = {
    "math_oai": "worker_0",
    "minerva_math": "worker_1",
    "olympiadbench": "worker_2",
    "aime24": "worker_3",
    "aime25": "worker_3",
    "amc23": "worker_3",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def close(left: float, right: float, tolerance: float = 1e-8) -> bool:
    return abs(float(left) - float(right)) <= tolerance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, required=True)
    args = parser.parse_args()

    training = json.loads((args.train_root / "TRAINING_COMPLETE.json").read_text())
    evaluation = json.loads((args.eval_root / "EVALUATION_COMPLETE.json").read_text())
    if training.get("status") != "complete" or evaluation.get("status") != "complete":
        raise SystemExit("training/evaluation completion sentinel is missing")
    if args.archive_dir.exists():
        raise SystemExit(f"refusing to overwrite archive: {args.archive_dir}")

    score_payload = {
        "protocol": evaluation["protocol"],
        "datasets": {},
    }
    for dataset, worker in DATASET_LOCATIONS.items():
        result_path = args.eval_root / worker / f"{dataset}_final_results.json"
        metric_path = args.eval_root / worker / f"{dataset}_metrics.json"
        samples = json.loads(result_path.read_text())
        metrics = json.loads(metric_path.read_text())
        score_matrix = []
        indices = []
        for sample in samples:
            scores = sample.get("score")
            if not isinstance(scores, list) or len(scores) != 16:
                raise SystemExit(f"{dataset}: missing original 16-way score vector")
            if any(type(value) is not bool for value in scores):
                raise SystemExit(f"{dataset}: score vector is not boolean")
            score_matrix.append(scores)
            indices.append(sample["idx"])
        if len(score_matrix) != int(metrics["num_samples"]):
            raise SystemExit(f"{dataset}: sample count mismatch")

        per_draw = [
            round(100.0 * sum(row[draw] for row in score_matrix) / len(score_matrix), 1)
            for draw in range(16)
        ]
        avg_at_16 = sum(per_draw) / 16
        pass_at_16 = round(
            100.0 * sum(any(row) for row in score_matrix) / len(score_matrix),
            1,
        )
        if per_draw != [float(value) for value in metrics["all_acc"]]:
            raise SystemExit(f"{dataset}: archived per-draw accuracy mismatch")
        if not close(avg_at_16, metrics["mean_acc"]):
            raise SystemExit(f"{dataset}: archived Avg@16 mismatch")
        if not close(pass_at_16, metrics["pass_acc"]):
            raise SystemExit(f"{dataset}: archived P@16 mismatch")
        if not close(avg_at_16, evaluation["mean_acc"][dataset]):
            raise SystemExit(f"{dataset}: merged Avg@16 mismatch")
        if not close(pass_at_16, evaluation["pass_at_16"][dataset]):
            raise SystemExit(f"{dataset}: merged P@16 mismatch")

        score_payload["datasets"][dataset] = {
            "indices": indices,
            "scores": score_matrix,
            "avg_at_16": avg_at_16,
            "pass_at_16": pass_at_16,
            "num_problems": len(score_matrix),
        }

    temporary = args.archive_dir.with_name(args.archive_dir.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    shutil.copy2(args.train_root / "TRAINING_COMPLETE.json", temporary)
    shutil.copy2(args.eval_root / "EVALUATION_COMPLETE.json", temporary)
    shutil.copytree(args.train_root / "source_snapshot", temporary / "source_snapshot")
    scores_path = temporary / "ORIGINAL_GRADER_SCORES.json.gz"
    with gzip.open(scores_path, "wt", encoding="utf-8", compresslevel=9) as stream:
        json.dump(score_payload, stream, separators=(",", ":"), sort_keys=True)

    report = {
        "status": "complete",
        "method": training["method"],
        "objective": training["objective"],
        "data_scale": training["data_scale"],
        "dataset_rows": training["dataset_rows"],
        "avg_at_16": evaluation["mean_acc"],
        "pass_at_16": evaluation["pass_at_16"],
        "six_set_mean_avg_at_16": evaluation["six_set_mean_avg_at_16"],
        "six_set_mean_pass_at_16": evaluation["six_set_mean_pass_at_16"],
        "model_sha256": training["model_sha256"],
        "score_archive_sha256": sha256(scores_path),
        "checkpoint_retention": "temporary checkpoint deleted after verified score archive",
    }
    (temporary / "RESULT.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    args.archive_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temporary, args.archive_dir)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
