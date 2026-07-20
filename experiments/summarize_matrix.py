#!/usr/bin/env python3
"""Build the incremental and final Avg@16/P@16 comparison tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


SCALES = ("10k", "30k", "100k")
METHODS = (
    ("sft", "SFT"),
    ("dft", "DFT"),
    ("harmo_saft", "Harmo-SAFT"),
    ("asft", "ASFT"),
    ("prift_mass", "PriFT-mass"),
    ("ours", "Ours (SCOPE-E)"),
)
DATASETS = (
    ("math_oai", "MATH-500"),
    ("minerva_math", "Minerva"),
    ("olympiadbench", "Olympiad"),
    ("aime24", "AIME24"),
    ("aime25", "AIME25"),
    ("amc23", "AMC23"),
)


def fmt(value):
    return "" if value is None else f"{float(value):.2f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()

    payload = {"status": "in_progress", "scales": {}}
    missing = []
    markdown = [
        "# Unified-SFT NuminaMath scale matrix",
        "",
        "All entries use Qwen2.5-Math-1.5B Base, seed 1, one epoch, global batch 256, "
        "micro-batch 4/GPU, max length 2048, learning rate 5e-5, and original-grader "
        "qwen25-math-cot sampling with n=16, temperature=1, top-p=1.",
        "",
    ]
    for scale in SCALES:
        headers = ["Method"]
        for _, label in DATASETS:
            headers.extend([f"{label} Avg@16", f"{label} P@16"])
        headers.extend(["Mean Avg@16", "Mean P@16"])
        rows = []
        scale_payload = {}
        for method, label in METHODS:
            path = args.archive_root / scale / method / "RESULT.json"
            if path.is_file():
                result = json.loads(path.read_text())
                if result.get("status") != "complete":
                    raise SystemExit(f"invalid result sentinel: {path}")
                scale_payload[method] = result
                row = [label]
                for dataset, _ in DATASETS:
                    row.extend(
                        [
                            fmt(result["avg_at_16"][dataset]),
                            fmt(result["pass_at_16"][dataset]),
                        ]
                    )
                row.extend(
                    [
                        fmt(result["six_set_mean_avg_at_16"]),
                        fmt(result["six_set_mean_pass_at_16"]),
                    ]
                )
            else:
                missing.append(f"{scale}/{method}")
                row = [label] + [""] * (len(headers) - 1)
            rows.append(row)
        payload["scales"][scale] = scale_payload
        markdown.extend(
            [
                f"## {scale.upper()}",
                "",
                "| " + " | ".join(headers) + " |",
                "| " + " | ".join(["---"] * len(headers)) + " |",
            ]
        )
        markdown.extend("| " + " | ".join(row) + " |" for row in rows)
        markdown.append("")

    if not missing:
        payload["status"] = "complete"
    payload["missing"] = missing
    args.archive_root.mkdir(parents=True, exist_ok=True)
    (args.archive_root / "MATRIX_RESULTS.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    (args.archive_root / "MATRIX_RESULTS.md").write_text("\n".join(markdown) + "\n")
    print(f"matrix status={payload['status']} missing={len(missing)}")
    if args.require_complete and missing:
        raise SystemExit("matrix incomplete: " + ", ".join(missing))


if __name__ == "__main__":
    main()
