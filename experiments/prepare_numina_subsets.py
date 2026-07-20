#!/usr/bin/env python3
"""Create auditable 10K/30K/100K prefixes from one NuminaMath source.

The script preserves row order and Arrow schema.  The 100K train file and the
shared validation file are hard-linked when possible, so constructing the
cohort does not duplicate the large source parquet on the training volume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import pyarrow.parquet as pq


SCALES = {"10k": 10_000, "30k": 30_000, "100k": 100_000}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_rows_sha256(table) -> str:
    digest = hashlib.sha256()
    for batch in table.to_batches(max_chunksize=1024):
        for row in batch.to_pylist():
            encoded = json.dumps(
                row,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
    return digest.hexdigest()


def link_or_copy(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("/root/sjw/data/target_sft_numina100k"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/root/sjw/data/unified_numina"),
    )
    args = parser.parse_args()

    source_train = args.source_dir / "train.parquet"
    source_val = args.source_dir / "val.parquet"
    source_table = pq.read_table(source_train)
    if source_table.num_rows != 100_000:
        raise SystemExit(
            f"expected exactly 100000 source rows, got {source_table.num_rows}"
        )

    source_train_sha = file_sha256(source_train)
    source_val_sha = file_sha256(source_val)
    args.output_root.mkdir(parents=True, exist_ok=True)
    cohort = {}
    for scale, rows in SCALES.items():
        directory = args.output_root / scale
        if directory.exists():
            raise SystemExit(f"refusing to overwrite existing cohort: {directory}")
        directory.mkdir(parents=True)
        train_target = directory / "train.parquet"
        val_target = directory / "val.parquet"
        subset = source_table.slice(0, rows)
        if rows == source_table.num_rows:
            link_or_copy(source_train, train_target)
        else:
            pq.write_table(subset, train_target, compression="snappy")
        link_or_copy(source_val, val_target)

        manifest = {
            "status": "complete",
            "dataset": f"AI-MO/NuminaMath-CoT:first-{rows}",
            "scale": scale,
            "rows": rows,
            "selection": "ordered prefix [0, rows) of the shared 100K source",
            "source_train": str(source_train.resolve()),
            "source_train_sha256": source_train_sha,
            "source_val_sha256": source_val_sha,
            "canonical_rows_sha256": canonical_rows_sha256(subset),
            "train_parquet_sha256": file_sha256(train_target),
            "val_parquet_sha256": file_sha256(val_target),
            "schema": str(subset.schema),
        }
        (directory / "dataset_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        cohort[scale] = manifest
        print(json.dumps(manifest, indent=2, sort_keys=True))

    (args.output_root / "COHORT_MANIFEST.json").write_text(
        json.dumps(cohort, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
