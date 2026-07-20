#!/usr/bin/env bash
set -euo pipefail

# One launcher for the complete controlled cohort.  The only method-specific
# argument passed to the trainer is loss.method (plus its preregistered scalar
# where applicable).

METHOD=${METHOD:-${1:-}}
case "${METHOD}" in
  sft|dft|harmo_saft|asft|prift_mass|ours) ;;
  *)
    echo "Usage: METHOD={sft|dft|harmo_saft|asft|prift_mass|ours} $0" >&2
    exit 2
    ;;
esac
DATA_SCALE=${DATA_SCALE:-${2:-}}
case "${DATA_SCALE}" in
  10k) EXPECTED_ROWS=10000; EXPECTED_STEPS=39 ;;
  30k) EXPECTED_ROWS=30000; EXPECTED_STEPS=117 ;;
  100k) EXPECTED_ROWS=100000; EXPECTED_STEPS=390 ;;
  *)
    echo "Usage: METHOD=<method> DATA_SCALE={10k|30k|100k} $0" >&2
    exit 2
    ;;
esac

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH=${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")
REPO_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
VERL_DIR=${VERL_DIR:-${REPO_DIR}/verl}
PYTHON_BIN=${PYTHON_BIN:-/root/miniconda3/envs/target_sft_official/bin/python}
TORCHRUN_BIN=${TORCHRUN_BIN:-/root/miniconda3/envs/target_sft_official/bin/torchrun}
MODEL_PATH=${MODEL_PATH:-/root/sjw/models/Qwen2.5-Math-1.5B-official-config}
DATA_ROOT=${DATA_ROOT:-/root/sjw/data/unified_numina}
DATA_DIR=${DATA_DIR:-${DATA_ROOT}/${DATA_SCALE}}
OUTPUT_DIR=${OUTPUT_DIR:-/tmp/unified_sft_runs/${DATA_SCALE}/${METHOD}}
SEED=${SEED:-1}
NPROC=${NPROC:-2}
TRAIN_SHA=$(sha256sum "${DATA_DIR}/train.parquet" | awk '{print $1}')
VAL_SHA=$(sha256sum "${DATA_DIR}/val.parquet" | awk '{print $1}')
"${PYTHON_BIN}" - "${DATA_DIR}/dataset_manifest.json" "${DATA_SCALE}" \
  "${EXPECTED_ROWS}" "${TRAIN_SHA}" "${VAL_SHA}" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
required = {
    "status": "complete",
    "scale": sys.argv[2],
    "rows": int(sys.argv[3]),
    "train_parquet_sha256": sys.argv[4],
    "val_parquet_sha256": sys.argv[5],
}
for key, expected in required.items():
    if manifest.get(key) != expected:
        raise SystemExit(
            f"dataset manifest mismatch for {key}: {manifest.get(key)!r} != {expected!r}"
        )
PY
[[ "${SEED}" == "1" && "${NPROC}" == "2" ]] || {
  echo "Registered comparison requires SEED=1 and NPROC=2" >&2
  exit 1
}
[[ ! -e "${OUTPUT_DIR}" ]] || {
  echo "Refusing to overwrite ${OUTPUT_DIR}" >&2
  exit 1
}

"${PYTHON_BIN}" - "${MODEL_PATH}/config.json" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text())
required = {"max_position_embeddings": 4096, "rope_theta": 10000.0}
for key, expected in required.items():
    if config.get(key) != expected:
        raise SystemExit(f"official Base config mismatch: {key}={config.get(key)!r}, expected {expected!r}")
PY

export PYTHONPATH="${VERL_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-/root/sjw/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}

cd "${VERL_DIR}"
MASTER_PORT=${MASTER_PORT:-$((33000 + RANDOM % 500))} "${TORCHRUN_BIN}" \
  --standalone --nnodes=1 --nproc_per_node="${NPROC}" \
  -m verl.trainer.fsdp_unified_sft_trainer \
  data.train_files="${DATA_DIR}/train.parquet" \
  data.val_files="${DATA_DIR}/val.parquet" \
  data.prompt_key=extra_info \
  data.response_key=extra_info \
  "data.prompt_dict_keys=['question']" \
  "data.response_dict_keys=['answer']" \
  data.train_batch_size=256 \
  data.micro_batch_size_per_gpu=4 \
  data.max_length=2048 \
  data.truncation=right \
  optim.lr=5e-5 \
  model.partial_pretrain="${MODEL_PATH}" \
  model.trust_remote_code=true \
  model.use_liger=true \
  model.enable_gradient_checkpointing=true \
  model.fsdp_config.model_dtype=bf16 \
  loss.method="${METHOD}" \
  loss.harmo_gamma=0.5 \
  loss.asft_kl_coef=0.03 \
  loss.ours_name=scope_e \
  loss.reference_model_path="${MODEL_PATH}" \
  loss.mass_threshold=0.5 \
  loss.mass_vocab_chunk=4096 \
  loss.reference_micro_batch_size=4 \
  trainer.default_local_dir="${OUTPUT_DIR}" \
  trainer.project_name=unified-sft-numina-matrix \
  trainer.experiment_name="${METHOD}-numina${DATA_SCALE}-official-seed${SEED}" \
  "trainer.logger=['console']" \
  trainer.default_hdfs_dir=null \
  trainer.test_freq=-1 \
  trainer.save_freq=-1 \
  trainer.total_epochs=1 \
  trainer.seed="${SEED}" \
  trainer.n_gpus_per_node="${NPROC}" \
  ulysses_sequence_parallel_size=1 \
  use_remove_padding=true

CHECKPOINT=${OUTPUT_DIR}/global_step_${EXPECTED_STEPS}
[[ -f "${CHECKPOINT}/model.safetensors" ]] || {
  echo "Training ended without the expected step-${EXPECTED_STEPS} checkpoint" >&2
  exit 1
}

SOURCE_SNAPSHOT=${OUTPUT_DIR}/source_snapshot
mkdir -p "${SOURCE_SNAPSHOT}"
cp "${VERL_DIR}/verl/trainer/fsdp_dft_trainer.py" "${SOURCE_SNAPSHOT}/"
cp "${VERL_DIR}/verl/trainer/fsdp_unified_sft_trainer.py" "${SOURCE_SNAPSHOT}/"
cp "${VERL_DIR}/verl/trainer/unified_objectives.py" "${SOURCE_SNAPSHOT}/"
cp "${VERL_DIR}/verl/trainer/prift_weights.py" "${SOURCE_SNAPSHOT}/"
cp "${VERL_DIR}/verl/trainer/config/sft_trainer.yaml" "${SOURCE_SNAPSHOT}/"
cp "${SCRIPT_PATH}" "${SOURCE_SNAPSHOT}/"
cp "${DATA_DIR}/dataset_manifest.json" "${SOURCE_SNAPSHOT}/"
cp "${MODEL_PATH}/config.json" "${SOURCE_SNAPSHOT}/base_config.json"

"${PYTHON_BIN}" - "${OUTPUT_DIR}" "${METHOD}" "${SEED}" "${EXPECTED_STEPS}" \
  "${TRAIN_SHA}" "${MODEL_PATH}" "${REPO_DIR}" "${DATA_SCALE}" \
  "${EXPECTED_ROWS}" "${VAL_SHA}" <<'PY'
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

output = Path(sys.argv[1])
method = sys.argv[2]
seed = int(sys.argv[3])
steps = int(sys.argv[4])
checkpoint = output / f"global_step_{steps}"
snapshot = output / "source_snapshot"

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

source_hashes = {
    path.name: sha256(path)
    for path in sorted(snapshot.iterdir())
    if path.is_file()
}
try:
    framework_commit = subprocess.check_output(
        ["git", "-C", sys.argv[7], "rev-parse", "HEAD"], text=True
    ).strip()
except Exception:
    framework_commit = None

report = {
    "status": "complete",
    "framework": "Unified-SFT",
    "method": method,
    "objective": "scope_e" if method == "ours" else method,
    "dataset": f"AI-MO/NuminaMath-CoT:first-{int(sys.argv[9])}",
    "data_scale": sys.argv[8],
    "dataset_rows": int(sys.argv[9]),
    "dataset_sha256": sys.argv[5],
    "validation_sha256": sys.argv[10],
    "base_model": str(Path(sys.argv[6]).resolve()),
    "base_max_position_embeddings": 4096,
    "base_rope_theta": 10000.0,
    "framework_commit": framework_commit,
    "upstream_prift_commit": "f0a8f03ffc93915887e983943c11b9d4e420f427",
    "source_sha256": source_hashes,
    "seed": seed,
    "optimizer_steps": steps,
    "global_batch_size": 256,
    "micro_batch_size_per_gpu": 4,
    "learning_rate": 5e-5,
    "max_length": 2048,
    "epochs": 1,
    "gradient_accumulation_normalization": "loss divided before backward",
    "harmo_gamma": 0.5,
    "asft_kl_coef": 0.03,
    "mass_threshold": 0.5,
    "checkpoint": str(checkpoint.resolve()),
    "model_sha256": sha256(checkpoint / "model.safetensors"),
}
temporary = output / "TRAINING_COMPLETE.json.tmp"
temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
os.replace(temporary, output / "TRAINING_COMPLETE.json")
print(json.dumps(report, indent=2, sort_keys=True))
PY
