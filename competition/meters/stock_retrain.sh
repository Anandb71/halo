#!/usr/bin/env bash
set -euo pipefail

dataset_repo=${HALO_NANO_DATASET_REPO:?Set the public Hugging Face dataset repository}
dataset_commit=${HALO_NANO_DATASET_COMMIT:?Set the dataset commit SHA}
[[ $dataset_repo =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]
[[ $dataset_commit =~ ^[0-9a-f]{40}$ ]]

scratch_root=$(cd -- "${HALO_DATA_ROOT:-/tmp}" && pwd -P)
checkout=$(pwd -P)
if [[ $scratch_root == "$checkout" || $scratch_root == "$checkout/"* ]]; then
  printf 'Choose a scratch directory outside the Halo checkout\n' >&2
  exit 1
fi
scratch=$(mktemp -d "$scratch_root/halo-nano-retrain.XXXXXXXX")
export HF_HOME="$scratch/hf" HF_HUB_CACHE="$scratch/hf/hub" HF_DATASETS_CACHE="$scratch/hf/datasets"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled DO_NOT_TRACK=1
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1

python -B - "$dataset_repo" "$dataset_commit" "$scratch" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

repo, revision, directory = sys.argv[1:]
scratch = Path(directory)
expected = {
    "train.jsonl": "91e9a2f4eaa6f632327a2a60858daaac23bd7c05be13b7c200630d18b6f6b17f",
    "halo-sft.yaml": "8bb8fc3cef4684aad406abd227179da71cb5f06bf4e02c9a69be57e8b157a9a9",
}
for name, digest in expected.items():
    path = Path(hf_hub_download(repo_id=repo, filename=name, repo_type="dataset",
                                revision=revision, local_dir=scratch, token=False))
    with path.open("rb") as stream:
        if path.resolve() != scratch / name or hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise SystemExit(f"Frozen training input differs: {name}")

source = (scratch / "halo-sft.yaml").read_text(encoding="utf-8")
for field, filename in (("dataset", "train.jsonl"), ("output_dir", "checkpoints")):
    old = f'{field}: "/case/results/{filename}"\n'
    if source.count(old) != 1:
        raise SystemExit(f"Expected one archived {field} path")
    source = source.replace(old, f"{field}: {json.dumps(str(scratch / filename))}\n", 1)
(scratch / "recipe.yaml").write_text(source, encoding="utf-8", newline="\n")
PY

printf 'Halo training output directory %s\n' "$scratch/checkpoints"
python -B scripts/training/sft.py "$scratch/recipe.yaml"
