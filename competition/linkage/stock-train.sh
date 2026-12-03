#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  printf 'Usage: %s DATASET_REPO_ID DATASET_COMMIT\n' "$0" >&2
  exit 2
fi

checkout=$(pwd -P)
scratch_root=$(cd -- "${HALO_SCRATCH_ROOT:-${TMPDIR:-/tmp}}" && pwd -P)
if [[ $scratch_root == "$checkout" || $scratch_root == "$checkout/"* ]]; then
  printf 'Choose a scratch root outside the Halo checkout\n' >&2
  exit 2
fi
scratch=$(mktemp -d "$scratch_root/halo-ministral-linkage64.XXXXXXXX")

unset HF_TOKEN HF_TOKEN_PATH HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN
unset HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
export HF_ENDPOINT=https://huggingface.co
export HF_HOME="$scratch/hf" HF_DATASETS_CACHE="$scratch/hf/datasets"
export HF_HUB_CACHE="$scratch_root/halo-public-model-cache-$UID"
(umask 077 && mkdir -p -- "$HF_HUB_CACHE")
export HF_ASSETS_CACHE="$scratch/hf/assets" HF_XET_CACHE="$scratch/hf/xet" XDG_CACHE_HOME="$scratch/xdg"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$checkout" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
printf 'Halo stock replay scratch: %s\n' "$scratch"

python -B - "$scratch" "$1" "$2" <<'PY'
import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.request import urlopen

scratch = Path(sys.argv[1]).resolve()
repo, revision = sys.argv[2:]
if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}", repo) is None:
    raise SystemExit("Expected the public Hugging Face dataset repo ID")
if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
    raise SystemExit("Expected the exact 40-hex dataset commit")
trainer = Path("scripts/training/sft.py")
if not trainer.is_file() or hashlib.sha256(trainer.read_bytes()).hexdigest() != (
    "22b192b0451d3c5f1e7ab726921b18398146df791138309a5cb014b233a57ec6"
):
    raise SystemExit("Stock Halo trainer bytes differ from the e4048dd7 competition base")

prefix = f"https://huggingface.co/datasets/{repo}/resolve/{revision}"


def fetch(name, size, digest):
    with urlopen(f"{prefix}/{name}", timeout=30) as response:
        data = response.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"Pinned file differs: {name}")
    return data


train = fetch("data/train.jsonl", 777945, "5c4b83a3235f68f098874988fe6b94919319267a1afecd14e45c29f40bfee5a6")
recipe = fetch("recipes/ministral-lora.yaml", 1018, "b31b42ce79c86b6eaf3983abc65f3e0983cdf3aecca22f7fb26785b64a4fea43")
for field_prefix, filename in ((b"  - ", "train.jsonl"), (b"output_dir: ", "checkpoints")):
    anchor = field_prefix + b"/mnt/halo-procurement/" + filename.encode() + b"\n"
    if recipe.count(anchor) != 1:
        raise SystemExit(f"Pinned recipe is missing its expected {filename} path")
    path = json.dumps(str(scratch / filename)).encode()
    recipe = recipe.replace(anchor, field_prefix + path + b"\n", 1)

with (scratch / "train.jsonl").open("xb") as destination:
    destination.write(train)
with (scratch / "ministral-lora.yaml").open("xb") as destination:
    destination.write(recipe)
PY

exec python -B scripts/training/sft.py "$scratch/ministral-lora.yaml" \
  --max_steps=64 --save_steps=64 --warmup_steps=5 --attn_implementation=sdpa
