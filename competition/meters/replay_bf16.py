"""Run the frozen Nano evidence experiment on one competition GPU in native BF16."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from evaluate import MODEL, REVISION, TARGETS, validate_adapter

REPO = Path(__file__).resolve().parents[2]
SOURCE_COMMIT = "cccbff5b66a9b6d99497d5ee674c79a4e8301d29"
STOCK_BASE = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
EVIDENCE = "competition/meters/evidence_mask.py"
RECIPE = "competition/meters/nano4b-evidence-lora.yaml"
TRAINER = "scripts/training/sft.py"
TIME_LIMIT = 30 * 60
STEPS = 96
SOURCE = {
    EVIDENCE: "c2c851b22c212e7a4573e00ab892b5fc6b4deb63c5c387b3e13e7362d87cf7d9",
    "competition/meters/curriculum.py": "4bebc2e0e31d8b80c839edef2e994e7a2f3d83dc2f8ba5b313a173bb86bb4b35",
    "competition/meters/meters.py": "24990c4216ded3deb65fc6978b5ff3edaa338083067cd678e3afd82b9ac00815",
    "competition/meters/evaluate.py": "3eb3616360a5e08aaab9ff4bf1e27681cc9622e74e4fb58ede919b4241bd0ff8",
    RECIPE: "6c2d49765e7ec37b713918d924e2f68d63e1eba58e5a0e3132955e46ca0a9d12",
    TRAINER: "77ce469efdbdd446fb1e58dd77cf4c66588f73695d74aa0f7275aabb32b64165",
}
CORPUS = {
    "train.jsonl": "4e1b3b2277395e0563f18743af3a2c4929f3bcfe21fac9181a1cbd1681e06fce",
    "eval_inputs.jsonl": "df4788869719a666da1bf9fe625e453e43a557ec9a15d2481fcb919e4e8b3193",
    "eval_gold.jsonl": "2e9c1e34b9b8b2ebc81a2d9328a822f4d19cfcea2968fc5620ab27a9517ad9f0",
    "manifest.json": "5e62fc7b9448c882b9c27d218eb8dd3247be2a5a2b2f9f601f7c13e0468b8bb3",
}
PREFLIGHT = {
    "model": MODEL,
    "revision": REVISION,
    "eos_token_ids": [2, 11],
    "max_train_tokens": 345,
    "max_eval_budget": 356,
}
HARDWARE = {
    "H100": (r"\bH100\b", (9, 0), 72),
    "H200": (r"\bH200\b", (9, 0), 128),
    "B200": (r"\bB200\b", (10, 0), 160),
    "B300": (r"\bB300\b", (10, 3), 224),
    "RTX 6000 PRO": (r"\bRTX PRO (6000|Server 6000)\b", (12, 0), 88),
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def gpu_type(record):
    for name, (pattern, capability, min_gib) in HARDWARE.items():
        if (
            re.search(pattern, record["gpu_name"])
            and tuple(record["capability"]) == capability
            and record["memory_bytes"] >= min_gib * 1024**3
        ):
            return name
    raise ValueError("Expected one full H100, H200, B200, B300 or RTX PRO 6000")


def gpu_probe():
    import torch  # noqa: PLC0415

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Expose exactly one GPU with native BF16 support")
    gpu = torch.cuda.get_device_properties(0)
    record = {
        "gpu_name": gpu.name,
        "capability": list(torch.cuda.get_device_capability(0)),
        "memory_bytes": gpu.total_memory,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    record["hardware"] = gpu_type(record)
    return record


def verify_source(expected_files=SOURCE):
    actual = {}
    for name, expected in expected_files.items():
        raw = (REPO / name).read_bytes()
        if hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != expected:
            source = STOCK_BASE if name == TRAINER else SOURCE_COMMIT if name in SOURCE else "the retention source pin"
            raise ValueError(f"Inherited source differs from {source}: {name}")
        actual[name] = hashlib.sha256(raw).hexdigest()
    return actual


def freeze_corpus(scratch, expected=CORPUS):
    if {name: sha(scratch / name) for name in expected} != expected:
        raise ValueError("Frozen train, evaluation or split manifest differs")


def prepare_recipe(scratch, steps=STEPS):
    recipe = (REPO / RECIPE).read_text(encoding="utf-8")
    for field, old, new in (
        ("dataset", "/tmp/halo-meter-evidence/train.jsonl", scratch / "train.jsonl"),
        ("output_dir", "/tmp/halo-meter-evidence/checkpoints", scratch / "checkpoints"),
    ):
        marker = f"{field}: {old}\n"
        if recipe.count(marker) != 1:
            raise ValueError(f"Expected one stock {field} path")
        recipe = recipe.replace(marker, f"{field}: {json.dumps(str(new))}\n")
    if steps != STEPS:
        for field in ("max_steps", "save_steps"):
            marker = f"{field}: {STEPS}\n"
            if recipe.count(marker) != 1:
                raise ValueError(f"Expected one stock {field} value")
            recipe = recipe.replace(marker, f"{field}: {steps}\n")
    path = scratch / "recipe.yaml"
    path.write_text(recipe, encoding="utf-8", newline="\n")
    return path


def checkpoint_hashes(checkpoint, steps=STEPS):
    validate_adapter(checkpoint)
    config = load(checkpoint / "adapter_config.json")
    state = load(checkpoint / "trainer_state.json")
    reports = {row["step"]: row for row in state["log_history"] if "loss" in row}
    if (
        config["r"] != 16
        or config["lora_alpha"] != 32
        or set(config["target_modules"]) != TARGETS
        or state["global_step"] != steps
        or set(reports) != set(range(1, steps + 1))
        or any(not (math.isfinite(row["loss"]) and math.isfinite(row["grad_norm"])) for row in reports.values())
    ):
        raise ValueError(f"Expected a finite, {steps}-step native rank-16 attention adapter")
    files = sorted(checkpoint.rglob("*"))
    if any(path.is_symlink() for path in files):
        raise ValueError("Unexpected symlink inside native checkpoint")
    if (checkpoint / "adapter_model.safetensors").stat().st_size == 0:
        raise ValueError("The native adapter is empty")
    return {path.relative_to(checkpoint).as_posix(): sha(path) for path in files if path.is_file()}


def replay(scratch, retention=False):
    start = time.monotonic()
    deadline = start + TIME_LIMIT
    steps, corpus, preflight, source_pins = STEPS, CORPUS, PREFLIGHT, SOURCE
    generate = [EVIDENCE, "generate"]
    if retention:
        import retention_corpus  # noqa: PLC0415

        steps, corpus, preflight = retention_corpus.STEPS, retention_corpus.CORPUS, retention_corpus.PREFLIGHT
        source_pins = SOURCE | retention_corpus.SOURCE
        generate = [Path(retention_corpus.__file__).resolve()]
    inherited = verify_source(source_pins)
    scratch = scratch.resolve()
    if scratch.is_relative_to(REPO):
        raise ValueError("Use an output directory outside the source checkout")
    scratch.mkdir(parents=True, exist_ok=True)
    if any(scratch.iterdir()):
        raise FileExistsError("Scratch must be a new or empty directory")
    logs = scratch / "logs"
    logs.mkdir()
    env = os.environ | {
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "WANDB_MODE": "disabled",
        "DO_NOT_TRACK": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if retention:
        env["PYTHONPATH"] = str(REPO)
    timings, commands = {}, {}

    def run(stage, arguments, stdout=None):
        limit = deadline - time.monotonic()
        if limit <= 0:
            raise TimeoutError("The 30-minute replay deadline elapsed")
        command = [sys.executable, "-B", *map(str, arguments)]
        commands[stage] = command
        output = stdout or logs / f"{stage}.out"
        stage_start = time.monotonic()
        with output.open("xb") as out, (logs / f"{stage}.err").open("xb") as err:
            try:
                subprocess.run(command, cwd=REPO, env=env, stdout=out, stderr=err, timeout=limit, check=True)
            except (subprocess.SubprocessError, OSError) as error:
                raise RuntimeError(f"Replay stage {stage} failed. See {logs / f'{stage}.err'}") from error
        timings[stage] = round(time.monotonic() - stage_start, 3)

    hardware_path = scratch / "hardware.json"
    run("hardware", [Path(__file__).resolve(), "--probe-device"], hardware_path)
    hardware = load(hardware_path)
    if hardware["hardware"] != gpu_type(hardware):
        raise ValueError("Native hardware proof is inconsistent")
    run("generate", [*generate, scratch])
    freeze_corpus(scratch, corpus)
    preflight_path = scratch / "preflight.json"
    run("preflight", [EVIDENCE, "preflight", scratch], preflight_path)
    if load(preflight_path) != preflight:
        raise ValueError("Tokenizer or context proof differs from the frozen experiment")
    recipe = prepare_recipe(scratch, steps)

    base = scratch / "base.jsonl"
    adapter = scratch / "adapter.jsonl"
    checkpoint = scratch / "checkpoints" / f"checkpoint-{steps}"
    run("base", [EVIDENCE, "predict", scratch, base])
    run("train", [TRAINER, recipe])
    saved = checkpoint_hashes(checkpoint, steps)
    run("adapter", [EVIDENCE, "predict", scratch, adapter, "--adapter", checkpoint])
    if saved != checkpoint_hashes(checkpoint, steps):
        raise ValueError("The saved adapter changed during inference")
    for side, source in (("base", base), ("adapter", adapter)):
        run(f"score-{side}", [EVIDENCE, "score", scratch, source], scratch / f"{side}-metrics.json")
    freeze_corpus(scratch, corpus)
    if time.monotonic() >= deadline:
        raise TimeoutError("The 30-minute replay deadline elapsed")

    outputs = (
        "hardware.json",
        "preflight.json",
        "recipe.yaml",
        "base.jsonl",
        "adapter.jsonl",
        "base-metrics.json",
        "adapter-metrics.json",
    )
    result = {
        "source_commit": SOURCE_COMMIT,
        "stock_base_commit": STOCK_BASE,
        "source_git_blob_sha256": source_pins,
        "source_file_sha256": inherited,
        "runner_sha256": sha(Path(__file__)),
        "corpus_sha256": corpus,
        "output_sha256": {name: sha(scratch / name) for name in outputs},
        "checkpoint_directory": checkpoint.relative_to(scratch).as_posix(),
        "checkpoint_sha256": saved,
        "hardware": hardware,
        "model": MODEL,
        "revision": REVISION,
        "precision": "bf16",
        "attention": "sdpa",
        "optimizer_steps": steps,
        "decoding": {"greedy": True, "batch_size": 1, "max_new_tokens": 8, "context": 512},
        "commands": commands,
        "wall_seconds": timings,
        "total_wall_seconds": round(time.monotonic() - start, 3),
    }
    if retention:
        result["curriculum_source_commit"] = retention_corpus.SOURCE_COMMIT
        result["curriculum_runner_sha256"] = sha(Path(retention_corpus.__file__))
    with (scratch / "provenance.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", nargs="?", type=Path)
    parser.add_argument("--retention", action="store_true", help="Replay the pinned 480-row curriculum for 120 updates")
    parser.add_argument("--probe-device", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe_device:
        sys.stdout.write(json.dumps(gpu_probe(), sort_keys=True) + "\n")
        return
    if args.scratch is None:
        parser.error("Choose a new scratch directory outside the checkout")
    try:
        report = replay(args.scratch, retention=args.retention)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    summary = {"hardware": report["hardware"]["hardware"], "total_wall_seconds": report["total_wall_seconds"]}
    sys.stdout.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
