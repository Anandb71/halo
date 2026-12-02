"""Score one native BF16 Nano model on the three frozen evidence splits."""

import argparse
import os
import sys
import time
from pathlib import Path

import evidence_mask as evidence
from evaluate import validate_adapter
from replay_bf16 import CORPUS, MODEL, PREFLIGHT, REPO, REVISION, STOCK_BASE, gpu_probe, sha, verify_source
from report_nf4_holdouts import SEEDS, combine, compact
from validate_nf4_holdout import CASE_COUNT, HOLDOUTS, checked_files, generate, write_json

FROZEN = {SEEDS[0]: CORPUS} | HOLDOUTS
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def adapter_hashes(adapter):
    if adapter is None:
        return {}
    for name in ADAPTER_FILES:
        path = adapter / name
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Expected a nonempty ordinary PEFT checkpoint file: {path}")
    validate_adapter(adapter)
    return {name: sha(adapter / name) for name in ADAPTER_FILES}


def evaluate(scratch, adapter=None):
    started = time.monotonic()
    source = verify_source()
    for helper in ("report_nf4_holdouts.py", "validate_nf4_holdout.py"):
        path = Path(__file__).resolve().with_name(helper)
        source[path.relative_to(REPO).as_posix()] = sha(path)
    scratch = scratch.resolve()
    adapter = adapter.resolve(strict=True) if adapter is not None else None
    if scratch.is_relative_to(REPO) or (adapter is not None and scratch.is_relative_to(adapter)):
        raise ValueError("Use fresh scratch outside the checkout and checkpoint")
    checkpoint = adapter_hashes(adapter)
    hardware = gpu_probe()
    scratch.mkdir(parents=True, exist_ok=True)
    if any(scratch.iterdir()):
        raise FileExistsError("Scratch must be a new or empty directory")

    directories = {seed: scratch / str(seed) for seed in SEEDS}
    first = directories[SEEDS[0]]
    evidence.generate(first)
    checked_files(first, CORPUS)
    for seed in SEEDS[1:]:
        generate(directories[seed], first / "train.jsonl", seed)
        checked_files(directories[seed], FROZEN[seed])

    preflights = {}
    for seed, directory in directories.items():
        preflight = evidence.preflight(directory)
        if (
            any(preflight[field] != PREFLIGHT[field] for field in PREFLIGHT if field != "max_eval_budget")
            or not 0 < preflight["max_eval_budget"] <= evidence.MAX_LENGTH
            or (seed == SEEDS[0] and preflight != PREFLIGHT)
        ):
            raise ValueError(f"Tokenizer or context proof differs for seed {seed}")
        preflights[seed] = preflight

    generation_start = time.monotonic()
    complete = evidence.native_generator(adapter)
    for directory in directories.values():
        evidence.predict(directory, directory / "predictions.jsonl", lambda: complete)
    generation_seconds = round(time.monotonic() - generation_start, 3)
    if adapter_hashes(adapter) != checkpoint:
        raise ValueError("The PEFT checkpoint changed during evaluation")

    per_seed = {}
    for seed, directory in directories.items():
        checked_files(directory, FROZEN[seed])
        predictions = directory / "predictions.jsonl"
        metrics = evidence.score(directory, predictions)
        if metrics["model_only"]["cases"] != CASE_COUNT:
            raise ValueError(f"Expected {CASE_COUNT} scored cases for seed {seed}")
        metrics_path = directory / "metrics.json"
        write_json(metrics_path, metrics)
        per_seed[str(seed)] = compact(metrics) | {
            "corpus_sha256": FROZEN[seed],
            "output_sha256": {path.relative_to(scratch).as_posix(): sha(path) for path in (predictions, metrics_path)},
            "tokenizer_preflight": preflights[seed],
        }

    report = {
        "measurement": "native_bf16_one_model_three_evaluation_seeds",
        "side": "base" if adapter is None else "adapter",
        "model": MODEL,
        "revision": REVISION,
        "precision": "bf16",
        "attention": "sdpa",
        "decoding": {
            "greedy": True,
            "batch_size": 1,
            "max_new_tokens": evidence.MAX_NEW_TOKENS,
            "context": evidence.MAX_LENGTH,
        },
        "hardware": hardware,
        "training_updates_this_command": 0,
        "stock_base_commit": STOCK_BASE,
        "adapter_sha256": checkpoint,
        "source_file_sha256": source,
        "runner_sha256": sha(Path(__file__)),
        "evaluation_seeds": list(SEEDS),
        "per_seed": per_seed,
        "aggregate": combine(per_seed.values()),
        "model_load_and_generation_seconds": generation_seconds,
        "wall_seconds": round(time.monotonic() - started, 3),
    }
    write_json(scratch / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path, help="New or empty output directory outside the checkout")
    parser.add_argument("--adapter", type=Path, help="Local PEFT checkpoint. Omit to score the base model")
    args = parser.parse_args()
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
    try:
        evaluate(args.scratch, args.adapter)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    sys.stdout.write((args.scratch / "report.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
