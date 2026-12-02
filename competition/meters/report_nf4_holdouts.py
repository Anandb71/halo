"""Rescore the three sealed Nano evidence splits with the original scorer."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import evidence_mask as evidence
from validate_nf4_holdout import (
    ADAPTER,
    CASE_COUNT,
    CHECKPOINT,
    CORPUS,
    HELPER_SHA,
    HOLDOUT_SEED,
    HOLDOUTS,
    ORIGINAL_PROOF,
    PROOF_FILES,
    SOURCE_COMMIT,
    THIRD_SEED,
    checked_files,
    load,
)

FIRST_SEED = evidence.EVAL_SEED
SEEDS = (FIRST_SEED, HOLDOUT_SEED, THIRD_SEED)
FIRST_FILE_SHA = "b5184beda0bc5db8ac0773854f552549e9a61c9b32065b0bbf5e7a8266d4d18b"
SIDES = ("base", "adapter")
OUTPUTS = tuple(f"{side}{suffix}" for side in SIDES for suffix in (".jsonl", "-metrics.json", "-nf4.json"))


def verify(directory, seed, signature):
    if seed == FIRST_SEED:
        checked_files(directory, CORPUS | ORIGINAL_PROOF | {"file-sha256.json": FIRST_FILE_SHA})
        fingerprints = load(directory / "file-sha256.json")
    else:
        frozen = HOLDOUTS[seed]
        checked_files(directory, frozen)
        proof = load(directory / PROOF_FILES[seed])
        if (
            proof["source_commit"] != SOURCE_COMMIT
            or proof["corpus_sha256"] != frozen
            or proof["checkpoint_sha256"] != ADAPTER
            or proof["helper_sha256"] != HELPER_SHA
            or proof["original_run_proof_sha256"] != ORIGINAL_PROOF
            or proof["training_updates"] != 0
            or proof["eval_rows"] != CASE_COUNT
        ):
            raise ValueError(f"Seed {seed} has incompatible sealed provenance")
        fingerprints = proof["output_sha256"]
    if load(directory / "manifest.json")["seeds"]["eval"] != seed:
        raise ValueError(f"Expected evaluation seed {seed} in {directory}")
    checked_files(directory / CHECKPOINT, ADAPTER)
    checked_files(directory, {name: fingerprints[name] for name in OUTPUTS})

    scores = {}
    for side in SIDES:
        if load(directory / f"{side}-nf4.json") != signature:
            raise ValueError(f"Seed {seed} differs from the frozen {side} NF4 condition")
        scored = evidence.score(directory, directory / f"{side}.jsonl")
        if scored != load(directory / f"{side}-metrics.json") or scored["model_only"]["cases"] != CASE_COUNT:
            raise ValueError(f"Seed {seed} {side} stored metrics disagree with the raw responses")
        scores[side] = compact(scored)
    return scores


def compact(scored):
    model = scored["model_only"]
    policy = scored["reconciliation"]
    counts = ("cases", "exact", "invalid", "false_abstention", "missed_conflict")
    return {
        "model_only": {name: model[name] for name in ("cases", "mask_exact", "mask_invalid", "out_of_scope")},
        "reconciliation": {name: policy[name] for name in counts}
        | {
            "true_conflict_exact": policy["by_scenario"]["conflict"]["exact"],
            "true_conflicts": policy["by_scenario"]["conflict"]["cases"],
        },
        "by_paired_contrast": scored["by_paired_contrast"],
    }


def combine(splits):
    model, policy = Counter(), Counter()
    groups = defaultdict(Counter)
    for row in splits:
        model.update(row["model_only"])
        policy.update(row["reconciliation"])
        for kind, values in row["by_paired_contrast"].items():
            groups[kind].update(values)
    return {
        "model_only": dict(model) | {"mask_exact_rate": model["mask_exact"] / model["cases"]},
        "reconciliation": dict(policy) | {"exact_rate": policy["exact"] / policy["cases"]},
        "by_paired_contrast": dict(groups),
    }


def report(first, second, third):
    checked_files(first, {"base-nf4.json": ORIGINAL_PROOF["base-nf4.json"]})
    signature = load(first / "base-nf4.json")
    slices = {
        str(seed): verify(directory, seed, signature)
        for seed, directory in zip(SEEDS, (first, second, third), strict=True)
    }
    return {
        "measurement": "local_nf4_one_checkpoint_three_evaluation_seeds",
        "adapter_sha256": ADAPTER["adapter_model.safetensors"],
        "train_sha256": CORPUS["train.jsonl"],
        "per_seed": slices,
        "aggregate": {side: combine(row[side] for row in slices.values()) for side in SIDES},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "second", "third"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        result = report(args.first, args.second, args.third)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    sys.stdout.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
