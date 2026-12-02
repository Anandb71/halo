"""Keep the original Nano training examples and add balanced scope pairs."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import evidence_mask as evidence
import holdout_fourth as fourth
import scope_training as scope
from curriculum import audit_isolation
from meters import read_index, write_jsonl
from replay_bf16 import CORPUS, freeze_corpus, sha
from validate_nf4_holdout import write_json

SEED = 107027
STEPS = 120


def shared_scope_pairs():
    grouped = defaultdict(list)
    for row in scope.train_rows():
        if row["kind"] in scope.PAIR_FLIPS:
            grouped[row["group"]].append(row)

    by_kind_and_layout = defaultdict(list)
    for key in sorted(grouped):
        pair = grouped[key]
        if len(pair) != 2 or len({(arm["kind"], arm["layout"]) for arm in pair}) != 1:
            raise ValueError(f"Scope family must contain both arms of one contrast: {key}")
        by_kind_and_layout[pair[0]["kind"], pair[0]["layout"]].append(pair)

    rng = Random(SEED)
    selected = []
    layouts = range(len(scope.LAYOUTS))
    for index, kind in enumerate(scope.PAIR_FLIPS):
        twice = {index, (index + len(layouts) // 2) % len(layouts)}
        for layout in layouts:
            for pair in rng.sample(by_kind_and_layout[kind, layout], 1 + int(layout in twice)):
                selected.extend(pair)

    if (
        Counter(row["kind"] for row in selected) != dict.fromkeys(scope.PAIR_FLIPS, 16)
        or Counter(row["layout"] for row in selected) != dict.fromkeys(layouts, 16)
    ):
        raise ValueError("Scope supplement must balance contrast types and layouts")
    audit_isolation(selected, fourth.build())
    return selected


def generate(directory):
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError("Use a new or empty mixed-training directory")

    with TemporaryDirectory(prefix="halo-nano-mix-original-") as scratch:
        original_path = Path(scratch)
        evidence.generate(original_path)
        freeze_corpus(original_path)
        original = read_index(original_path / "train.jsonl")

    scope_rows = shared_scope_pairs()
    supplement = [{"id": row["id"], "messages": scope.training_messages(row)} for row in scope_rows]
    rows = [*original.values(), *supplement]
    if len(original) != 384 or len(rows) != STEPS * 4 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Expected all 384 original rows and 96 distinct scope rows")
    Random(SEED + 1).shuffle(rows)
    output = directory / "train.jsonl"
    write_jsonl(output, rows)
    proof = {
        "mix_seed": SEED,
        "train_rows": len(rows),
        "train_sha256": sha(output),
        "original_train_rows": len(original),
        "original_train_sha256": CORPUS["train.jsonl"],
        "scope_rows_added": len(supplement),
        "scope_pairs_by_kind": {key: count // 2 for key, count in Counter(row["kind"] for row in scope_rows).items()},
        "scope_pairs_by_layout": {
            str(key): count // 2 for key, count in Counter(row["layout"] for row in scope_rows).items()
        },
        "optimizer_steps": STEPS,
        "gradient_accumulation_steps": 4,
        "warmup_steps": 4,
        "dev_eval_input_sha256": {str(seed): scope.FROZEN[seed]["eval_inputs.jsonl"] for seed in scope.SEEDS},
        "independent_eval_input_sha256": fourth.FROZEN["eval_inputs.jsonl"],
    }
    write_json(directory / "mixed-training.json", proof)
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(generate(args.directory), sort_keys=True, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))
