"""Evaluate the selected Nano retention corpus or replay its archived scores on CPU."""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import sys
import tarfile


ORIGINAL_ARCHIVE = "a9db197d9db35e55fa563706b748052ddbdf8a41c92dc1922b1876efb19143c6"
RETENTION_SOURCE = "927f7ad228862b9a4e97fe06dd968e78128e40bff26988cd8af86e8f4b3f035a"
REPLAY_SOURCE = "cf5d15c4694a790542dab4fe263d2f760591babf30b9c09f4e25a67bb407c3e8"
SELECTED = {
    "adapter_config.json": "34f41b50bc44929d629208eb6104b5ad982463f37c622c0c48a0eb13682f9c56",
    "adapter_model.safetensors": "50e674b8757bcf276a9e012c05a52bb7646b0370aa8dd2594f81d0b22909b30d",
}
DATA = ("train.jsonl", "eval_inputs.jsonl", "eval_gold.jsonl")


def emit(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def load_source(root):
    code = root / "competition/meters"
    for name, expected in {
        "retention_corpus.py": RETENTION_SOURCE,
        "replay_bf16.py": REPLAY_SOURCE,
    }.items():
        path = code / name
        if (
            path.is_symlink()
            or sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected
        ):
            raise ValueError(f"Reviewed Nano source differs: {name}")
    sys.path.insert(0, str(code))
    import replay_bf16 as replay
    import retention_corpus as retention

    if replay.REPO != root or Path(retention.__file__).resolve().parent != code:
        raise ValueError("Expected imports from the explicitly supplied Nano checkout")
    pins = (
        replay.SOURCE
        | retention.SOURCE
        | {
            "competition/meters/retention_corpus.py": RETENTION_SOURCE,
            "competition/meters/replay_bf16.py": REPLAY_SOURCE,
        }
    )
    replay.verify_source(pins)
    return replay, retention, pins


def packet_key(case, integer_wh):
    start = datetime.fromisoformat(case["start"])
    duration = int((datetime.fromisoformat(case["end"]) - start).total_seconds())
    readings = tuple(
        sorted(
            (
                row["meter"] == case["meter"],
                int((datetime.fromisoformat(row["utc"]) - start).total_seconds()),
                integer_wh(row),
            )
            for row in case["readings"]
        )
    )
    return duration, readings


def erasures(key):
    duration, readings = key
    return {
        (duration, readings[:index] + readings[index + 1 :])
        for index in range(len(readings))
    }


def one_reading_matches(training, evaluation):
    """Count eval packets at most one record insertion, deletion or substitution away."""
    whole = set(training)
    omitted = set().union(*(erasures(key) for key in whole))
    close = whole | omitted
    return sum(bool(key in close or erasures(key) & close) for key in evaluation)


def audit(directory):
    import evidence_mask as evidence
    import mixed_training as mixed
    import scope_training as scope
    import validate_nf4_holdout as holdout
    from curriculum import audit_isolation, integer_wh
    from meters import read_index
    from retention_corpus import CORPUS

    base_train = evidence.build_split("train")
    extra_train = mixed.shared_scope_pairs()
    train = base_train + extra_train
    observed = read_index(directory / "train.jsonl")
    expected = {
        row["id"]: [
            *evidence.render(row["case"], row["layout"]),
            {"role": "assistant", "content": evidence.make_mask(row["case"])},
        ]
        for row in base_train
    }
    expected.update({row["id"]: scope.training_messages(row) for row in extra_train})
    if (
        len(observed) != 480
        or {key: row["messages"] for key, row in observed.items()} != expected
    ):
        raise ValueError(
            "Training packet evidence is inconsistent with the sealed 480 rows"
        )
    splits = {scope.SEEDS[0]: evidence.build_split("eval")}
    splits.update({seed: holdout.build_holdout(seed) for seed in scope.SEEDS[1:]})
    train_keys = [packet_key(row["case"], integer_wh) for row in train]
    overlap = {}
    for seed, rows in splits.items():
        path = directory / "sealed" / str(seed) / "eval_inputs.jsonl"
        render = evidence.render if seed == scope.SEEDS[0] else holdout.messages
        observed = read_index(path)
        expected = {
            row["id"]: {
                "id": row["id"],
                "case": row["case"],
                "messages": render(row["case"], row["layout"]),
            }
            for row in rows
        }
        if list(observed) != list(expected) or observed != expected:
            raise ValueError(
                "Evaluation packet evidence is inconsistent with the frozen prompts"
            )
        audit_isolation(train, rows)
        near = one_reading_matches(
            train_keys, (packet_key(row["case"], integer_wh) for row in rows)
        )
        if near:
            raise ValueError(
                f"Found {near} evaluation packets within one reading edit of training on seed {seed}"
            )
        overlap[str(seed)] = {
            "cases": len(rows),
            "case_id_overlap": 0,
            "group_overlap": 0,
            "source_id_overlap": 0,
            "normalized_packet_overlap": 0,
            "one_reading_near_overlap": near,
        }
    for left, right in combinations(splits.values(), 2):
        audit_isolation(left, right)
    return {
        "files_sha256": {name: CORPUS[name] for name in DATA},
        "training_rows": len(train),
        "original_training_rows": len(base_train),
        "supplemental_training_rows": len(extra_train),
        "eval_splits_pairwise_exact_disjoint": True,
        "splits": overlap,
        "near_overlap_definition": "Same window duration and at most one reading inserted, deleted or replaced after normalizing meter scope, relative seconds and Wh. Ignores aliases, dates, source order and display units.",
    }


def prepare(scratch, replay, retention):
    if scratch.is_relative_to(replay.REPO):
        raise ValueError("Choose output scratch outside the reviewed checkout")
    scratch.mkdir(parents=True, exist_ok=True)
    if any(scratch.iterdir()):
        raise FileExistsError("Choose new or empty output scratch")
    retention.generate(scratch)
    return audit(scratch)


def score(scratch, predictions, proof):
    import evidence_mask as evidence
    from curriculum import fingerprints
    from meters import read_index, write_jsonl
    from report_nf4_holdouts import compact

    replies = read_index(predictions)
    if list(replies) != list(read_index(scratch / "eval_inputs.jsonl")):
        raise ValueError("Raw prediction IDs or order differ from the audited inputs")
    measured = evidence.score(scratch, predictions)
    splits = {}
    for seed in proof["splits"]:
        original = scratch / "sealed" / seed
        bound = scratch / f"score-{predictions.stem}-{seed}"
        bound.mkdir()
        # Use the selected model's training bytes in each scoring manifest.
        (bound / DATA[0]).write_bytes((scratch / DATA[0]).read_bytes())
        for name in DATA[1:]:
            (bound / name).write_bytes((original / name).read_bytes())
        manifest = json.loads((original / "manifest.json").read_bytes())
        manifest["counts"]["train"] = proof["training_rows"]
        manifest["file_sha256"] = fingerprints(bound)
        (bound / "manifest.json").write_bytes(emit(manifest).encode())
        subset = bound / "predictions.jsonl"
        write_jsonl(
            subset, (replies[key] for key in read_index(bound / "eval_inputs.jsonl"))
        )
        splits[seed] = compact(evidence.score(bound, subset))
    return {
        "raw_sha256": sha256(predictions.read_bytes()).hexdigest(),
        "aggregate": measured,
        "by_seed": splits,
    }


def archived_replay(archive, scratch, replay, proof):
    if replay.sha(archive) != ORIGINAL_ARCHIVE:
        raise ValueError("Expected the archived selected native RTX run")
    result = {}
    with tarfile.open(archive, "r:gz") as stream:
        names = Counter(member.name for member in stream.getmembers())

        def read(name):
            if names[name] != 1 or not stream.getmember(name).isfile():
                raise ValueError(f"Expected one original file: {name}")
            return stream.extractfile(name).read()

        for name in (*DATA, "manifest.json"):
            if read(name) != (scratch / name).read_bytes():
                raise ValueError(
                    f"The rebuilt file differs from the measured archive: {name}"
                )
        for name, expected in SELECTED.items():
            if (
                sha256(read(f"checkpoints/checkpoint-120/{name}")).hexdigest()
                != expected
            ):
                raise ValueError(
                    "The archived training output is not the selected adapter"
                )
        for arm in ("base", "adapter"):
            predictions = scratch / f"{arm}.jsonl"
            with predictions.open("xb") as output:
                output.write(read(predictions.name))
            result[arm] = score(scratch, predictions, proof)
            if result[arm]["aggregate"] != json.loads(read(f"{arm}-metrics.json")):
                raise ValueError(
                    f"Canonical replay drifted from the actual worker score: {arm}"
                )
    return {
        "archive_sha256": ORIGINAL_ARCHIVE,
        "selected_adapter_sha256": SELECTED,
        "arms": result,
    }


def evaluate(scratch, adapter, replay, retention, proof):
    import evidence_mask as evidence
    from eval_bf16_holdouts import adapter_hashes

    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
    hardware = replay.gpu_probe()
    checkpoint = adapter_hashes(adapter)
    preflight = evidence.preflight(scratch)
    if preflight != retention.PREFLIGHT:
        raise ValueError(
            "The actual retention corpus failed the measured tokenizer preflight"
        )
    output = scratch / ("base.jsonl" if adapter is None else "adapter.jsonl")
    evidence.predict(scratch, output, lambda: evidence.native_generator(adapter))
    if adapter_hashes(adapter) != checkpoint:
        raise ValueError("The supplied adapter changed during evaluation")
    return {
        "hardware": hardware,
        "preflight": preflight,
        "adapter_sha256": checkpoint,
        "matches_selected_adapter": checkpoint == SELECTED,
        "precision": "bf16",
        "attention": "sdpa",
        "generation": {
            "greedy": True,
            "batch_size": 1,
            "max_new_tokens": evidence.MAX_NEW_TOKENS,
        },
        "metrics": score(scratch, output, proof),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "evaluate"))
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--source-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--archive",
        type=Path,
        help="Exact selected archive for CPU replay in audit mode",
    )
    parser.add_argument(
        "--adapter",
        type=Path,
        help="Local adapter for evaluate mode. Omit for the base model",
    )
    args = parser.parse_args()
    if (args.action == "audit" and args.adapter is not None) or (
        args.action == "evaluate" and args.archive is not None
    ):
        parser.error("Use --adapter for evaluate or --archive for audit")
    scratch = args.scratch.resolve()
    adapter = args.adapter.resolve(strict=True) if args.adapter else None
    if adapter and scratch.is_relative_to(adapter):
        raise ValueError("Keep scratch outside the adapter directory")
    replay, retention, pins = load_source(args.source_root.resolve())
    proof = prepare(scratch, replay, retention)
    report = {"source_sha256": pins, "corpus_audit": proof}
    if args.archive is not None:
        report["archived_replay"] = archived_replay(
            args.archive, scratch, replay, proof
        )
    if args.action == "evaluate":
        report["native_evaluation"] = evaluate(
            scratch, adapter, replay, retention, proof
        )
    (scratch / "report.json").write_bytes(emit(report).encode())
    print(emit(report), end="")


if __name__ == "__main__":
    main()
