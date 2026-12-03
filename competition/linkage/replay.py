"""Evaluate Ministral models on the three frozen linkage splits."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import BadZipFile

import independent
from evaluate import load_generator, predict
from generate import LANGUAGES, generate, json_text
from score import read_index, score

HERE = Path(__file__).resolve().parent
AUDIT = HERE / "results" / "linkage64-multiseed-audited.json"
SEEDS = (73121, 73127, 73139)
PILOT_SEED = 73111
SIDES = ("base", "adapter")
COUNTS = (
    "cases",
    "linkage_exact_matches",
    "malformed_answers",
    "gold_missing_receipts",
    "false_receipt_links",
    "wrong_document_id_cases",
)


def verify_files(directory, expected):
    for filename, expected_sha256 in expected.items():
        with (directory / filename).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected_sha256:
            raise ValueError(f"SHA-256 differs for {directory.name}/{filename}")


def load_audit():
    audit = json.loads(AUDIT.read_bytes())
    for filename, expected in audit["source_sha256"].items():
        source = (HERE / filename).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(source).hexdigest() != expected:
            raise ValueError(f"Measured source differs for {filename}")
    return audit


def stage_splits(scratch, audit):
    scratch.mkdir(parents=True, exist_ok=True)
    if any(scratch.iterdir()):
        raise ValueError("Choose an empty scratch directory for the replay")
    training = {"train.jsonl": audit["split_audit"]["shared_train_sha256"]}
    for seed in SEEDS:
        directory = scratch / f"seed-{seed}"
        directory.mkdir()
        generate(directory, train_count=384, eval_count=96, train_seed=42001, eval_seed=seed)
        verify_files(directory, training | audit["eval_sha256"][str(seed)])


def infer(scratch, side, adapter):
    """Load one model in this process and save all its raw completions."""
    if side == "adapter" and adapter is None:
        raise ValueError("An adapter directory is required for adapter inference")
    complete = load_generator(adapter if side == "adapter" else None, "cuda")
    generated = [scratch / f"seed-{seed}" for seed in SEEDS]
    optional = [scratch / name for name in independent.CONDITIONS if (scratch / name).is_dir()]
    for directory in generated + optional:
        predict(directory, directory / f"{side}.jsonl", lambda: complete, batch_size=4)


def score_generated(directory, side):
    train, inputs, gold, predictions = (
        read_index(directory / name)
        for name in ("train.jsonl", "eval_inputs.jsonl", "eval_gold.jsonl", f"{side}.jsonl")
    )
    if list(predictions) != list(inputs):
        raise ValueError(f"Prediction order differs for {side}/{directory.name}")
    return score(train, inputs, gold, predictions)


def score_side(scratch, side):
    per_seed = {seed: score_generated(scratch / f"seed-{seed}", side) for seed in SEEDS}
    scores = per_seed.values()
    aggregate = {field: sum(row[field] for row in scores) for field in COUNTS}
    aggregate["linkage_exact_match"] = aggregate["linkage_exact_matches"] / aggregate["cases"]
    aggregate["false_receipt_link_rate"] = aggregate["false_receipt_links"] / aggregate["gold_missing_receipts"]
    aggregate["by_language"] = {
        language: {
            field: sum(row["by_language"][language][field] for row in scores)
            for field in ("cases", "exact_matches")
        }
        for language in LANGUAGES
    }
    return {"per_seed": per_seed, "aggregate": aggregate}


def score_comparison(scratch):
    return {side: score_side(scratch, side) for side in SIDES}


def score_independent(scratch):
    train = scratch / f"seed-{SEEDS[0]}" / "train.jsonl"
    return {name: independent.score_condition(scratch / name, train) for name in independent.CONDITIONS}


def save_report(scratch, report):
    path = scratch / "release-replay-report.json"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json_text(report) + "\n")
    return report


def launch_inference(scratch, side, adapter):
    command = [sys.executable, str(Path(__file__).resolve()), "infer", str(scratch), side]
    if adapter is not None:
        command.append(str(adapter))
    environment = os.environ | {"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
    subprocess.run(command, check=True, env=environment, stdout=sys.stderr)


def evaluate_model(scratch, adapter=None):
    audit = load_audit()
    side = "adapter" if adapter is not None else "base"
    checkpoint = None
    if adapter is not None:
        checkpoint = {name: independent.sha(adapter / name) for name in audit["checkpoint_sha256"]}
    stage_splits(scratch, audit)
    launch_inference(scratch, side, adapter)
    if checkpoint is not None:
        verify_files(adapter, checkpoint)

    training = {"train.jsonl": audit["split_audit"]["shared_train_sha256"]}
    raw = {}
    for seed in SEEDS:
        directory = scratch / f"seed-{seed}"
        verify_files(directory, training | audit["eval_sha256"][str(seed)])
        raw[seed] = independent.sha(directory / f"{side}.jsonl")
    result = score_side(scratch, side)
    return save_report(scratch, {"side": side, "checkpoint_sha256": checkpoint, "prediction_sha256": raw, **result})


def compare(scratch, adapter, independent_root=None):
    audit = load_audit()
    expected = audit["checkpoint_sha256"]
    verify_files(adapter, expected)
    stage_splits(scratch, audit)
    if independent_root is not None:
        independent.stage(scratch, independent_root)
    for side in SIDES:
        launch_inference(scratch, side, adapter)
    verify_files(adapter, expected)
    result = {"checkpoint_sha256": expected, **score_comparison(scratch)}
    if independent_root is not None:
        result["independent_prompt_conditions"] = score_independent(scratch)
    return save_report(scratch, result)


def audit_archives(scratch, root):
    audit = load_audit()
    pilot_record = json.loads((HERE / "results" / "selected-pilot.json").read_bytes())
    pilot_meta = pilot_record["generated_pilot"]
    checkpoint = audit["checkpoint_sha256"]
    stage_splits(scratch, audit)
    independent.stage(scratch, root)
    holdout_archives = independent.archived_predictions(scratch, root, checkpoint)
    pilot_dir = scratch / f"seed-{PILOT_SEED}"
    generate(pilot_dir, train_count=384, eval_count=96, train_seed=42001, eval_seed=PILOT_SEED)
    verify_files(pilot_dir, pilot_meta["dataset_sha256"])
    pilot_scores = {}
    with independent.open_archive(root / independent.PILOT_NAME, independent.PILOT_SHA) as archive:
        metadata = json.loads(archive.read("provenance.json"))
        if (
            metadata["source_commit"] != independent.SOURCE
            or metadata["source_sha256"] != audit["source_sha256"]
            or metadata["dataset_sha256"] != pilot_meta["dataset_sha256"]
            or metadata["optimizer_steps"] != 64
        ):
            raise ValueError("Pilot source, data or trainer provenance differs")
        for name, expected in checkpoint.items():
            with archive.open(f"checkpoints/checkpoint-64/{name}") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"The measured adapter differs in {name}")
        for side in SIDES:
            raw = pilot_dir / f"{side}.jsonl"
            raw.write_bytes(archive.read(f"results/{side}.jsonl"))
            independent.checked(raw, audit["pilot_prediction_sha256"][side])
            pilot_scores[side] = score_generated(pilot_dir, side)
            if pilot_scores[side] != metadata[f"{side}_metrics"]:
                raise ValueError(f"The archived pilot score differs for {side}")

    with independent.open_archive(root / audit["validation_archive"], audit["validation_archive_sha256"]) as archive:
        summary = json.loads(archive.read("summary.json"))
        if (
            summary["checkpoint_sha256"] != checkpoint
            or summary["pilot_archive_sha256"] != independent.PILOT_SHA
            or summary["source_commit"] != independent.SOURCE
            or summary["train_sha256"] != independent.TRAIN_SHA
        ):
            raise ValueError("Validation archive does not match the archived pilot and training data")
        for side in SIDES:
            for seed in SEEDS:
                directory = scratch / f"seed-{seed}"
                raw = directory / f"{side}.jsonl"
                raw.write_bytes(archive.read(f"{side}/{seed}.jsonl"))
                independent.checked(raw, audit["raw_prediction_sha256"][side][str(seed)])
                if score_generated(directory, side) != json.loads(archive.read(f"{side}/{seed}.json")):
                    raise ValueError(f"Archived and replayed scores differ for {side}/{seed}")

    prompt_conditions = score_independent(scratch)
    for name, condition in (
        ("independent-original", "original"),
        ("independent-explicit-contract", "explicit_contract"),
    ):
        recorded = pilot_record["independent_holdouts"][condition]
        observed = prompt_conditions[name]
        if observed["corpus_sha256"] != recorded["inputs_and_gold_sha256"]:
            raise ValueError(f"Selected independent corpus proof differs for {condition}")
        for side in SIDES:
            score_proof = recorded["results"][side]
            if (
                observed["scores"][side]["strict"] != score_proof["metrics"]
                or observed["scores"][side]["raw_sha256"] != score_proof["prediction_sha256"]
            ):
                raise ValueError(f"Selected independent raw score proof differs for {condition}/{side}")

    return save_report(
        scratch,
        {
            "measurement": "archived_h100_raw_prediction_rescore",
            "source_commit": independent.SOURCE,
            "source_sha256": audit["source_sha256"],
            "checkpoint_sha256": checkpoint,
            "decoding": pilot_record["decoding"],
            "archives_sha256": {
                "pilot": independent.PILOT_SHA,
                "three_seed_validation": audit["validation_archive_sha256"],
                **holdout_archives,
            },
            "generated_pilot": pilot_scores,
            "generated_three_seed_validation": score_comparison(scratch),
            "independent_prompt_conditions": prompt_conditions,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("evaluate", help="Evaluate the native base or one local adapter on all three seeds")
    single.add_argument("scratch", type=Path)
    single.add_argument(
        "--adapter", metavar="DIRECTORY", help="Local LoRA checkpoint directory. Omit for the pinned base."
    )
    paired = commands.add_parser("compare", help="Run the matched comparison and print strict metrics")
    paired.add_argument("scratch", type=Path)
    paired.add_argument("adapter", type=Path)
    paired.add_argument("--independent-root", type=Path, help="Evaluate both frozen private independent prompt sets")
    audit = commands.add_parser(
        "audit-archives", help="CPU rescore the original H100 archives and verify their hashes"
    )
    audit.add_argument("scratch", type=Path)
    audit.add_argument("artifact_root", type=Path)
    worker = commands.add_parser("infer", help="Generate raw predictions for one side in prepared scratch")
    worker.add_argument("scratch", type=Path)
    worker.add_argument("side", choices=SIDES)
    worker.add_argument("adapter", type=Path, nargs="?")
    args = parser.parse_args()
    try:
        if args.command == "infer":
            infer(args.scratch, args.side, args.adapter)
            return
        if args.command == "audit-archives":
            result = audit_archives(args.scratch.resolve(), args.artifact_root.resolve(strict=True))
        elif args.command == "evaluate":
            adapter = Path(args.adapter).resolve(strict=True) if args.adapter else None
            result = evaluate_model(args.scratch.resolve(), adapter)
        else:
            result = compare(args.scratch.resolve(), args.adapter.resolve(strict=True), args.independent_root)
    except (BadZipFile, KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    sys.stdout.write(json_text(result) + "\n")


if __name__ == "__main__":
    main()
