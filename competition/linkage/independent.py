"""Replay and audit the two frozen prompt conditions of one independent holdout."""

import hashlib
import json
from shutil import copyfile
from zipfile import ZipFile

import score as linkage
from generate import digest

SOURCE = "e5a2457d718c30e23bff50a3c4458b6debe24309"
TRAIN_SHA = "5c4b83a3235f68f098874988fe6b94919319267a1afecd14e45c29f40bfee5a6"
GOLD_SHA = "8db67a683076a35db2363976aa5a2f7d49abaa9d7d373222a62558a90e19b585"
PILOT_NAME = "modal-procurement-pilot-linkage64-20261202-125212.zip"
PILOT_SHA = "1e5afe0a494ed9eb69991e5de4b386489fd6d221e5f332fca83eabea6d52eb76"
LAYOUTS = frozenset(("intake-register", "archive-cards"))
CONDITIONS = {
    "independent-original": (
        "ministral-linkage-holdout",
        "fd8e7c99a6031894349a56b330ccfd0517f0d72fd6950c5e339fe6360fb3a6b2",
        "modal-procurement-holdout-linkage-mounted-20261202-131141.zip",
        "7f39fd90f23c93461b49d6fa9ecb63146404d305022d2c780579fdad8fd1d85a",
    ),
    "independent-explicit-contract": (
        "ministral-linkage-holdout-contract",
        "55cd7e1a983398b4579cd91264f066bb9ca1164faf82df2d907a0cf227468ede",
        "modal-procurement-holdout-linkage-contract-20261202-131927.zip",
        "f864de9a8c108a621fe96858158a5e22dac86040aa48a905d24b6cbc2302c82d",
    ),
}
SIDES = ("base", "adapter")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA-256 differs for {path}")


def open_archive(path, expected):
    checked(path, expected)
    archive = ZipFile(path)
    if archive.testzip() is not None or len(set(archive.namelist())) != len(archive.namelist()):
        archive.close()
        raise ValueError(f"Corrupt or duplicate archive entries in {path.name}")
    return archive


def frozen_corpus(directory, condition):
    _, input_sha, _, _ = CONDITIONS[condition]
    checked(directory / "eval_inputs.jsonl", input_sha)
    checked(directory / "eval_gold.jsonl", GOLD_SHA)
    return {"eval_inputs.jsonl": input_sha, "eval_gold.jsonl": GOLD_SHA}


def stage(scratch, root):
    for label, (name, *_rest) in CONDITIONS.items():
        source, directory = root / name, scratch / label
        frozen_corpus(source, label)
        directory.mkdir()
        for file in ("eval_inputs.jsonl", "eval_gold.jsonl"):
            copyfile(source / file, directory / file)
        frozen_corpus(directory, label)


def facts(answer):
    return digest(
        {
            role: None if row is None else {field: value for field, value in row.items() if field != "id"}
            for role, row in answer.items()
        }
    )


def receipt_conditions(gold, predictions, false_receipt_links):
    groups = {
        "present": {"cases": 0, "joint_exact": 0, "exact_receipt": 0},
        "missing": {"cases": 0, "joint_exact": 0, "valid_null_receipt": 0, "false_receipt_links": false_receipt_links},
    }
    for key, row in gold.items():
        expected = row["answer"]
        observed = linkage.canonical(linkage.decode(predictions[key]["answer"]))
        present = expected["receipt"] is not None
        group = groups["present" if present else "missing"]
        group["cases"] += 1
        group["joint_exact"] += observed == expected
        metric = "exact_receipt" if present else "valid_null_receipt"
        group[metric] += observed is not None and observed["receipt"] == expected["receipt"]
    return groups


def score_condition(directory, train_file):
    corpus = frozen_corpus(directory, directory.name)
    checked(train_file, TRAIN_SHA)
    train, inputs, gold = (
        linkage.read_index(path)
        for path in (train_file, directory / "eval_inputs.jsonl", directory / "eval_gold.jsonl")
    )
    prompts = linkage.evaluation_prompts(inputs)
    train = {
        key: row | {"facts_sha256": facts(linkage.decode(row["messages"][-1]["content"]))}
        for key, row in train.items()
    }
    audited = {
        key: row | {"facts_sha256": facts(row["answer"]), "prompt_sha256": digest(prompts[key])}
        for key, row in gold.items()
    }
    if len(gold) != 24 or sum(row["answer"]["receipt"] is not None for row in gold.values()) != 12:
        raise ValueError("The frozen independent case count or receipt mix differs")
    # The original scorer uses its generated-layout allowlist. The independent corpus has a different frozen pair.
    generated_layouts = linkage.EVAL_LAYOUTS
    linkage.EVAL_LAYOUTS = LAYOUTS
    try:
        if linkage.score(train, inputs, audited, gold)["linkage_exact_matches"] != len(gold):
            raise ValueError("The independent gold failed its own strict score")
        results = {}
        for side in SIDES:
            raw = directory / f"{side}.jsonl"
            predictions = linkage.read_index(raw)
            if list(predictions) != list(inputs) or any(
                set(row) != {"id", "answer"} or not isinstance(row["answer"], str) for row in predictions.values()
            ):
                raise ValueError(f"Predictions must preserve every ordered ID and raw answer for {side}")
            strict = linkage.score(train, inputs, audited, predictions)
            results[side] = {
                "strict": strict,
                "receipt_condition": receipt_conditions(gold, predictions, strict["false_receipt_links"]),
                "raw_sha256": sha(raw),
            }
    finally:
        linkage.EVAL_LAYOUTS = generated_layouts
    return {"corpus_sha256": corpus, "scores": results}


def archived_predictions(scratch, root, checkpoint):
    for label, (_, input_sha, name, expected) in CONDITIONS.items():
        with open_archive(root / name, expected) as archive:
            provenance = json.loads(archive.read("provenance.json"))
            required = {
                "case_count": 24,
                "case_sha256": {"eval_inputs.jsonl": input_sha},
                "checkpoint_sha256": checkpoint,
                "completed": list(SIDES),
                "optimizer_steps": 64,
                "pilot_archive": PILOT_NAME,
                "pilot_archive_sha256": PILOT_SHA,
                "source_commit": SOURCE,
                "task": "linkage",
                "train_sha256": TRAIN_SHA,
            }
            if any(provenance.get(field) != value for field, value in required.items()):
                raise ValueError(f"Independent archive provenance differs for {label}")
            for side in SIDES:
                (scratch / label / f"{side}.jsonl").write_bytes(archive.read(f"{side}.jsonl"))
    return {label: record[3] for label, record in CONDITIONS.items()}
