"""Freeze a new Nano meter evidence holdout and apply the existing canonical scorer."""

import argparse
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import evidence_mask as evidence
import scope_training as scope
from curriculum import audit_isolation, conflict_pair, fingerprints, semantic_key, unit_equivalent, window_pair
from meters import SCENARIOS, _case, reconcile, write_jsonl
from replay_bf16 import CORPUS
from validate_nf4_holdout import HOLDOUTS, build_holdout, checked_files, write_json

SEED, OFFSET = 209759, 985000
MONTH = "2036-12"
SCOPE_TRAIN_SHA = "e8ff82633ca411f77038b418049fb22c07a213fe9f29e73224cf0378023a4ef8"
FROZEN = {
    "train.jsonl": CORPUS["train.jsonl"],
    "eval_inputs.jsonl": "ffb99913d829c6ecc72373d3a9a26aa7794117a7c9fc67a9c684317e72a2c4f7",
    "eval_gold.jsonl": "95c3f7afd9217ae43fed1e40d47e137b5f2bc3a47759aa8bee9169dba0daaec5",
    "manifest.json": "3ed22848ab486bcc76aaa828f681b980b2640dc44737a7b23557314e2e1a4086",
}
METRICS = {
    "primary": "model_only.mask_exact",
    "secondary": "reconciliation.exact",
    "diagnostics": [
        "model_only.mask_invalid",
        "model_only.out_of_scope",
        "reconciliation.false_abstention",
        "reconciliation.missed_conflict",
        "reconciliation.by_scenario.conflict",
        "by_paired_contrast",
    ],
}
LAYOUTS = (
    (
        "Audit meter {meter}. Reporting starts at {start} and closes at {end}.",
        "Record {source_id} belongs to {meter}; timestamp {utc}; energy {value} {unit}.",
    ),
    (
        "Scope | asset {meter} | opening {start} | closing {end}",
        "{source_id} => {value} {unit} for {meter}, observed {utc}",
    ),
    (
        "Between {start} and {end}, inspect this ledger for {meter}.",
        "Energy reading {value} {unit} ({source_id}), entered at {utc} under {meter}.",
    ),
)
CONTRASTS = {"duplicate_conflict": conflict_pair, "window_scope": window_pair, "meter_scope": evidence.meter_pair}


def build():
    rng = Random(SEED)
    remaining = Counter(dict.fromkeys(SCENARIOS, 16))
    groups = []

    def ledger(scenario):
        case = _case(rng, OFFSET + len(groups), scenario, "eval")
        shift = timedelta(minutes=rng.choice((0, 7, 13, 25, 41)))

        def timestamp(value):
            return (datetime.fromisoformat(MONTH + value[7:]) + shift).strftime("%Y-%m-%dT%H:%MZ")

        case["start"], case["end"] = map(timestamp, (case["start"], case["end"]))
        for record in case["readings"]:
            record["utc"] = timestamp(record["utc"])
        return case

    def add(kind, arms):
        groups.append((kind, arms))
        remaining.subtract(scenario for scenario, _ in arms)

    for scenario in SCENARIOS:
        for _ in range(2):
            case = ledger(scenario)
            add("unit_equivalence", [(scenario, case), (scenario, unit_equivalent(case, rng))])
    for kind, variant in CONTRASTS.items():
        for _ in range(4):
            add(kind, variant(ledger(evidence.PAIRED_CONTRASTS[kind])))
    for scenario in SCENARIOS:
        for _ in range(remaining[scenario]):
            add("ordinary", [(scenario, ledger(scenario))])

    rows, seen_facts = [], {}
    for index, (kind, arms) in enumerate(groups):
        rng.shuffle(arms)
        group = f"G{OFFSET + index:06d}"
        for scenario, case in arms:
            if seen_facts.setdefault(semantic_key(case), group) != group:
                raise ValueError("Two independent held-out groups contain equivalent facts")
            rows.append(
                {
                    "id": f"C{OFFSET + len(rows):06d}",
                    "group": group,
                    "kind": kind,
                    "scenario": scenario,
                    "case": case,
                    "layout": index % len(LAYOUTS),
                }
            )
    if len(rows) != 96 or any(remaining.values()):
        raise ValueError("Expected 96 cases balanced across all six canonical scenarios")
    rng.shuffle(rows)
    return rows


def messages(case, layout):
    request, record = LAYOUTS[layout]
    user = "\n".join([request.format(**case), *(record.format(**row) for row in case["readings"])])
    return [{"role": "system", "content": evidence.SYSTEM}, {"role": "user", "content": user}]


def generate(directory):
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError("Use a new or empty fourth-holdout directory")
    rows = build()
    earlier = {
        "original_training": evidence.build_split("train"),
        "scope_training": scope.train_rows(),
        str(evidence.EVAL_SEED): evidence.build_split("eval"),
        **{str(seed): build_holdout(seed) for seed in HOLDOUTS},
    }
    for prior in earlier.values():
        audit_isolation(prior, rows)
    with TemporaryDirectory() as reference:
        root = Path(reference)
        scope.freeze_eval(root / "prior")
        write_jsonl(
            root / "scope-train.jsonl",
            ({"id": row["id"], "messages": scope.training_messages(row)} for row in earlier["scope_training"]),
        )
        checked_files(root, {"scope-train.jsonl": SCOPE_TRAIN_SHA})
        shutil.copyfile(root / "prior" / str(evidence.EVAL_SEED) / "train.jsonl", directory / "train.jsonl")
    write_jsonl(
        directory / "eval_inputs.jsonl",
        ({"id": row["id"], "messages": messages(row["case"], row["layout"]), "case": row["case"]} for row in rows),
    )
    write_jsonl(
        directory / "eval_gold.jsonl",
        (
            {
                "id": row["id"],
                "scenario": row["scenario"],
                "mask": evidence.make_mask(row["case"]),
                "answer": reconcile(row["case"]),
            }
            for row in rows
        ),
    )
    pairs = {}
    for row in rows:
        if row["kind"] != "ordinary":
            group = pairs.setdefault(row["group"], {"kind": row["kind"], "members": []})
            group["members"].append(row["id"])
    index = {
        "seeds": {"train": evidence.TRAIN_SEED, "eval": SEED},
        "counts": {"train": 384, "eval": len(rows)},
        "file_sha256": fingerprints(directory),
        "eval_pairs": pairs,
        "pre_registered_metrics": METRICS,
        "isolation_reference_counts": {label: len(prior) for label, prior in earlier.items()},
        "prior_training_sha256": {"original": CORPUS["train.jsonl"], "scope": SCOPE_TRAIN_SHA},
    }
    write_json(directory / "manifest.json", index)
    checked_files(directory, FROZEN)
    return index


def score(directory, predictions):
    checked_files(directory, FROZEN)
    return evidence.score(directory, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("generate").add_argument("directory", type=Path)
    scorer = sub.add_parser("score")
    scorer.add_argument("directory", type=Path)
    scorer.add_argument("predictions", type=Path)
    args = parser.parse_args()
    try:
        result = generate(args.directory) if args.command == "generate" else score(args.directory, args.predictions)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    sys.stdout.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
