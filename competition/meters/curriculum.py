"""Freeze and score a balanced curriculum for exact meter reconciliation."""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

from meters import ABSTAIN, SCENARIOS, SYSTEM, _case, dump, parse_answer, read_index, reconcile, write_jsonl
from meters import score as canonical_score

TRAIN_SEED, EVAL_SEED = 85109, 28979
DATA_FILES = ("train.jsonl", "eval_inputs.jsonl", "eval_gold.jsonl")
TRAIN_MONTH, EVAL_MONTH = "2029-03", "2029-10"
TRAIN_START, EVAL_START = 300000, 700000
LAYOUTS = (
    ("Use meter {meter} between {start} and {end} UTC.", " | ", ("source_id", "meter", "utc", "value", "unit")),
    (
        "Reporting request for {meter}; start {start}; finish {end}.",
        ",",
        ("meter", "utc", "unit", "value", "source_id"),
    ),
    ("Audit {meter} over the UTC interval [{start}, {end}].", " / ", ("utc", "source_id", "value", "unit", "meter")),
    (
        "Requested window {start} through {end} for device {meter}.",
        "\t",
        ("source_id", "value", "unit", "meter", "utc"),
    ),
)
CONTRASTS = {"duplicate_conflict": "equal_dupe", "window_scope": "boundaries", "ignored_conflict": "mixed_units"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def integer_wh(row):
    return int(Decimal(row["value"]) * (1000 if row["unit"] == "kWh" else 1))


def set_reading(row, wh, unit):
    row["unit"] = unit
    row["value"] = str(wh) if unit == "Wh" else f"{wh // 1000}.{wh % 1000:03d}"


def selected(case, row):
    return row["meter"] == case["meter"] and case["start"] <= row["utc"] <= case["end"]


def render(case, layout):
    request, separator, columns = LAYOUTS[layout]
    lines = [request.format(**case), separator.join(columns)]
    lines.extend(separator.join(row[key] for key in columns) for row in case["readings"])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


def make_case(rng, number, scenario, split):
    case = _case(rng, number, scenario, split)
    month = TRAIN_MONTH if split == "train" else EVAL_MONTH
    for key in ("start", "end"):
        case[key] = month + case[key][7:]
    for row in case["readings"]:
        row["utc"] = month + row["utc"][7:]
    return case


def unit_equivalent(case, rng):
    equivalent = deepcopy(case)
    rows = equivalent["readings"]
    row = rng.choice(
        [row for row in rows if selected(equivalent, row)] or [row for row in rows if row["meter"] == case["meter"]]
    )
    set_reading(row, integer_wh(row), "Wh" if row["unit"] == "kWh" else "kWh")
    if reconcile(case) != reconcile(equivalent):
        raise ValueError("Equivalent measurement units changed the canonical answer")
    return equivalent


def conflict_pair(case):
    changed = deepcopy(case)
    selected_rows = [row for row in changed["readings"] if selected(changed, row)]
    counts = Counter(row["utc"] for row in selected_rows)
    row = max((row for row in selected_rows if counts[row["utc"]] == 2), key=lambda row: row["source_id"])
    set_reading(row, integer_wh(row) + 1, row["unit"])
    if reconcile(case) == ABSTAIN or reconcile(changed) != ABSTAIN:
        raise ValueError("The in-scope duplicate change must turn a normal total into an abstention")
    return [("equal_dupe", case), ("conflict", changed)]


def window_pair(case):
    # Move both bounds inward while preserving the exact source ledger.
    changes = (timedelta(hours=1), timedelta(hours=-1))
    narrowed = case | {
        key: (datetime.fromisoformat(case[key]) + change).strftime("%Y-%m-%dT%H:%MZ")
        for key, change in zip(("start", "end"), changes, strict=True)
    }
    if reconcile(narrowed) != {"total_wh": 0, "source_ids": []} or len(reconcile(case)["source_ids"]) != 2:
        raise ValueError("The closed-window change must remove the two selected endpoint readings")
    return [("boundaries", case), ("empty", narrowed)]


def ignored_pair(case, number):
    original = next(row for row in case["readings"] if row["meter"] == case["meter"] and row["utc"] > case["end"])
    duplicate = original | {"source_id": f"S{number:06d}09"}
    set_reading(duplicate, integer_wh(original), "Wh")
    case["readings"].insert(1, duplicate)
    changed = deepcopy(case)
    row = changed["readings"][1]
    set_reading(row, integer_wh(row) + 1, row["unit"])
    if reconcile(case) != reconcile(changed):
        raise ValueError("An out-of-window duplicate must leave the canonical result unchanged")
    return [("mixed_units", case), ("ignored_conflict", changed)]


def semantic_key(case):
    # Ignore aliases, calendar date, source order and display units when checking split isolation.
    start = datetime.fromisoformat(case["start"])
    duration = int((datetime.fromisoformat(case["end"]) - start).total_seconds())
    records = sorted(
        (
            row["meter"] == case["meter"],
            int((datetime.fromisoformat(row["utc"]) - start).total_seconds()),
            integer_wh(row),
        )
        for row in case["readings"]
    )
    return digest(dump([duration, records]).encode())


def build_split(split):
    train = split == "train"
    seed, offset, multiplier = (TRAIN_SEED, TRAIN_START, 4) if train else (EVAL_SEED, EVAL_START, 1)
    rng = random.Random(seed)
    design = [("ordinary", scenario) for scenario in SCENARIOS for _ in range(8 * multiplier)]
    design += [("unit_equivalence", scenario) for scenario in SCENARIOS for _ in range(2 * multiplier)]
    design += [(kind, scenario) for kind, scenario in CONTRASTS.items() for _ in range(4 * multiplier)]
    examples = []
    for index, (kind, scenario) in enumerate(design):
        number = offset + index
        case = make_case(rng, number, scenario, split)
        if kind == "ordinary":
            arms = [(scenario, case)]
        elif kind == "unit_equivalence":
            arms = [(scenario, case), (scenario, unit_equivalent(case, rng))]
        elif kind == "duplicate_conflict":
            arms = conflict_pair(case)
        elif kind == "window_scope":
            arms = window_pair(case)
        else:
            arms = ignored_pair(case, number)
        layout = index % 2 + (0 if train else 2)
        rng.shuffle(arms)
        for arm_scenario, arm in arms:
            key = f"C{offset + len(examples):06d}"
            examples.append(
                {
                    "id": key,
                    "group": f"G{number:06d}",
                    "kind": kind,
                    "scenario": arm_scenario,
                    "layout": layout,
                    "case": arm,
                    "answer": reconcile(arm),
                }
            )
    rng.shuffle(examples)
    if Counter(row["scenario"] for row in examples) != dict.fromkeys(SCENARIOS, 16 * multiplier):
        raise ValueError("The curriculum lost six-scenario balance")
    return examples


def audit_isolation(training, evaluation):
    def identities(rows):
        return (
            {row["id"] for row in rows},
            {row["group"] for row in rows},
            {semantic_key(row["case"]) for row in rows},
            {record["source_id"] for row in rows for record in row["case"]["readings"]},
        )

    if any(a & b for a, b in zip(identities(training), identities(evaluation), strict=True)):
        raise ValueError("Training and evaluation share cases, source IDs, groups or normalized meter facts")


def fingerprints(directory):
    return {name: digest((directory / name).read_bytes()) for name in DATA_FILES}


def generate(directory):
    training, evaluation = build_split("train"), build_split("eval")
    audit_isolation(training, evaluation)
    directory.mkdir(parents=True, exist_ok=True)
    if any((directory / name).exists() or (directory / name).is_symlink() for name in (*DATA_FILES, "manifest.json")):
        raise FileExistsError("Use a new directory to keep the frozen corpus immutable")
    write_jsonl(
        directory / DATA_FILES[0],
        (
            {
                "id": row["id"],
                "messages": [
                    *render(row["case"], row["layout"]),
                    {"role": "assistant", "content": dump(row["answer"])},
                ],
            }
            for row in training
        ),
    )
    write_jsonl(
        directory / DATA_FILES[1],
        ({"id": row["id"], "case": row["case"], "messages": render(row["case"], row["layout"])} for row in evaluation),
    )
    write_jsonl(
        directory / DATA_FILES[2],
        ({"id": row["id"], "scenario": row["scenario"], "answer": row["answer"]} for row in evaluation),
    )
    groups = defaultdict(list)
    for row in evaluation:
        groups[row["group"]].append(row["id"])
    manifest = {
        "seeds": {"train": TRAIN_SEED, "eval": EVAL_SEED},
        "file_sha256": fingerprints(directory),
        "scenario_counts": {
            name: Counter(row["scenario"] for row in rows)
            for name, rows in (("train", training), ("eval", evaluation))
        },
        "kind_counts": {
            name: Counter(row["kind"] for row in rows) for name, rows in (("train", training), ("eval", evaluation))
        },
        "eval_group_by_id": {row["id"]: row["group"] for row in evaluation},
        "eval_groups": {
            row["group"]: {"kind": row["kind"], "members": sorted(groups[row["group"]])} for row in evaluation
        },
    }
    with (directory / "manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(manifest, sort_keys=True, indent=2) + "\n")


def score(directory, predictions):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest["file_sha256"] != fingerprints(directory):
        raise ValueError("The frozen curriculum corpus changed")
    inputs, gold, observed = (
        read_index(directory / DATA_FILES[1]),
        read_index(directory / DATA_FILES[2]),
        read_index(predictions),
    )
    primary = canonical_score(inputs, gold, observed)
    parsed = {key: parse_answer(row["response"]) for key, row in observed.items()}
    groups = manifest["eval_groups"]
    by_kind = defaultdict(list)
    for group in groups.values():
        by_kind[group["kind"]].append(group["members"])
    return primary | {
        "total_wh_exact": sum(
            row is not None and row["total_wh"] == gold[key]["answer"]["total_wh"] for key, row in parsed.items()
        ),
        "source_ids_exact": sum(
            row is not None and row["source_ids"] == gold[key]["answer"]["source_ids"] for key, row in parsed.items()
        ),
        "by_kind": {
            kind: {
                "groups": len(families),
                "cases": sum(map(len, families)),
                "joint_exact_groups": sum(
                    all(parsed[key] == gold[key]["answer"] for key in members) for members in families
                ),
                "exact_cases": sum(parsed[key] == gold[key]["answer"] for members in families for key in members),
            }
            for kind, families in sorted(by_kind.items())
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    tasks.add_parser("generate").add_argument("directory", type=Path)
    scorer = tasks.add_parser("score")
    scorer.add_argument("directory", type=Path)
    scorer.add_argument("predictions", type=Path)
    args = parser.parse_args()
    try:
        if args.task == "generate":
            generate(args.directory)
        else:
            sys.stdout.write(dump(score(args.directory, args.predictions)) + "\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
