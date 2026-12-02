"""Generate fresh Nano scope pairs and reproduce the three sealed evaluation splits."""

import argparse
import json
import random
import sys
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path

import evidence_mask as evidence
from curriculum import audit_isolation, integer_wh, semantic_key, set_reading
from eval_bf16_holdouts import FROZEN, SEEDS
from meters import SCENARIOS, _case, write_jsonl
from replay_bf16 import sha
from validate_nf4_holdout import build_holdout, checked_files, write_json
from validate_nf4_holdout import generate as generate_holdout

TRAIN_SEED, OFFSET = 93241, 530000
PAIRS_PER_KIND = 24
PAIR_FLIPS = {
    "row_owner": 1,
    "start_edge": 1,
    "end_edge": 1,
    "request_owner": 2,
    "duplicate_owner": 1,
    "duplicate_window": 2,
}
LAYOUTS = evidence.LAYOUTS[:2] + (
    (
        "Interval begins {start}, closes {end}. Read meter {meter}.",
        "Reading {source_id} on {meter} at {utc}: {value} {unit}",
    ),
    (
        "For asset {meter}, read the interval starting {start} and closing {end}.",
        "{meter} | {source_id} | {utc} | {value} {unit}",
    ),
    (
        "Collection window for {meter}: opening {start}; closing {end}.",
        "Value {value} {unit}; stamp {utc}; owner {meter}; record {source_id}",
    ),
    (
        "Collect meter {meter} entries between {start} and {end}.",
        "Reading {source_id} ({utc}, {meter}) = {value} {unit}",
    ),
)


def utc(value):
    return value.strftime("%Y-%m-%dT%H:%MZ")


def paired_ledger(rng, group, kind, index):
    meter, other, third = (f"M{value:02d}" for value in rng.sample(range(10, 99), 3))
    minute = rng.randrange(60) if index % 4 == 0 else 0
    start = datetime(2035, 7, rng.randrange(1, 29), rng.randrange(3, 17), minute)
    end = start + timedelta(hours=rng.randrange(2, 5))
    middle = start + (end - start) / 2
    delta = timedelta(minutes=(1, 5, 60)[(index // 2) % 3])

    def reading(owner, time, wh=None):
        row = {"meter": owner, "utc": utc(time)}
        set_reading(row, rng.randrange(25, 4500) if wh is None else wh, rng.choice(("Wh", "kWh")))
        return row

    if kind == "duplicate_window":
        at = start if (index // 2) % 2 == 0 else end
    elif kind in ("start_edge", "end_edge"):
        at = start if kind == "start_edge" else end
    else:
        at = (start, middle, end)[index % 3]

    pivot = reading(meter, at)
    rows = [
        pivot,
        reading(third if kind == "request_owner" else other, middle),
        reading(meter, end + timedelta(hours=2)),
        reading(meter, start - timedelta(hours=2)),
    ]
    if kind == "request_owner":
        rows.append(reading(other, at))
        support = 0
    elif kind in ("duplicate_owner", "duplicate_window"):
        duplicate = reading(meter, at, integer_wh(pivot) + index % 2)
        rows.append(duplicate)
        support = int(index % 3 != 0) if kind == "duplicate_owner" else (index // 4) % 2
    else:
        support = min(index % 6, 2)
    stable_times = (start + timedelta(minutes=65), start + timedelta(minutes=85))
    if kind == "duplicate_window" and at == end:
        stable_times = (end - timedelta(minutes=65),)
    for time in stable_times[:support]:
        rows.append(reading(meter, time))
    if index % 4 == 0 and len(rows) < 6:
        rows.append(reading(third, end + timedelta(minutes=30)))

    rng.shuffle(rows)
    for number, row in enumerate(rows):
        row["source_id"] = f"S{group:06d}{number:02d}"
    case = {"meter": meter, "start": utc(start), "end": utc(end), "readings": rows}
    changed = deepcopy(case)
    changed_pivot = changed["readings"][rows.index(pivot)]
    if kind == "row_owner":
        changed_pivot["meter"] = other
    elif kind == "start_edge":
        changed_pivot["utc"] = utc(start - delta)
    elif kind == "end_edge":
        changed_pivot["utc"] = utc(end + delta)
    elif kind == "request_owner":
        changed["meter"] = other
    elif kind == "duplicate_owner":
        changed["readings"][rows.index(duplicate)]["meter"] = other
    elif kind == "duplicate_window":
        key, boundary = ("start", start + delta) if at == start else ("end", end - delta)
        changed[key] = utc(boundary)
    else:
        raise ValueError(f"Unknown scope pair {kind}")
    return case, changed


def train_rows():
    rng = random.Random(TRAIN_SEED)
    groups = []
    for kind in PAIR_FLIPS:
        for index in range(PAIRS_PER_KIND):
            cases = paired_ledger(rng, OFFSET + len(groups), kind, index)
            left, right = map(evidence.make_mask, cases)
            if sum(a != b for a, b in zip(left, right, strict=True)) != PAIR_FLIPS[kind]:
                raise ValueError(f"Unexpected mask change in {kind}")
            groups.append((kind, list(cases)))
    for scenario in SCENARIOS:
        for _ in range(16):
            case = _case(rng, OFFSET + len(groups), scenario, "train")
            for key in ("start", "end"):
                case[key] = "2035-08" + case[key][7:]
            for row in case["readings"]:
                row["utc"] = "2035-08" + row["utc"][7:]
            groups.append(("ordinary", [case]))

    rows = []
    for group, (kind, cases) in enumerate(groups):
        rng.shuffle(cases)
        for case in cases:
            rows.append(
                {
                    "id": f"C{OFFSET + len(rows):06d}",
                    "group": f"G{OFFSET + group:06d}",
                    "kind": kind,
                    "layout": group % len(LAYOUTS),
                    "case": case,
                }
            )
    rng.shuffle(rows)
    original = evidence.build_split("train") + evidence.build_split("eval")
    for seed in SEEDS[1:]:
        original.extend(build_holdout(seed))
    audit_isolation(rows, original)
    if len(rows) != 384 or len({semantic_key(row["case"]) for row in rows}) != 384:
        raise ValueError("Expected 384 distinct, fresh scope training rows")
    return rows


def training_messages(row):
    request, record = LAYOUTS[row["layout"]]
    case = row["case"]
    lines = [request.format(**case), *(record.format(**item) for item in case["readings"])]
    return [
        {"role": "system", "content": evidence.SYSTEM},
        {"role": "user", "content": "\n".join(lines)},
        {"role": "assistant", "content": evidence.make_mask(case)},
    ]


def generate(directory):
    rows = train_rows()
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError("Use a new or empty scope training directory")
    train = directory / "train.jsonl"
    write_jsonl(train, ({"id": row["id"], "messages": training_messages(row)} for row in rows))
    proof = {
        "train_seed": TRAIN_SEED,
        "train_rows": len(rows),
        "train_sha256": sha(train),
        "pair_counts": dict.fromkeys(PAIR_FLIPS, PAIRS_PER_KIND),
        "ordinary_rows": sum(row["kind"] == "ordinary" for row in rows),
        "layout_counts": dict(Counter(str(row["layout"]) for row in rows)),
        "mask_positive_counts": dict(Counter(str(evidence.make_mask(row["case"]).count("1")) for row in rows)),
        "eval_input_sha256": {str(seed): FROZEN[seed]["eval_inputs.jsonl"] for seed in SEEDS},
    }
    write_json(directory / "scope-training.json", proof)
    return proof


def freeze_eval(directory):
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError("Use a new or empty frozen evaluation directory")
    first = directory / str(SEEDS[0])
    evidence.generate(first)
    checked_files(first, FROZEN[SEEDS[0]])
    for seed in SEEDS[1:]:
        output = directory / str(seed)
        generate_holdout(output, first / "train.jsonl", seed)
        checked_files(output, FROZEN[seed])
    return {str(seed): FROZEN[seed] for seed in SEEDS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "freeze-eval"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        result = generate(args.directory) if args.command == "generate" else freeze_eval(args.directory)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
