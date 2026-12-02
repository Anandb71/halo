"""Generate and score a deterministic meter-reconciliation corpus."""

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

TRAIN_ROWS = 384
EVAL_ROWS = 96
SCENARIOS = ("mixed_units", "boundaries", "equal_dupe", "conflict", "empty", "ignored_conflict")
ABSTAIN = {"total_wh": None, "source_ids": []}
SOURCE_ID = re.compile(r"S[0-9]{8}")
SYSTEM = (
    "Reconcile declared interval energy readings for the requested meter and closed reporting window. "
    "Include both endpoints and ignore other meters and readings outside the window. "
    "Convert kWh to Wh by multiplying by 1000. For readings at the same meter and timestamp, "
    "if the converted values agree, count the value once and retain the lexicographically first source ID. "
    'If any selected duplicates disagree, return {"total_wh":null,"source_ids":[]}. '
    "If nothing qualifies, return total_wh 0 and an empty source_ids list. Otherwise sum selected Wh "
    "and list exactly the contributing IDs in lexicographic order. Reply only with a JSON object "
    "with keys total_wh and source_ids."
)


def dump(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True)


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(dump(row) + "\n")


def _unique_keys(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON key {key!r}")
        value[key] = item
    return value


def read_index(path):
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line, object_pairs_hook=_unique_keys) for line in handle]
    index = {row["id"]: row for row in rows}
    if not rows or len(index) != len(rows):
        raise ValueError(f"{path} has no rows or contains duplicate IDs")
    return index


def reconcile(case):
    """Compute the closed-window sum with exact decimal conversion and stable duplicate selection."""
    by_time = defaultdict(list)
    for reading in case["readings"]:
        at = reading["utc"]
        if reading["meter"] != case["meter"] or not case["start"] <= at <= case["end"]:
            continue
        scaled = Decimal(reading["value"]) * {"Wh": 1, "kWh": 1000}[reading["unit"]]
        if not scaled.is_finite() or scaled < 0 or scaled != scaled.to_integral_value():
            raise ValueError(f"Reading {reading['source_id']} must convert to a nonnegative integer Wh")
        by_time[at].append((int(scaled), reading["source_id"]))
    total_wh, sources = 0, []
    for readings in by_time.values():
        if len({wh for wh, _ in readings}) != 1:
            return {"total_wh": None, "source_ids": []}
        wh, source = min(readings)
        total_wh += wh
        sources.append(source)
    return {"total_wh": total_wh, "source_ids": sorted(sources)}


def _case(rng, number, scenario, split):
    date = f"2026-{2 if split == 'train' else 9:02d}-{rng.randrange(1, 29):02d}"
    start = rng.randrange(3, 18)
    end = start + rng.randrange(2, 5)
    meter, other = (f"M{value:02d}" for value in rng.sample(range(10, 99), 2))
    first, second, distraction = rng.sample(range(25, 4500), 3)
    middle = start + 1
    # Each row is (meter, hour, Wh, display unit). Distractors share selected dates and the selected meter.
    readings = [(other, middle, distraction, "Wh"), (meter, end + 1, first, "kWh")]
    match scenario:
        case "mixed_units":
            readings.extend([(meter, middle, first, "kWh"), (meter, middle + 1, second, "Wh")])
        case "boundaries":
            readings.extend(
                [(meter, start - 1, first, "Wh"), (meter, start, second, "Wh"), (meter, end, first, "kWh")]
            )
        case "equal_dupe":
            readings.extend([(meter, middle, first, "Wh"), (meter, middle, first, "kWh"), (meter, end, second, "Wh")])
        case "conflict":
            readings.extend(
                [(meter, middle, first, "Wh"), (meter, middle, second, "kWh"), (meter, end, distraction, "Wh")]
            )
        case "empty":
            readings.append((meter, start - 1, second, "Wh"))
        case "ignored_conflict":
            readings.extend(
                [(other, middle, second, "kWh"), (meter, end + 1, second, "Wh"), (meter, middle, first, "Wh")]
            )

    # Assign source IDs after shuffling row values, then shuffle the presentation separately.
    rng.shuffle(readings)
    records = []
    for slot, (owner, hour, wh, unit) in enumerate(readings):
        value = str(wh) if unit == "Wh" else f"{wh // 1000}.{wh % 1000:03d}"
        records.append(
            {
                "source_id": f"S{number:06d}{slot:02d}",
                "meter": owner,
                "utc": f"{date}T{hour:02d}:00Z",
                "value": value,
                "unit": unit,
            }
        )
    rng.shuffle(records)
    return {"meter": meter, "start": f"{date}T{start:02d}:00Z", "end": f"{date}T{end:02d}:00Z", "readings": records}


def _messages(case, split):
    request = f"Meter {case['meter']}, UTC window [{case['start']}, {case['end']}]."
    columns = ("source_id", "meter", "utc", "value", "unit")
    separator = " | " if split == "train" else ","
    lines = [separator.join(columns)]
    lines.extend(separator.join(reading[key] for key in columns) for reading in case["readings"])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": request + "\n" + "\n".join(lines)}]


def _split(split, count, offset, seed):
    rng = random.Random(seed)
    scenarios = list(SCENARIOS) * (count // len(SCENARIOS))
    rng.shuffle(scenarios)
    for number, scenario in enumerate(scenarios, start=offset):
        case = _case(rng, number, scenario, split)
        yield f"C{number:06d}", scenario, case, _messages(case, split), reconcile(case)


def generate(directory):
    train = list(_split("train", TRAIN_ROWS, 0, 84119))
    evaluation = list(_split("eval", EVAL_ROWS, 10000, 28001))
    directory.mkdir(parents=True, exist_ok=True)
    write_jsonl(
        directory / "train.jsonl",
        (
            {"id": case_id, "messages": [*messages, {"role": "assistant", "content": dump(answer)}]}
            for case_id, _, _, messages, answer in train
        ),
    )
    write_jsonl(
        directory / "eval_inputs.jsonl",
        ({"id": case_id, "case": case, "messages": messages} for case_id, _, case, messages, _ in evaluation),
    )
    write_jsonl(
        directory / "eval_gold.jsonl",
        ({"id": case_id, "scenario": scenario, "answer": answer} for case_id, scenario, _, _, answer in evaluation),
    )


def parse_answer(response):
    if not isinstance(response, str):
        return None
    try:
        value = json.loads(response, object_pairs_hook=_unique_keys)
    except ValueError:
        return None
    if not isinstance(value, dict) or set(value) != {"total_wh", "source_ids"}:
        return None
    total, sources = value["total_wh"], value["source_ids"]
    if not isinstance(sources, list) or any(
        type(source) is not str or not SOURCE_ID.fullmatch(source) for source in sources
    ):
        return None
    if sources != sorted(set(sources)):
        return None
    if total is None:
        return value if not sources else None
    return value if type(total) is int and total >= 0 else None


def score(inputs, gold, predictions):
    if not inputs or inputs.keys() != gold.keys() or inputs.keys() != predictions.keys():
        raise ValueError("Prediction, input and gold IDs must match exactly")
    categories = defaultdict(list)
    for case_id, expected in gold.items():
        answer = expected["answer"]
        actual = parse_answer(predictions[case_id]["response"])
        categories[expected["scenario"]].append((answer, actual))

    def metrics(items):
        exact = sum(answer == actual for answer, actual in items)
        return {
            "cases": len(items),
            "exact": exact,
            "exact_rate": exact / len(items),
            "invalid": sum(actual is None for _, actual in items),
            "false_abstention": sum(actual == ABSTAIN and answer != ABSTAIN for answer, actual in items),
            "missed_conflict": sum(answer == ABSTAIN and actual not in (None, ABSTAIN) for answer, actual in items),
            "always_abstain_exact_rate": sum(answer == ABSTAIN for answer, _ in items) / len(items),
        }

    all_items = [pair for items in categories.values() for pair in items]
    return metrics(all_items) | {"by_scenario": {name: metrics(items) for name, items in sorted(categories.items())}}


def score_files(directory, predictions):
    return score(
        read_index(directory / "eval_inputs.jsonl"),
        read_index(directory / "eval_gold.jsonl"),
        read_index(predictions),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("generate", "oracle", "score"):
        subparser = commands.add_parser(command)
        subparser.add_argument("directory", type=Path)
        if command != "generate":
            subparser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.directory)
    elif args.command == "oracle":
        inputs = read_index(args.directory / "eval_inputs.jsonl")
        write_jsonl(
            args.predictions,
            ({"id": case_id, "response": dump(reconcile(row["case"]))} for case_id, row in inputs.items()),
        )
    else:
        sys.stdout.write(dump(score_files(args.directory, args.predictions)) + "\n")


if __name__ == "__main__":
    main()
