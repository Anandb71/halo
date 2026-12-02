"""Train and score source selection before deterministic meter reconciliation."""

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from curriculum import (
    audit_isolation,
    conflict_pair,
    fingerprints,
    selected,
    unit_equivalent,
    window_pair,
)
from meters import SCENARIOS, SOURCE_ID, _case, dump, read_index, reconcile, write_jsonl
from meters import score as score_reconciliation

TRAIN_SEED, EVAL_SEED = 86131, 29581
TRAIN_OFFSET, EVAL_OFFSET = 410000, 810000
MAX_LENGTH, MAX_NEW_TOKENS = 512, 8
MASK = re.compile("[01]+")
SYSTEM = (
    "Select every reading for the requested meter whose UTC timestamp is inside the closed reporting window. "
    "Include both endpoints. Keep all qualifying rows, including rows with the same timestamp. "
    "Return one bit per displayed reading, in the same order. Use 1 when it qualifies and 0 otherwise. "
    "Reply only with the bit string."
)
LAYOUTS = (
    (
        "Ledger request for {meter}, from {start} to {end}.",
        "Entry {source_id}: {meter} at {utc} reports {value} {unit}.",
    ),
    (
        "Device {meter}. UTC period starts {start} and ends {end}.",
        "{utc} / {value} {unit} / {meter} / ref {source_id}",
    ),
    (
        "Reporting dates in UTC: [{start}, {end}]. Asset {meter}.",
        "Ref {source_id} recorded {value} {unit}; time {utc}; asset {meter}.",
    ),
    (
        "Review window {start} through {end} for meter {meter}.",
        "{meter}; log {source_id}; reading {value} {unit}; stamp {utc}",
    ),
    (
        "Energy summary request covers {meter} between {start} and {end}.",
        "{value} {unit} at {utc} was logged by {meter} ({source_id}).",
    ),
)
PAIRED_CONTRASTS = {
    "duplicate_conflict": "equal_dupe",
    "window_scope": "boundaries",
    "meter_scope": "ignored_conflict",
}


def make_mask(case):
    return "".join("1" if selected(case, row) else "0" for row in case["readings"])


def render(case, layout):
    request, record = LAYOUTS[layout]
    reading_lines = "\n".join(record.format(**row) for row in case["readings"])
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": request.format(**case) + "\n" + reading_lines},
    ]


def meter_pair(case):
    changed = deepcopy(case)
    distractor_meter = next(row["meter"] for row in case["readings"] if row["meter"] != case["meter"])
    (row,) = (row for row in changed["readings"] if selected(changed, row))
    row["meter"] = distractor_meter
    return [("ignored_conflict", case), ("empty", changed)]


def build_split(split):
    train = split == "train"
    seed, offset, scale = (TRAIN_SEED, TRAIN_OFFSET, 4) if train else (EVAL_SEED, EVAL_OFFSET, 1)
    rng = random.Random(seed)
    counts = Counter(dict.fromkeys(SCENARIOS, 16 * scale))
    groups = []

    def new_case(scenario):
        number = offset + len(groups)
        case = _case(rng, number, scenario, split)
        year_month = "2030-04" if train else "2031-11"
        for key in ("start", "end"):
            case[key] = year_month + case[key][7:]
        for row in case["readings"]:
            row["utc"] = year_month + row["utc"][7:]
        return case

    def add_group(kind, arms):
        groups.append((kind, arms))
        counts.subtract(scenario for scenario, _ in arms)

    for scenario in SCENARIOS:
        for _ in range(2 * scale):
            case = new_case(scenario)
            add_group("unit_equivalence", [(scenario, case), (scenario, unit_equivalent(case, rng))])
    pair = {"duplicate_conflict": conflict_pair, "window_scope": window_pair, "meter_scope": meter_pair}
    for kind, scenario in PAIRED_CONTRASTS.items():
        for _ in range(4 * scale):
            add_group(kind, pair[kind](new_case(scenario)))
    for scenario in SCENARIOS:
        for _ in range(counts[scenario]):
            add_group("ordinary", [(scenario, new_case(scenario))])
    if any(counts.values()):
        raise ValueError("The evidence data lost six-scenario balance")

    rows = []
    for index, (kind, arms) in enumerate(groups):
        layout = index % 2 if train else 2 + index % 3
        rng.shuffle(arms)
        for scenario, case in arms:
            rows.append(
                {
                    "id": f"C{offset + len(rows):06d}",
                    "group": f"G{offset + index:06d}",
                    "kind": kind,
                    "scenario": scenario,
                    "case": case,
                    "layout": layout,
                }
            )
    rng.shuffle(rows)
    return rows


def generate(directory):
    train, evaluation = build_split("train"), build_split("eval")
    audit_isolation(train, evaluation)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {name: directory / f"{name}.jsonl" for name in ("train", "eval_inputs", "eval_gold")}
    manifest_file = directory / "manifest.json"
    if any(path.exists() or path.is_symlink() for path in (*paths.values(), manifest_file)):
        raise FileExistsError("Use a fresh directory to protect the frozen evidence data")
    write_jsonl(
        paths["train"],
        (
            {
                "id": row["id"],
                "messages": [
                    *render(row["case"], row["layout"]),
                    {"role": "assistant", "content": make_mask(row["case"])},
                ],
            }
            for row in train
        ),
    )
    write_jsonl(
        paths["eval_inputs"],
        ({"id": row["id"], "messages": render(row["case"], row["layout"]), "case": row["case"]} for row in evaluation),
    )
    write_jsonl(
        paths["eval_gold"],
        (
            {
                "id": row["id"],
                "scenario": row["scenario"],
                "mask": make_mask(row["case"]),
                "answer": reconcile(row["case"]),
            }
            for row in evaluation
        ),
    )
    pairs = {}
    for row in evaluation:
        if row["kind"] != "ordinary":
            pair = pairs.setdefault(row["group"], {"kind": row["kind"], "members": []})
            pair["members"].append(row["id"])
    manifest = {
        "seeds": {"train": TRAIN_SEED, "eval": EVAL_SEED},
        "file_sha256": fingerprints(directory),
        "counts": {"train": len(train), "eval": len(evaluation)},
        "eval_pairs": pairs,
    }
    with manifest_file.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(manifest, sort_keys=True, indent=2) + "\n")


def parse_mask(response, row_count):
    if isinstance(response, str) and len(response) == row_count and MASK.fullmatch(response):
        return response
    return None


def project(case, response):
    """Reconcile only the rows actually selected by the model."""
    readings = case["readings"]
    ids = [row["source_id"] for row in readings]
    if len(ids) != len(set(ids)) or any(not SOURCE_ID.fullmatch(source_id) for source_id in ids):
        raise ValueError("Ledger source IDs must be unique and well formed")
    mask = parse_mask(response, len(readings))
    if mask is None:
        return "invalid_mask", None
    witnesses = [row for bit, row in zip(mask, readings, strict=True) if bit == "1"]
    if any(not selected(case, row) for row in witnesses):
        return "out_of_scope", None
    return "valid", reconcile(case | {"readings": witnesses})


def score(directory, predictions_path):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest["file_sha256"] != fingerprints(directory):
        raise ValueError("The frozen evidence corpus changed")
    inputs = read_index(directory / "eval_inputs.jsonl")
    gold = read_index(directory / "eval_gold.jsonl")
    predictions = read_index(predictions_path)
    if inputs.keys() != gold.keys() or inputs.keys() != predictions.keys():
        raise ValueError("Prediction, input and gold IDs must match exactly")
    if any(set(row) != {"id", "response"} or not isinstance(row["response"], str) for row in predictions.values()):
        raise ValueError("Each prediction must have exactly an ID and a raw response string")
    observed, canonical = {}, {}
    status_counts = Counter()
    exact_masks, exact_outputs = set(), set()
    by_scenario = defaultdict(Counter)
    for key, row in inputs.items():
        response = predictions[key]["response"]
        status, answer = project(row["case"], response)
        expected = gold[key]
        status_counts[status] += 1
        observed[key] = {"id": key, "response": dump(answer) if answer is not None else ""}
        canonical[key] = {"id": key, "scenario": expected["scenario"], "answer": expected["answer"]}
        scenario = by_scenario[expected["scenario"]]
        scenario["cases"] += 1
        scenario["mask_exact"] += response == expected["mask"]
        scenario["mask_invalid"] += status == "invalid_mask"
        scenario["out_of_scope"] += status == "out_of_scope"
        if response == expected["mask"]:
            exact_masks.add(key)
        if answer == expected["answer"]:
            exact_outputs.add(key)
    pairs = defaultdict(Counter)
    for pair in manifest["eval_pairs"].values():
        counter = pairs[pair["kind"]]
        members = set(pair["members"])
        counter["pairs"] += 1
        counter["both_masks_exact"] += members <= exact_masks
        counter["both_reconciliations_exact"] += members <= exact_outputs
    return {
        "model_only": {
            "cases": len(inputs),
            "mask_exact": len(exact_masks),
            "mask_exact_rate": len(exact_masks) / len(inputs),
            "mask_invalid": status_counts["invalid_mask"],
            "out_of_scope": status_counts["out_of_scope"],
            "by_scenario": dict(by_scenario),
        },
        "reconciliation": score_reconciliation(inputs, canonical, observed),
        "by_paired_contrast": dict(pairs),
    }


def predict(directory, output, make_generator):
    inputs = read_index(directory / "eval_inputs.jsonl")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Prediction file already exists: {output}")
    complete = make_generator()
    rows = [{"id": key, "response": complete(row["messages"])} for key, row in inputs.items()]
    if any(not isinstance(row["response"], str) for row in rows):
        raise ValueError("Generation must return one raw string for every input")
    write_jsonl(output, rows)


def preflight(directory):
    import evaluate as native  # noqa: PLC0415
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig  # noqa: PLC0415

    config = AutoConfig.from_pretrained(native.MODEL, revision=native.REVISION, trust_remote_code=False)
    if config.architectures != ["NemotronHForCausalLM"]:
        raise ValueError("Expected the pinned native NemotronH architecture")
    generation = GenerationConfig.from_pretrained(native.MODEL, revision=native.REVISION)
    tokenizer = AutoTokenizer.from_pretrained(native.MODEL, revision=native.REVISION, trust_remote_code=False)
    native.configure_tokenizer(tokenizer)
    stops = native.completion_stop_ids(tokenizer, config, generation)
    trains, evaluations = [], []
    for row in read_index(directory / "train.jsonl").values():
        messages = row["messages"]
        if [message["role"] for message in messages] != ["system", "user", "assistant"]:
            raise ValueError(f"Unexpected training roles in {row['id']}")
        mask = messages[-1]["content"]
        if parse_mask(mask, len(messages[1]["content"].splitlines()) - 1) is None:
            raise ValueError(f"Malformed training mask in {row['id']}")
        length, prefix = native.verify_template(tokenizer, messages[:-1], mask, stops)
        trains.append(length)
        if length - prefix > MAX_NEW_TOKENS:
            raise ValueError("A training mask exceeds the generation budget")
    for row in read_index(directory / "eval_inputs.jsonl").values():
        if [message["role"] for message in row["messages"]] != ["system", "user"]:
            raise ValueError(f"Unexpected evaluation roles in {row['id']}")
        length, prefix = native.verify_template(tokenizer, row["messages"], make_mask(row["case"]), stops)
        if length - prefix > MAX_NEW_TOKENS:
            raise ValueError("An evaluation mask exceeds the generation budget")
        evaluations.append(prefix + MAX_NEW_TOKENS)
    if max(max(trains), max(evaluations)) > MAX_LENGTH:
        raise ValueError("A frozen prompt exceeds the 512-token budget")
    return {
        "model": native.MODEL,
        "revision": native.REVISION,
        "eos_token_ids": stops,
        "max_train_tokens": max(trains),
        "max_eval_budget": max(evaluations),
    }


def native_generator(adapter):
    import evaluate as native  # noqa: PLC0415

    native.MAX_LENGTH = MAX_LENGTH
    native.MAX_NEW_TOKENS = MAX_NEW_TOKENS
    return native.load_generator(adapter)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("generate", "preflight", "predict", "score"):
        sub = commands.add_parser(command)
        sub.add_argument("directory", type=Path)
        if command in ("predict", "score"):
            sub.add_argument("predictions", type=Path)
        if command == "predict":
            sub.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "generate":
            generate(args.directory)
        elif args.command == "predict":
            predict(args.directory, args.predictions, lambda: native_generator(args.adapter))
        else:
            result = (
                preflight(args.directory) if args.command == "preflight" else score(args.directory, args.predictions)
            )
            sys.stdout.write(dump(result) + "\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
