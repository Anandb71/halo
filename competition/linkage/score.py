"""Score raw document-linkage predictions against the held-out labels."""

import argparse
import json
import re
import sys
from pathlib import Path

from generate import EVAL_LAYOUTS, LANGUAGES, SYSTEM_PROMPT, TRAIN_LAYOUTS, digest

FIELDS = {
    "invoice": {"id", "quantity", "unit_cents"},
    "order": {"id", "quantity", "unit_cents"},
    "receipt": {"id", "quantity"},
}


def read_index(path):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Malformed JSON at {path.name}:{number}") from error
            key = row.get("id") if isinstance(row, dict) else None
            if not isinstance(key, str) or not key.strip() or key in rows:
                raise ValueError(f"Missing or duplicate case ID at {path.name}:{number}")
            rows[key] = row
    if not rows:
        raise ValueError(f"No rows in {path.name}")
    return rows


def coverage(kind, supplied, expected):
    if supplied.keys() != expected.keys():
        raise ValueError(f"{kind} coverage does not match the evaluation cases")


def messages_for(row, training=False):
    messages = row.get("messages")
    roles = ["system", "user", "assistant"] if training else ["system", "user"]
    if (
        not isinstance(messages, list)
        or any(
            not isinstance(msg, dict)
            or set(msg) != {"role", "content"}
            or not isinstance(msg["content"], str)
            or not msg["content"].strip()
            for msg in messages
        )
        or [msg["role"] for msg in messages] != roles
        or messages[0]["content"] != SYSTEM_PROMPT
    ):
        raise ValueError(f"Invalid message roles or content for {row['id']}")
    return messages[:2]


def evaluation_prompts(inputs):
    if any(set(row) != {"id", "messages"} for row in inputs.values()):
        raise ValueError("Evaluation inputs must contain only ID and prompt messages")
    return {key: messages_for(row) for key, row in inputs.items()}


def validate_splits(train, inputs, gold):
    coverage("Input", inputs, gold)
    eval_prompts = evaluation_prompts(inputs)
    train_prompts = {key: messages_for(row, training=True) for key, row in train.items()}
    for rows, prompts, layouts in ((train, train_prompts, TRAIN_LAYOUTS), (gold, eval_prompts, EVAL_LAYOUTS)):
        for key, row in rows.items():
            if (
                row.get("layout") not in layouts
                or row.get("language") not in LANGUAGES
                or not isinstance(row.get("facts_sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", row["facts_sha256"]) is None
                or row.get("prompt_sha256") != digest(prompts[key])
            ):
                raise ValueError(f"Invalid split metadata or prompt fingerprint for {key}")
    train_facts = {row["facts_sha256"] for row in train.values()}
    eval_facts = {row["facts_sha256"] for row in gold.values()}
    train_text = {" ".join(messages[1]["content"].casefold().split()) for messages in train_prompts.values()}
    eval_text = {" ".join(messages[1]["content"].casefold().split()) for messages in eval_prompts.values()}
    if train.keys() & gold.keys() or train_facts & eval_facts or train_text & eval_text:
        raise ValueError("Training and evaluation overlap by case ID, facts, or normalized prompt")
    return eval_prompts


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def decode(raw):
    if isinstance(raw, str):
        try:
            raw = json.loads(raw, object_pairs_hook=unique_object)
        except (ValueError, RecursionError):
            return {}
    return raw if isinstance(raw, dict) else {}


def document_id(value):
    key = value.get("id") if isinstance(value, dict) else None
    return key if isinstance(key, str) and key.strip() else None


def canonical(answer):
    if answer.keys() != FIELDS.keys():
        return None
    keys = set()
    for kind, fields in FIELDS.items():
        value = answer[kind]
        if kind == "receipt" and value is None:
            continue
        key = document_id(value)
        if key is None or key != key.strip() or key in keys or value.keys() != fields:
            return None
        if any(type(value[field]) is not int or value[field] < 0 for field in fields - {"id"}):
            return None
        keys.add(key)
    return answer


def score(train, inputs, gold, predictions):
    prompts = validate_splits(train, inputs, gold)
    coverage("Prediction", predictions, gold)
    exact = malformed = gold_missing = false_receipts = wrong_ids = 0
    language_counts = {language: {"cases": 0, "exact_matches": 0} for language in LANGUAGES}
    for key, row in gold.items():
        expected = canonical(decode(row.get("answer")))
        if expected is None or any(
            re.search(rf"(?<![\w-]){re.escape(value['id'])}(?![\w-])", prompts[key][1]["content"]) is None
            for value in expected.values()
            if value is not None
        ):
            raise ValueError(f"Invalid or ungrounded gold linkage for {key}")
        if "answer" not in predictions[key]:
            raise ValueError(f"Missing prediction answer for {key}")
        decoded = decode(predictions[key]["answer"])
        observed = canonical(decoded)
        match = observed == expected
        exact += match
        malformed += observed is None
        gold_missing += expected["receipt"] is None
        false_receipts += expected["receipt"] is None and document_id(decoded.get("receipt")) is not None
        wrong_ids += any(
            supplied != document_id(expected[kind])
            for kind in FIELDS
            if (supplied := document_id(decoded.get(kind))) is not None
        )
        language_counts[row["language"]]["cases"] += 1
        language_counts[row["language"]]["exact_matches"] += match
    return {
        "cases": len(gold),
        "linkage_exact_matches": exact,
        "linkage_exact_match": exact / len(gold),
        "malformed_answers": malformed,
        "gold_missing_receipts": gold_missing,
        "false_receipt_links": false_receipts,
        "false_receipt_link_rate": false_receipts / gold_missing if gold_missing else None,
        "wrong_document_id_cases": wrong_ids,
        "by_language": language_counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    try:
        paths = [args.directory / name for name in ("train.jsonl", "eval_inputs.jsonl", "eval_gold.jsonl")]
        result = score(*(read_index(path) for path in (*paths, args.predictions)))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
