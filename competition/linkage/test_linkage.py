"""Verify deterministic bilingual splits, source linkage, and strict scoring."""

import copy
import json
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from generate import RECEIPT_STATES, SYSTEM_PROMPT, TEXT, generate
from score import read_index, score


def state(answer):
    receipt = answer["receipt"]
    return "missing" if receipt is None else "zero" if receipt["quantity"] == 0 else "positive"


class LinkageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        generate(self.directory, 384, 96, 42001, 73111)
        self.train, self.inputs, self.gold = (
            read_index(self.directory / name) for name in ("train.jsonl", "eval_inputs.jsonl", "eval_gold.jsonl")
        )
        self.predictions = {key: {"id": key, "answer": copy.deepcopy(row["answer"])} for key, row in self.gold.items()}

    def score(self):
        return score(self.train, self.inputs, self.gold, self.predictions)

    def test_corpus_is_balanced_and_regenerates_identically(self):
        self.assertEqual((len(self.train), len(self.inputs), len(self.gold)), (384, 96, 96))
        self.assertEqual(
            sorted(
                Counter((row["language"], row["layout"], state(row["answer"])) for row in self.gold.values()).values()
            ),
            [8] * 12,
        )
        self.assertEqual({state(row["answer"]) for row in self.gold.values()}, set(RECEIPT_STATES))
        self.assertTrue(all(row["messages"][0]["content"] == SYSTEM_PROMPT for row in self.inputs.values()))
        original = {p.name: p.read_bytes() for p in self.directory.iterdir()}
        generate(self.directory, 384, 96, 42001, 73111)
        self.assertEqual(original, {p.name: p.read_bytes() for p in self.directory.iterdir()})
        generate(self.directory, 384, 96, 42001, 73127)
        self.assertEqual(original["train.jsonl"], (self.directory / "train.jsonl").read_bytes())
        self.assertNotEqual(original["eval_gold.jsonl"], (self.directory / "eval_gold.jsonl").read_bytes())
        self.assertEqual(self.score()["linkage_exact_matches"], 96)

    def test_grid_answers_follow_both_join_fields(self):
        for key, row in self.gold.items():
            if row["layout"] != "grid":
                continue
            prompt = self.inputs[key]["messages"][1]["content"]
            target = re.search(r"IN-[0-9A-F]{10}", prompt).group()
            records = [line.split(" | ") for line in prompt.splitlines() if line[:1].isdigit()]
            text = TEXT[row["language"]]
            invoice = next(record for record in records if record[1] == target)
            expected_order = next(
                record for record in records if record[4] == text["order"] and record[3::2] == invoice[3::2]
            )
            receipts = [record for record in records if record[4] == text["receipt"]]
            self.assertTrue(any(record[3] == invoice[3] and record[5] != invoice[5] for record in receipts))
            self.assertTrue(any(record[3] != invoice[3] and record[5] == invoice[5] for record in receipts))
            matched = [record for record in receipts if record[3::2] == invoice[3::2]]
            self.assertLessEqual(len(matched), 1)
            observed = row["answer"]
            self.assertEqual(
                observed["invoice"], {"id": target, "quantity": int(invoice[0]), "unit_cents": int(invoice[2])}
            )
            self.assertEqual(
                observed["order"],
                {"id": expected_order[1], "quantity": int(expected_order[0]), "unit_cents": int(expected_order[2])},
            )
            self.assertEqual(
                observed["receipt"], {"id": matched[0][1], "quantity": int(matched[0][0])} if matched else None
            )

    def test_false_receipt_wrong_id_and_malformed_are_distinct(self):
        missing = next(key for key, row in self.gold.items() if row["answer"]["receipt"] is None)
        present = next(key for key, row in self.gold.items() if row["answer"]["receipt"] is not None)
        raw = self.predictions[missing]["answer"]
        raw["receipt"] = {"id": "unrelated-receipt", "quantity": 9}
        self.predictions[missing]["answer"] = json.dumps(raw)
        self.predictions[present]["answer"]["receipt"]["quantity"] = True
        metrics = self.score()
        self.assertEqual(metrics["cases"], 96)
        self.assertEqual(metrics["linkage_exact_matches"], 94)
        self.assertEqual(metrics["false_receipt_links"], 1)
        self.assertEqual(metrics["wrong_document_id_cases"], 1)
        self.assertEqual(metrics["malformed_answers"], 1)

    def test_split_leakage_and_missing_predictions_fail(self):
        key = next(iter(self.gold))
        row = self.predictions.pop(key)
        with self.assertRaisesRegex(ValueError, "Prediction coverage"):
            self.score()
        self.predictions[key] = row
        train = next(iter(self.train.values()))
        self.gold[key]["facts_sha256"] = train["facts_sha256"]
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.score()


if __name__ == "__main__":
    unittest.main()
