"""Offline checks for the synthetic corpus, oracle, strict response parser and evaluation flow."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from evaluate import MODEL, REVISION, TARGETS, evaluate, validate_adapter
from meters import ABSTAIN, SCENARIOS, SOURCE_ID, dump, generate, parse_answer, read_index, reconcile, score


def record(number, hour, value, unit="Wh", meter="M1"):
    return {"source_id": f"S{number:08d}", "meter": meter, "utc": hour, "value": value, "unit": unit}


class ReconciliationTests(unittest.TestCase):
    def test_boundaries_exact_conversion_and_equal_duplicates(self):
        case = {
            "meter": "M1",
            "start": "09",
            "end": "11",
            "readings": [
                record(1, "08", "1234"),
                record(4, "09", "1.101", "kWh"),
                record(3, "09", "1101"),
                record(2, "11", "2.009", "kWh"),
                record(5, "10", "666", meter="M2"),
                record(6, "12", "777"),
            ],
        }
        self.assertEqual(reconcile(case), {"total_wh": 3110, "source_ids": ["S00000002", "S00000003"]})
        case["readings"].reverse()
        self.assertEqual(reconcile(case), {"total_wh": 3110, "source_ids": ["S00000002", "S00000003"]})

    def test_conflicts_inside_window_only(self):
        case = {
            "meter": "M1",
            "start": "09",
            "end": "11",
            "readings": [
                record(1, "08", "2"),
                record(2, "08", "3"),
                record(3, "10", "1", meter="M2"),
                record(4, "10", "2", meter="M2"),
            ],
        }
        self.assertEqual(reconcile(case), {"total_wh": 0, "source_ids": []})
        case["readings"].extend((record(5, "11", "1", "kWh"), record(6, "11", "1001")))
        self.assertEqual(reconcile(case), ABSTAIN)

    def test_strict_json_protocol(self):
        malformed = (
            '{"total_wh":true,"source_ids":[]}',
            '{"total_wh":NaN,"source_ids":[]}',
            '{"total_wh":1.0,"source_ids":[]}',
            '{"total_wh":1,"total_wh":1,"source_ids":[]}',
            '{"total_wh":1,"source_ids":[],"extra":false}',
            '{"total_wh":null,"source_ids":["S00000002"]}',
            '{"total_wh":3,"source_ids":["S00000002","S00000002"]}',
            '{"total_wh":3,"source_ids":["S00000002","S00000001"]}',
            '{"total_wh":3,"source_ids":["S7"]}',
            '<think></think>{"total_wh":3,"source_ids":[]}',
            'Result: {"total_wh":3,"source_ids":[]}',
        )
        for response in malformed:
            with self.subTest(response=response):
                self.assertIsNone(parse_answer(response))
        self.assertEqual(parse_answer(' { "source_ids": [], "total_wh": 0 } '), {"total_wh": 0, "source_ids": []})
        self.assertEqual(parse_answer(dump(ABSTAIN)), ABSTAIN)


class CorpusTests(unittest.TestCase):
    def test_determinism_disjointness_and_scorer(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "a"
            mirror = Path(tmp) / "b"
            generate(directory)
            generate(mirror)
            for file in directory.iterdir():
                self.assertEqual(file.read_bytes(), (mirror / file.name).read_bytes())
            train = read_index(directory / "train.jsonl")
            inputs = read_index(directory / "eval_inputs.jsonl")
            gold = read_index(directory / "eval_gold.jsonl")
            self.assertEqual(len(train), 384)
            self.assertEqual(len(inputs), 96)
            self.assertFalse(train.keys() & inputs.keys())
            self.assertEqual(Counter(row["scenario"] for row in gold.values()), dict.fromkeys(SCENARIOS, 16))
            train_sources = {
                word for row in train.values() for word in SOURCE_ID.findall(row["messages"][1]["content"])
            }
            eval_sources = {record["source_id"] for row in inputs.values() for record in row["case"]["readings"]}
            self.assertTrue(train_sources and eval_sources)
            self.assertFalse(train_sources & eval_sources)
            train_prompts = {dump(row["messages"][:-1]) for row in train.values()}
            self.assertFalse(train_prompts & {dump(row["messages"]) for row in inputs.values()})
            predictions = {case_id: {"response": dump(reconcile(row["case"]))} for case_id, row in inputs.items()}
            self.assertEqual(score(inputs, gold, predictions)["exact"], 96)
            abstentions = {case_id: {"response": dump(ABSTAIN)} for case_id in inputs}
            self.assertEqual(score(inputs, gold, abstentions)["exact"], 16)
            key = next(case_id for case_id in gold if gold[case_id]["answer"] != ABSTAIN)
            original = gold[key]["answer"]
            predictions[key] = {"response": dump(original | {"total_wh": original["total_wh"] + 1})}
            self.assertEqual(score(inputs, gold, predictions)["exact"], 95)
            predictions.pop(key)
            with self.assertRaises(ValueError):
                score(inputs, gold, predictions)

    def test_predictions_are_saved_before_reading_gold(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            generate(directory)
            gold = directory / "eval_gold.jsonl"
            unpublished = directory / "unpublished.jsonl"
            gold.rename(unpublished)
            output = directory / "predictions.jsonl"
            cases = iter(read_index(directory / "eval_inputs.jsonl").values())

            def complete(messages):
                self.assertFalse(gold.exists())
                self.assertEqual([message["role"] for message in messages], ["system", "user"])
                return dump(reconcile(next(cases)["case"]))

            with self.assertRaises(FileNotFoundError):
                evaluate(directory, output, lambda: complete)
            self.assertEqual(len(read_index(output)), 96)

    def test_adapter_pins_only_attention_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "adapter_model.safetensors").touch()
            config = {
                "base_model_name_or_path": MODEL,
                "revision": REVISION,
                "peft_type": "LORA",
                "target_modules": sorted(TARGETS),
            }
            manifest = directory / "adapter_config.json"
            manifest.write_text(json.dumps(config), encoding="utf-8")
            validate_adapter(directory)
            manifest.write_text(json.dumps(config | {"revision": "0" * 40}), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_adapter(directory)


if __name__ == "__main__":
    unittest.main()
