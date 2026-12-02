"""CPU tests for held-out evidence selection and canonical meter projection."""

import shutil
import tempfile
import unittest
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import curriculum
import evidence_mask as evidence
from meters import ABSTAIN, SCENARIOS, read_index, reconcile, write_jsonl


class EvidenceMaskTest(unittest.TestCase):
    def test_fresh_disjoint_and_reproducible(self):
        train = evidence.build_split("train")
        evaluation = evidence.build_split("eval")
        for rows, count in ((train, 64), (evaluation, 16)):
            self.assertEqual(Counter(row["scenario"] for row in rows), dict.fromkeys(SCENARIOS, count))
        self.assertFalse({row["layout"] for row in train} & {row["layout"] for row in evaluation})
        curriculum.audit_isolation(train, evaluation)
        prior_rows = curriculum.build_split("train") + curriculum.build_split("eval")
        curriculum.audit_isolation(prior_rows, train + evaluation)
        with tempfile.TemporaryDirectory() as scratch:
            a, b = Path(scratch) / "a", Path(scratch) / "b"
            a.mkdir()
            evidence.generate(a)
            evidence.generate(b)
            for name in (*curriculum.DATA_FILES, "manifest.json"):
                self.assertEqual((a / name).read_bytes(), (b / name).read_bytes())
            with self.assertRaises(FileExistsError):
                evidence.generate(a)

    def test_pair_only_changes_expected_evidence(self):
        groups = defaultdict(list)
        for row in evidence.build_split("eval"):
            if row["kind"] != "ordinary":
                groups[row["group"]].append(row)
        self.assertEqual(
            Counter(arms[0]["kind"] for arms in groups.values()),
            {"duplicate_conflict": 4, "window_scope": 4, "meter_scope": 4, "unit_equivalence": 12},
        )
        for arms in groups.values():
            left, right = (row["case"] for row in arms)
            kind = arms[0]["kind"]
            with self.subTest(kind=kind):
                self.assertEqual(arms[0]["layout"], arms[1]["layout"])
                self.assertEqual(
                    [r["source_id"] for r in left["readings"]], [r["source_id"] for r in right["readings"]]
                )
                masks = {evidence.make_mask(left), evidence.make_mask(right)}
                a, b = reconcile(left), reconcile(right)
                if kind in {"unit_equivalence", "duplicate_conflict"}:
                    self.assertEqual(len(masks), 1)
                    if kind == "unit_equivalence":
                        self.assertEqual(a, b)
                    else:
                        self.assertEqual(sum(result == ABSTAIN for result in (a, b)), 1)
                else:
                    self.assertEqual(len(masks), 2)
                    self.assertEqual({a["total_wh"] == 0, b["total_wh"] == 0}, {True, False})
                    if kind == "window_scope":
                        self.assertEqual(left["readings"], right["readings"])
                    else:
                        self.assertEqual(left["start"], right["start"])
                        self.assertEqual(left["end"], right["end"])
                        self.assertEqual(
                            sum(x != y for x, y in zip(left["readings"], right["readings"], strict=True)), 1
                        )

    def test_projection_rejects_invalid_out_of_scope_and_duplicate_ids(self):
        case = next(row["case"] for row in evidence.build_split("eval") if row["scenario"] == "mixed_units")
        answer = evidence.make_mask(case)
        for bad in ("", answer + " ", "2" + answer[1:], answer[:-1]):
            self.assertEqual(evidence.project(case, bad), ("invalid_mask", None))
        self.assertEqual(evidence.project(case, "1" * len(answer)), ("out_of_scope", None))
        self.assertEqual(evidence.project(case, answer), ("valid", reconcile(case)))
        duplicate = deepcopy(case)
        duplicate["readings"][0]["source_id"] = duplicate["readings"][1]["source_id"]
        with self.assertRaisesRegex(ValueError, "source IDs"):
            evidence.project(duplicate, answer)

    def test_model_metric_and_reconciliation_differ_when_equal_duplicate_omitted(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            evidence.generate(root)
            inputs = read_index(root / "eval_inputs.jsonl")
            gold = read_index(root / "eval_gold.jsonl")
            case_id = next(key for key, row in gold.items() if row["scenario"] == "equal_dupe")
            case = inputs[case_id]["case"]
            gold_mask = gold[case_id]["mask"]
            canonical_sources = gold[case_id]["answer"]["source_ids"]
            incomplete = "".join(
                bit if row["source_id"] in canonical_sources else "0"
                for bit, row in zip(gold_mask, case["readings"], strict=True)
            )
            self.assertNotEqual(gold_mask, incomplete)
            self.assertEqual(evidence.project(case, incomplete), ("valid", gold[case_id]["answer"]))
            predictions = root / "predictions.jsonl"
            write_jsonl(
                predictions,
                ({"id": key, "response": incomplete if key == case_id else row["mask"]} for key, row in gold.items()),
            )
            result = evidence.score(root, predictions)
            self.assertEqual(result["model_only"]["mask_exact"], 95)
            self.assertEqual(result["reconciliation"]["exact"], 96)
            broken = root / "wrong-id.jsonl"
            write_jsonl(
                broken,
                ({"id": "outside" if key == case_id else key, "response": row["mask"]} for key, row in gold.items()),
            )
            with self.assertRaisesRegex(ValueError, "IDs must match"):
                evidence.score(root, broken)
            forced = root / "out-of-scope.jsonl"
            write_jsonl(
                forced,
                (
                    {"id": key, "response": "1" * len(row["mask"]) if key == case_id else row["mask"]}
                    for key, row in gold.items()
                ),
            )
            score = evidence.score(root, forced)
            self.assertEqual(score["model_only"]["out_of_scope"], 1)
            self.assertEqual(score["reconciliation"]["invalid"], 1)

    def test_conflict_needs_both_witnesses_and_empty_is_zero(self):
        arms = [row["case"] for row in evidence.build_split("eval") if row["scenario"] == "conflict"]
        case = arms[0]
        mask = evidence.make_mask(case)
        self.assertEqual(evidence.project(case, mask), ("valid", ABSTAIN))
        self.assertEqual(evidence.project(case, "0" * len(mask)), ("valid", {"total_wh": 0, "source_ids": []}))
        for index, bit in enumerate(mask):
            if bit == "1":
                status, result = evidence.project(case, "0" * index + "1" + "0" * (len(mask) - index - 1))
                self.assertEqual(status, "valid")
                self.assertGreater(result["total_wh"], 0)
                self.assertEqual(result["source_ids"], [case["readings"][index]["source_id"]])

    def test_predict_reads_only_prompts_and_preserves_strings(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            corpus, blind = root / "data", root / "blind"
            evidence.generate(corpus)
            blind.mkdir()
            shutil.copyfile(corpus / "eval_inputs.jsonl", blind / "eval_inputs.jsonl")
            output = root / "raw.jsonl"
            calls = []

            def generate(messages):
                calls.append(messages)
                return "\n01 "

            evidence.predict(blind, output, lambda: generate)
            inputs = read_index(blind / "eval_inputs.jsonl")
            self.assertEqual(calls, [row["messages"] for row in inputs.values()])
            predictions = read_index(output)
            self.assertEqual(list(predictions), list(inputs))
            self.assertTrue(all(row["response"] == "\n01 " for row in predictions.values()))


if __name__ == "__main__":
    unittest.main()
