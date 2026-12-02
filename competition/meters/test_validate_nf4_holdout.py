"""CPU tests for the second frozen Nano evidence split."""

import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import evidence_mask as evidence
import validate_nf4_holdout as validation
from curriculum import audit_isolation
from meters import SCENARIOS, read_index, write_jsonl


class SecondHoldoutTest(unittest.TestCase):
    def test_exact_fresh_split_and_original_task(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            original = root / "original"
            evidence.generate(original)
            heldout = root / "heldout"
            validation.generate(heldout, original / "train.jsonl")
            validation.checked_files(heldout, validation.HOLDOUT)
            validation.checked_files(original, validation.CORPUS)
            rows = validation.build_holdout()
            audit_isolation(evidence.build_split("train") + evidence.build_split("eval"), rows)
            self.assertEqual(Counter(row["scenario"] for row in rows), dict.fromkeys(SCENARIOS, 16))
            self.assertEqual(Counter(row["layout"] for row in rows), {0: 32, 1: 32, 2: 32})
            predictions = heldout / "oracle.jsonl"
            gold = read_index(heldout / "eval_gold.jsonl")
            write_jsonl(predictions, ({"id": key, "response": row["mask"]} for key, row in gold.items()))
            self.assertTrue(
                all(
                    row["messages"][0]["content"] == evidence.SYSTEM
                    for row in read_index(heldout / "eval_inputs.jsonl").values()
                )
            )
            groups = defaultdict(list)
            for row in rows:
                if row["kind"] != "ordinary":
                    groups[row["group"]].append(row)
            for arms in groups.values():
                masks = {evidence.make_mask(row["case"]) for row in arms}
                self.assertEqual(len(masks), 1 if arms[0]["kind"] in {"unit_equivalence", "duplicate_conflict"} else 2)
            scores = evidence.score(heldout, predictions)
            self.assertEqual(scores["model_only"]["mask_exact"], 96)
            self.assertEqual(scores["reconciliation"]["exact"], 96)
            self.assertEqual(
                {key: row["pairs"] for key, row in scores["by_paired_contrast"].items()},
                {"unit_equivalence": 12, "duplicate_conflict": 4, "window_scope": 4, "meter_scope": 4},
            )

    def test_matched_inference_and_fail_closed_on_signature(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            original = root / "original"
            evidence.generate(original)
            helper = root / "nf4-helper.py"
            helper.write_bytes(b"offline fixture only")
            checkpoint = original / validation.CHECKPOINT
            checkpoint.mkdir(parents=True)
            for name in validation.ADAPTER:
                (checkpoint / name).write_bytes(name.encode())
            file_hashes = {name: validation.sha(checkpoint / name) for name in validation.ADAPTER}
            quant = {"profile": "matched_mock_nf4"}
            for name in validation.ORIGINAL_PROOF:
                validation.write_json(original / name, quant)
            original_hashes = {name: validation.sha(original / name) for name in validation.ORIGINAL_PROOF}
            called = []
            corrupt_adapter_proof = False

            def process(command, *, cwd, env, stdout, stderr, timeout, check):
                del stderr
                self.assertEqual(cwd, validation.REPO)
                self.assertEqual(env["HF_HUB_OFFLINE"], "1")
                self.assertEqual(env["PYTHONPATH"], str(validation.REPO))
                self.assertTrue(check and timeout <= validation.DEADLINE_SECONDS)
                stage = command[-1]
                called.append(stage)
                directory = Path(command[-2])
                if stage == "preflight":
                    outcome = {
                        "model": validation.MODEL,
                        "revision": validation.REVISION,
                        "max_train_tokens": 345,
                        "max_eval_budget": 350,
                        "eos_token_ids": [2, 11],
                    }
                else:
                    predictions = directory / f"{stage}.jsonl"
                    gold = read_index(directory / "eval_gold.jsonl")
                    write_jsonl(predictions, ({"id": key, "response": row["mask"]} for key, row in gold.items()))
                    outcome = evidence.score(directory, predictions)
                    signature = {"wrong": True} if stage == "adapter" and corrupt_adapter_proof else quant
                    validation.write_json(directory / f"{stage}-nf4.json", signature)
                stdout.write((json.dumps(outcome) + "\n").encode())

            with (
                patch.object(validation, "ADAPTER", file_hashes),
                patch.object(validation, "ORIGINAL_PROOF", original_hashes),
                patch.object(validation, "HELPER_SHA", validation.sha(helper)),
                patch.object(validation.subprocess, "run", side_effect=process),
            ):
                heldout = root / "independent"
                proof = validation.run(original, heldout, helper)
                self.assertEqual(called, ["preflight", "base", "adapter"])
                self.assertEqual(proof["training_updates"], 0)
                self.assertEqual(proof["corpus_sha256"], validation.HOLDOUT)
                self.assertEqual(proof, validation.load(heldout / "second-holdout-proof.json"))
                third = root / "third"
                proof = validation.run(original, third, helper, validation.THIRD_SEED)
                self.assertEqual(proof["corpus_sha256"], validation.THIRD_HOLDOUT)
                self.assertEqual(proof, validation.load(third / "third-holdout-proof.json"))
                self.assertFalse((third / "second-holdout-proof.json").exists())
                corrupt_adapter_proof = True
                broken = root / "mismatched"
                with self.assertRaisesRegex(ValueError, "sealed NF4"):
                    validation.run(original, broken, helper)
                self.assertFalse((broken / "second-holdout-proof.json").exists())
            validation.checked_files(original, validation.CORPUS | original_hashes)
            validation.checked_files(checkpoint, file_hashes)


if __name__ == "__main__":
    unittest.main()
