"""Offline checks for the fresh-scratch evaluation entry point."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import replay
from generate import write_jsonl
from independent import CONDITIONS, receipt_conditions


class ReplayTests(unittest.TestCase):
    def test_stage_verifies_every_split_and_preserves_existing_scratch(self):
        audit = replay.load_audit()
        with tempfile.TemporaryDirectory() as temporary:
            scratch = Path(temporary) / "new evaluation"
            replay.stage_splits(scratch, audit)
            self.assertEqual({path.name for path in scratch.iterdir()}, {f"seed-{seed}" for seed in replay.SEEDS})
            with self.assertRaisesRegex(ValueError, "empty scratch"):
                replay.stage_splits(scratch, audit)
            for seed in replay.SEEDS:
                directory = scratch / f"seed-{seed}"
                self.assertEqual(len(replay.read_index(directory / "eval_gold.jsonl")), 96)

    def test_adapter_mismatch_fails_before_staging_or_inference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "adapter_config.json").write_text("{}", encoding="utf-8")
            (root / "adapter_model.safetensors").write_bytes(b"not the measured adapter")
            scratch = root / "untouched"
            with patch.object(replay.subprocess, "run") as launched:
                with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
                    replay.compare(scratch, root)
                launched.assert_not_called()
            self.assertFalse(scratch.exists())

    def test_worker_reuses_one_actual_evaluator_callback_per_side(self):
        for side in replay.SIDES:
            with (
                patch.object(replay, "load_generator") as load,
                patch.object(replay, "predict") as predict,
            ):
                scratch, adapter = Path("scratch"), Path("checkpoint")
                replay.infer(scratch, side, adapter)
                load.assert_called_once_with(adapter if side == "adapter" else None, "cuda")
                self.assertEqual(predict.call_count, 3)
                for call, seed in zip(predict.call_args_list, replay.SEEDS, strict=True):
                    dataset, output, make_generator = call.args
                    self.assertEqual(dataset, scratch / f"seed-{seed}")
                    self.assertEqual(output, dataset / f"{side}.jsonl")
                    self.assertIs(make_generator(), load.return_value)
                    self.assertEqual(call.kwargs, {"batch_size": 4})

    def test_worker_reuses_adapter_across_both_optional_prompt_conditions(self):
        with tempfile.TemporaryDirectory() as temporary:
            scratch = Path(temporary)
            for name in CONDITIONS:
                (scratch / name).mkdir()
            with (
                patch.object(replay, "load_generator") as load,
                patch.object(replay, "predict") as predict,
            ):
                adapter = Path("checkpoint")
                replay.infer(scratch, "adapter", adapter)
                load.assert_called_once_with(adapter, "cuda")
                self.assertEqual(predict.call_count, 5)
                for call, name in zip(predict.call_args_list[-2:], CONDITIONS, strict=True):
                    self.assertEqual(call.args[0], scratch / name)
                    self.assertIs(call.args[2](), load.return_value)

    def test_single_model_scores_only_after_all_three_prediction_files_exist(self):
        strict_score = replay.score_generated
        for side in replay.SIDES:
            with self.subTest(side=side), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                scratch = root / "evaluation"
                adapter = None
                if side == "adapter":
                    adapter = root / "checkpoint"
                    adapter.mkdir()
                    for name in replay.load_audit()["checkpoint_sha256"]:
                        (adapter / name).write_bytes(b"mock retrained checkpoint")

                def generate_raw(directory, model_side, checkpoint):
                    for seed in replay.SEEDS:
                        split = directory / f"seed-{seed}"
                        gold = replay.read_index(split / "eval_gold.jsonl")
                        write_jsonl(
                            split / f"{model_side}.jsonl",
                            ({"id": key, "answer": row["answer"]} for key, row in gold.items()),
                        )

                def require_all_raw(directory, model_side):
                    for seed in replay.SEEDS:
                        self.assertTrue((directory.parent / f"seed-{seed}" / f"{model_side}.jsonl").is_file())
                    return strict_score(directory, model_side)

                with (
                    patch.object(replay, "launch_inference", side_effect=generate_raw) as inferred,
                    patch.object(replay, "score_generated", side_effect=require_all_raw),
                ):
                    report = replay.evaluate_model(scratch, adapter)
                inferred.assert_called_once_with(scratch, side, adapter)
                self.assertEqual(report["side"], side)
                self.assertEqual(tuple(report["per_seed"]), replay.SEEDS)
                self.assertEqual(tuple(report["prediction_sha256"]), replay.SEEDS)
                self.assertEqual(report["aggregate"]["linkage_exact_matches"], 288)
                self.assertEqual(report["checkpoint_sha256"] is None, side == "base")
                other = "adapter" if side == "base" else "base"
                self.assertFalse(list(scratch.glob(f"seed-*/{other}.jsonl")))

    def test_receipt_present_and_missing_denominators_keep_malformed_as_misses(self):
        present = {
            "invoice": {"id": "I-1", "quantity": 1, "unit_cents": 100},
            "order": {"id": "O-1", "quantity": 1, "unit_cents": 100},
            "receipt": {"id": "R-1", "quantity": 0},
        }
        missing = present | {"receipt": None}
        gold = {
            key: {"answer": target}
            for key, target in (
                ("present", present),
                ("wrong_quantity", present),
                ("missing", missing),
                ("malformed", missing),
            )
        }
        predictions = {
            "present": {"answer": present},
            "wrong_quantity": {"answer": present | {"receipt": {"id": "R-1", "quantity": 1}}},
            "missing": {"answer": missing},
            "malformed": {"answer": "No receipt"},
        }
        self.assertEqual(
            receipt_conditions(gold, predictions, 0),
            {
                "present": {"cases": 2, "joint_exact": 1, "exact_receipt": 1},
                "missing": {"cases": 2, "joint_exact": 1, "valid_null_receipt": 1, "false_receipt_links": 0},
            },
        )


if __name__ == "__main__":
    unittest.main()
