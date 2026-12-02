"""Verify the retained corpus and the native replay contract on CPU."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evidence_mask as evidence
import replay_bf16 as replay
import retention_corpus as retention
from meters import read_index, write_jsonl


class RetentionReplayTest(unittest.TestCase):
    def test_exact_corpus_effective_recipe_and_separate_matched_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            scratch = Path(temporary).resolve() / "retention"
            checkpoint = scratch / "checkpoints/checkpoint-120"

            def stage(command, *, cwd, env, stdout, stderr, timeout, check):
                self.assertEqual(cwd, replay.REPO)
                self.assertEqual(env["PYTHONPATH"], str(replay.REPO))
                self.assertLessEqual(timeout, replay.TIME_LIMIT)
                self.assertTrue(check)
                script, *args = command[2:]
                if args == ["--probe-device"]:
                    output = {
                        "gpu_name": "NVIDIA H200",
                        "hardware": "H200",
                        "memory_bytes": 140 * 1024**3,
                        "capability": [9, 0],
                    }
                elif script == replay.TRAINER:
                    recipe = Path(args[0]).read_text(encoding="utf-8").splitlines()
                    for line in ("bf16: true", "fp16: false", "max_steps: 120", "save_steps: 120", "seed: 42",
                                 "data_seed: 42", "gradient_accumulation_steps: 4", "warmup_steps: 4"):
                        self.assertIn(line, recipe)
                    self.assertFalse(any(line.startswith("load_in_4bit") for line in recipe))
                    checkpoint.mkdir(parents=True)
                    (checkpoint / "adapter_config.json").write_text(json.dumps({
                        "base_model_name_or_path": replay.MODEL,
                        "revision": replay.REVISION,
                        "peft_type": "LORA",
                        "r": 16,
                        "lora_alpha": 32,
                        "target_modules": sorted(replay.TARGETS),
                    }), encoding="utf-8")
                    (checkpoint / "trainer_state.json").write_text(json.dumps({
                        "global_step": 120,
                        "log_history": [{"step": i, "loss": 0.5, "grad_norm": 1.0} for i in range(1, 121)],
                    }), encoding="utf-8")
                    (checkpoint / "adapter_model.safetensors").write_bytes(b"CPU fixture")
                    return
                elif script.endswith("retention_corpus.py"):
                    self.assertEqual(args, [str(scratch)])
                    retention.generate(scratch)
                    return
                else:
                    self.assertEqual(script, replay.EVIDENCE)
                    action, path, *paths = args
                    self.assertEqual(Path(path), scratch)
                    if action == "preflight":
                        output = retention.PREFLIGHT
                    elif action == "predict":
                        prediction = Path(paths[0])
                        expected = ["--adapter", str(checkpoint)] if prediction.stem == "adapter" else []
                        self.assertEqual(paths[1:], expected)
                        write_jsonl(prediction, (
                            {"id": key, "response": evidence.make_mask(row["case"])}
                            for key, row in read_index(scratch / "eval_inputs.jsonl").items()
                        ))
                        return
                    else:
                        self.assertEqual(action, "score")
                        output = evidence.score(scratch, Path(paths[0]))
                stdout.write(json.dumps(output).encode() + b"\n")

            with patch.object(replay.subprocess, "run", side_effect=stage):
                proof = replay.replay(scratch, retention=True)
            self.assertEqual(proof["optimizer_steps"], 120)
            self.assertEqual(proof["curriculum_source_commit"], retention.SOURCE_COMMIT)
            self.assertEqual(proof["corpus_sha256"], retention.CORPUS)
            self.assertEqual(proof["checkpoint_directory"], "checkpoints/checkpoint-120")
            self.assertEqual(len(read_index(scratch / "train.jsonl")), 480)
            self.assertEqual(len(read_index(scratch / "eval_inputs.jsonl")), 288)
            for side in ("base", "adapter"):
                self.assertEqual(replay.load(scratch / f"{side}-metrics.json")["reconciliation"]["exact"], 288)
            with self.assertRaisesRegex(ValueError, "finite, 96-step"):
                replay.checkpoint_hashes(checkpoint)


if __name__ == "__main__":
    unittest.main()
