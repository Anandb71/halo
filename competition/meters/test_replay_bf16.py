"""CPU fixtures for the frozen Nano BF16 replay and its failure boundaries."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evidence_mask
import replay_bf16 as replay
from meters import read_index, write_jsonl


class NativeReplayTest(unittest.TestCase):
    def make_fixture(self, scratch):
        hardware = {
            "gpu_name": "NVIDIA H100 80GB HBM3",
            "capability": [9, 0],
            "memory_bytes": 80 * 1024**3,
            "hardware": "H100",
        }

        def run(command, *, cwd, env, stdout, stderr, timeout, check):
            del stderr
            self.assertEqual(cwd, replay.REPO)
            self.assertEqual(env["WANDB_MODE"], "disabled")
            self.assertLessEqual(timeout, replay.TIME_LIMIT)
            self.assertTrue(check)
            script, *args = command[2:]
            if args == ["--probe-device"]:
                result = hardware
            elif script == replay.TRAINER:
                self.assertEqual(args, [str(scratch / "recipe.yaml")])
                recipe = Path(args[0]).read_text(encoding="utf-8")
                self.assertIn("bf16: true", recipe)
                self.assertIn("fp16: false", recipe)
                self.assertIn("max_steps: 96", recipe)
                self.assertIn(f"dataset: {json.dumps(str(scratch / 'train.jsonl'))}", recipe)
                checkpoint = scratch / "checkpoints" / "checkpoint-96"
                checkpoint.mkdir(parents=True)
                config = {
                    "base_model_name_or_path": replay.MODEL,
                    "revision": replay.REVISION,
                    "peft_type": "LORA",
                    "r": 16,
                    "lora_alpha": 32,
                    "target_modules": sorted(replay.TARGETS),
                }
                state = {
                    "global_step": replay.STEPS,
                    "log_history": [
                        {"step": step, "loss": 0.5, "grad_norm": 1.0} for step in range(1, replay.STEPS + 1)
                    ],
                }
                (checkpoint / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
                (checkpoint / "trainer_state.json").write_text(json.dumps(state), encoding="utf-8")
                (checkpoint / "adapter_model.safetensors").write_bytes(b"CPU-only fake checkpoint")
                return
            else:
                self.assertEqual(script, replay.EVIDENCE)
                task, directory, *paths = args
                self.assertEqual(Path(directory), scratch)
                if task == "generate":
                    evidence_mask.generate(scratch)
                    return
                if task == "preflight":
                    result = replay.PREFLIGHT
                elif task == "predict":
                    side = Path(paths[0]).stem
                    if side == "adapter":
                        self.assertEqual(paths[1:], ["--adapter", str(scratch / "checkpoints/checkpoint-96")])
                    else:
                        self.assertEqual(paths[1:], [])
                    inputs = read_index(scratch / "eval_inputs.jsonl")
                    write_jsonl(
                        Path(paths[0]),
                        (
                            {
                                "id": key,
                                "response": evidence_mask.make_mask(row["case"]) if side == "adapter" else "malformed",
                            }
                            for key, row in inputs.items()
                        ),
                    )
                    return
                else:
                    self.assertEqual(task, "score")
                    result = evidence_mask.score(scratch, Path(paths[0]))
            stdout.write(json.dumps(result).encode() + b"\n")

        return run

    def test_exact_corpus_separate_processes_and_complete_local_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp).resolve() / "raw replay"
            with patch.object(replay.subprocess, "run", side_effect=self.make_fixture(scratch)):
                proof = replay.replay(scratch)
            self.assertEqual(proof["corpus_sha256"], replay.CORPUS)
            self.assertEqual(proof["precision"], "bf16")
            self.assertEqual(
                list(proof["commands"]),
                ["hardware", "generate", "preflight", "base", "train", "adapter", "score-base", "score-adapter"],
            )
            self.assertEqual(proof["optimizer_steps"], 96)
            self.assertEqual(replay.load(scratch / "base-metrics.json")["model_only"]["mask_invalid"], 96)
            self.assertEqual(replay.load(scratch / "adapter-metrics.json")["reconciliation"]["exact"], 96)
            self.assertEqual(
                proof["output_sha256"], {name: replay.sha(scratch / name) for name in proof["output_sha256"]}
            )
            saved = scratch / proof["checkpoint_directory"]
            self.assertEqual(
                proof["checkpoint_sha256"], {name: replay.sha(saved / name) for name in proof["checkpoint_sha256"]}
            )
            self.assertEqual(proof, replay.load(scratch / "provenance.json"))
            with self.assertRaises(FileExistsError):
                replay.replay(scratch)

    def test_rejects_ineligible_or_fractional_card(self):
        for device, capability, size in (
            ("NVIDIA L40S", [8, 9], 44),
            ("NVIDIA H100 3g.40gb", [9, 0], 40),
            ("NVIDIA RTX PRO 4500 Blackwell", [12, 0], 34),
        ):
            with self.assertRaisesRegex(ValueError, "Expected one full"):
                replay.gpu_type({"gpu_name": device, "capability": capability, "memory_bytes": size * 1024**3})


if __name__ == "__main__":
    unittest.main()
