"""CPU fixtures for the frozen native evaluation command."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import eval_bf16_holdouts as native
from evaluate import TARGETS
from meters import read_index
from replay_bf16 import load


class NativeHoldoutsTest(unittest.TestCase):
    def test_scores_all_raw_predictions_with_one_load_per_side(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            adapter = root / "checkpoint"
            adapter.mkdir()
            config = {
                "base_model_name_or_path": native.MODEL,
                "revision": native.REVISION,
                "peft_type": "LORA",
                "target_modules": sorted(TARGETS),
            }
            (adapter / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"fixture weights")

            def side(scratch, checkpoint):
                def model_load(path):
                    self.assertEqual(path, checkpoint)
                    by_prompt = {}
                    for seed in native.SEEDS:
                        inputs = read_index(scratch / str(seed) / "eval_inputs.jsonl")
                        by_prompt.update(
                            {
                                row["messages"][1]["content"]: native.evidence.make_mask(row["case"])
                                for row in inputs.values()
                            }
                        )
                    self.assertEqual(len(by_prompt), 288)

                    def complete(messages):
                        self.assertEqual([message["role"] for message in messages], ["system", "user"])
                        return by_prompt.pop(messages[1]["content"]) if path else " malformed\n"

                    return complete

                with (
                    patch.object(native, "gpu_probe", return_value={"hardware": "H100"}),
                    patch.object(native.evidence, "preflight", return_value=native.PREFLIGHT),
                    patch.object(native.evidence, "native_generator", side_effect=model_load) as loader,
                ):
                    report = native.evaluate(scratch, checkpoint)
                    loader.assert_called_once_with(checkpoint)
                self.assertEqual(report, load(scratch / "report.json"))
                self.assertEqual(report["training_updates_this_command"], 0)
                self.assertEqual(report["evaluation_seeds"], [29581, 176813, 190081])
                for seed in native.SEEDS:
                    row = report["per_seed"][str(seed)]
                    self.assertEqual(row["corpus_sha256"], native.FROZEN[seed])
                    self.assertEqual(row["model_only"]["cases"], 96)
                    for file, expected in row["output_sha256"].items():
                        self.assertEqual(native.sha(scratch / file), expected)
                    if checkpoint is None:
                        raw = read_index(scratch / str(seed) / "predictions.jsonl")
                        self.assertTrue(all(row["response"] == " malformed\n" for row in raw.values()))
                return report

            base = side(root / "base", None)
            trained = side(root / "adapter", adapter)
            self.assertEqual(base["side"], "base")
            self.assertEqual(base["adapter_sha256"], {})
            self.assertEqual(base["aggregate"]["model_only"]["mask_invalid"], 288)
            self.assertEqual(trained["side"], "adapter")
            self.assertEqual(trained["aggregate"]["model_only"]["mask_exact"], 288)
            self.assertEqual(trained["aggregate"]["reconciliation"]["exact"], 288)
            self.assertEqual(trained["adapter_sha256"], native.adapter_hashes(adapter))

    def test_rejects_altered_corpus_before_model_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp).resolve() / "bad split"

            def tamper(directory, train, seed):
                native_generate(directory, train, seed)
                if seed == 190081:
                    (directory / "eval_gold.jsonl").write_text("{}\n", encoding="utf-8")

            native_generate = native.generate
            with (
                patch.object(native, "gpu_probe", return_value={"hardware": "H100"}),
                patch.object(native, "generate", side_effect=tamper),
                patch.object(native.evidence, "native_generator") as loader,
                self.assertRaisesRegex(ValueError, "Sealed file differs"),
            ):
                native.evaluate(scratch)
            loader.assert_not_called()
            self.assertFalse((scratch / "report.json").exists())


if __name__ == "__main__":
    unittest.main()
