"""Offline validation of all three frozen reports and the aggregate counts."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evidence_mask as evidence
import report_nf4_holdouts as report
import validate_nf4_holdout as validation
from meters import read_index, write_jsonl


class ThreeHoldoutsTest(unittest.TestCase):
    def test_all_three_frozen_splits_are_rescored(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            first, second, third = (root / str(seed) for seed in report.SEEDS)
            evidence.generate(first)
            for seed, directory in zip(report.SEEDS[1:], (second, third), strict=True):
                validation.generate(directory, first / "train.jsonl", seed)
                validation.checked_files(directory, validation.HOLDOUTS[seed])
            signature = {"quant_type": "nf4", "max_new_tokens": 8}
            run_files = {}
            for name in report.ORIGINAL_PROOF:
                path = first / name
                if not path.exists() and not name.endswith("-nf4.json"):
                    validation.write_json(path, signature)
            adapter_hashes = {}
            for seed, directory in zip(report.SEEDS, (first, second, third), strict=True):
                checkpoint = directory / report.CHECKPOINT
                checkpoint.mkdir(parents=True)
                for name in report.ADAPTER:
                    path = checkpoint / name
                    path.write_bytes(name.encode())
                    adapter_hashes[name] = validation.sha(path)
                gold = read_index(directory / "eval_gold.jsonl")
                for side in report.SIDES:
                    raw = directory / f"{side}.jsonl"
                    write_jsonl(
                        raw,
                        (
                            {"id": key, "response": row["mask"] if side == "adapter" else "invalid"}
                            for key, row in gold.items()
                        ),
                    )
                    validation.write_json(directory / f"{side}-nf4.json", signature)
                    validation.write_json(directory / f"{side}-metrics.json", evidence.score(directory, raw))
                run_files[seed] = {name: validation.sha(directory / name) for name in report.OUTPUTS}
            original = {name: validation.sha(first / name) for name in report.ORIGINAL_PROOF}
            first_hashes = first / "file-sha256.json"
            validation.write_json(first_hashes, run_files[report.FIRST_SEED])
            for seed, directory in zip(report.SEEDS[1:], (second, third), strict=True):
                validation.write_json(
                    directory / report.PROOF_FILES[seed],
                    {
                        "source_commit": report.SOURCE_COMMIT,
                        "corpus_sha256": report.HOLDOUTS[seed],
                        "checkpoint_sha256": adapter_hashes,
                        "helper_sha256": report.HELPER_SHA,
                        "original_run_proof_sha256": original,
                        "training_updates": 0,
                        "eval_rows": 96,
                        "output_sha256": run_files[seed],
                    },
                )
            with (
                patch.object(report, "ADAPTER", adapter_hashes),
                patch.object(report, "ORIGINAL_PROOF", original),
                patch.object(report, "FIRST_FILE_SHA", validation.sha(first_hashes)),
            ):
                result = report.report(first, second, third)
                self.assertEqual(list(result["per_seed"]), [str(seed) for seed in report.SEEDS])
                self.assertEqual(result["aggregate"]["base"]["model_only"]["mask_invalid"], 288)
                self.assertEqual(result["aggregate"]["adapter"]["model_only"]["mask_exact"], 288)
                self.assertEqual(result["aggregate"]["adapter"]["reconciliation"]["exact"], 288)
                self.assertEqual(result["aggregate"]["adapter"]["reconciliation"]["true_conflict_exact"], 48)
                self.assertEqual(
                    result["aggregate"]["adapter"]["by_paired_contrast"]["meter_scope"]["both_masks_exact"], 12
                )
                (third / "base.jsonl").write_text("unsealed tampering\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Sealed file differs"):
                    report.report(first, second, third)


if __name__ == "__main__":
    unittest.main()
