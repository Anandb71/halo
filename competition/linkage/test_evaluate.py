"""Verify the linkage evaluator without a model or accelerator."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import evaluate
from generate import generate


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.inputs = self.root / "eval_inputs.jsonl"
        self.train = self.root / "train.jsonl"
        self.gold = self.root / "eval_gold.jsonl"
        self.output = self.root / "predictions.jsonl"
        generate(self.root, 24, 12, 113, 211)

    def test_evaluation_preserves_prompt_order_and_saves_raw_answers_before_scoring(self):
        inputs = read_rows(self.inputs)
        gold = {row["id"]: row["answer"] for row in read_rows(self.gold)}
        messages = [row["messages"] for row in inputs]
        raw_answers = [json.dumps(gold[row["id"]], ensure_ascii=False) for row in inputs]
        raw_answers[-2:] = ["  {unfinished\n", ""]
        batches, score_reads = [], []
        offset = 0
        original_open = Path.open

        def guarded_open(path, *args, **kwargs):
            if path in {self.train, self.gold}:
                self.assertEqual(offset, len(inputs))
                self.assertTrue(self.output.is_file())
                score_reads.append(path)
            return original_open(path, *args, **kwargs)

        def complete(batch):
            nonlocal offset
            self.assertFalse(score_reads)
            stop = offset + len(batch)
            self.assertEqual(batch, messages[offset:stop])
            answers = raw_answers[offset:stop]
            batches.append(len(batch))
            offset = stop
            return answers

        with patch.object(Path, "open", guarded_open):
            metrics = evaluate.evaluate(self.root, self.output, lambda: complete, batch_size=5)

        self.assertEqual(batches, [5, 5, 2])
        self.assertCountEqual(score_reads, [self.train, self.gold])
        predictions = read_rows(self.output)
        self.assertEqual([row["id"] for row in predictions], [row["id"] for row in inputs])
        self.assertEqual([row["answer"] for row in predictions], raw_answers)
        self.assertEqual(metrics["cases"], 12)
        self.assertEqual(metrics["linkage_exact_matches"], 10)
        self.assertEqual(metrics["malformed_answers"], 2)

    def test_predictions_only_runs_on_the_input_file_alone(self):
        inputs = read_rows(self.inputs)
        self.train.unlink()
        self.gold.unlink()
        raw_answer = "  unscored output\n"
        evaluate.predict(self.root, self.output, lambda: lambda batch: [raw_answer] * len(batch), batch_size=5)
        self.assertEqual(
            [(row["id"], row["answer"]) for row in read_rows(self.output)],
            [(row["id"], raw_answer) for row in inputs],
        )

    def test_incomplete_prediction_batch_preserves_the_existing_output(self):
        self.output.write_text("previous predictions\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            evaluate.predict(self.root, self.output, lambda: lambda batch: ["partial output"], batch_size=5)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "previous predictions\n")

    def test_adapter_validation_requires_matching_pinned_base(self):
        fields = {"peft_type": "LORA", "base_model_name_or_path": "test-model", "revision": "test-revision"}
        (self.root / "adapter_config.json").write_text(json.dumps(fields), encoding="utf-8")
        evaluate.validate_adapter(self.root, "test-model", "test-revision")
        with self.assertRaises(ValueError):
            evaluate.validate_adapter(self.root, "test-model", "different-revision")
        with self.assertRaises(ValueError):
            evaluate.validate_adapter(self.root, "different-model", "test-revision")

    def test_batched_generation_keeps_both_roles_and_decodes_only_the_continuation(self):
        tokenizer, model = Mock(), Mock()
        input_ids = SimpleNamespace(shape=(2, 6))
        attention_mask = object()
        encoding = Mock()
        encoding.to.return_value = {"input_ids": input_ids, "attention_mask": attention_mask}
        tokenizer.apply_chat_template.return_value = encoding
        raw_answers = ["  partial answer", ""]
        tokenizer.batch_decode.return_value = raw_answers
        sequences = MagicMock()
        model.generate.return_value = sequences
        decoding = object()
        messages = [
            [{"role": "system", "content": "Extract the record."}, {"role": "user", "content": "Record A"}],
            [{"role": "system", "content": "Extract the record."}, {"role": "user", "content": "Longer record B"}],
        ]

        result = evaluate.generate_batch(messages, tokenizer, model, decoding, "cuda")

        args, options = tokenizer.apply_chat_template.call_args
        self.assertEqual(args, (messages,))
        self.assertTrue(options["add_generation_prompt"])
        self.assertTrue(options["padding"])
        encoding.to.assert_called_once_with("cuda")
        model.generate.assert_called_once_with(
            input_ids=input_ids, attention_mask=attention_mask, generation_config=decoding
        )
        sequences.__getitem__.assert_called_once_with((slice(None), slice(6, None)))
        tokenizer.batch_decode.assert_called_once_with(
            sequences.__getitem__.return_value, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        self.assertEqual(result, raw_answers)


if __name__ == "__main__":
    unittest.main()
