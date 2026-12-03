"""A full-sequence bake stores no ``labels`` column, and packed rows no ``attention_mask``, since every collator
derives both from ``input_ids``. Each collator batches the lean rows as it batched rows carrying them, with ``pad
!= eos`` and ``pad == eos``."""

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling as TRLDataCollatorForLanguageModeling

from halo.data.collators.packing import DataCollatorWithFlattening, DataCollatorWithPacking
from halo.data.collators.padded import DataCollatorForCausalLMWithPadding
from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset
from tests.common.tokenizers import load_cached_tokenizer

MODEL = "Qwen/Qwen3-0.6B"
MAX_LENGTH = 48
DOCUMENTS = [
    "Two plus two is four.",
    "The quick brown fox jumps over the lazy dog, then naps in the warm afternoon sun.",
    "Short.",
    "A longer document that keeps going so that a packed row has to hold it beside the others, "
    "and the batch has rows of different lengths to pad.",
]
CONVERSATIONS = [
    [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello there."}],
    [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "Four."}],
]


@pytest.fixture(params=[False, True], ids=["pad!=eos", "pad==eos"])
def tokenizer(request):
    tokenizer = load_cached_tokenizer(MODEL)
    tokenizer.padding_side = "right"
    if request.param:
        tokenizer.pad_token = tokenizer.eos_token
    assert (tokenizer.pad_token_id == tokenizer.eos_token_id) == request.param
    return tokenizer


def _bake(tmp_path, monkeypatch, tokenizer, *, packed: bool, mode: str = "text") -> list[dict]:
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    if mode == "text":
        corpus = Dataset.from_dict({"text": DOCUMENTS})
        knobs = {"mode": "text"}
    else:
        corpus = Dataset.from_dict({"prompt": CONVERSATIONS})
        knobs = {"conversation_field": "prompt"}
    config = PreprocessingConfig(
        model_name_or_path=MODEL,
        max_length=MAX_LENGTH,
        pack_sequences=packed,
        train_on_completions_only=False,
        num_proc=1,
        **knobs,
    )
    return [dict(row) for row in preprocess_dataset(corpus, tokenizer, config)["train"]]


def _collate(collator, rows: list[dict]) -> dict:
    return collator([dict(row) for row in rows])


def _assert_same_batches(collator, rows: list[dict]) -> None:
    """The lean rows against the same rows carrying a labels copy and an all-ones mask."""
    with_copy = [
        {**row, "labels": list(row["input_ids"]), "attention_mask": [1] * len(row["input_ids"])} for row in rows
    ]
    lean, baked = _collate(collator, rows), _collate(collator, with_copy)
    assert set(lean) == set(baked), f"{type(collator).__name__}: {sorted(lean)} vs {sorted(baked)}"
    for key, value in baked.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(lean[key], value), f"{type(collator).__name__} batches {key} differently"
        else:
            assert lean[key] == value, f"{type(collator).__name__} batches {key} differently"


@pytest.mark.parametrize("mode", ["text", "chat"])
def test_a_full_sequence_bake_stores_no_labels(tmp_path, monkeypatch, tokenizer, mode):
    for packed in (False, True):
        rows = _bake(tmp_path / f"{mode}-{packed}", monkeypatch, tokenizer, packed=packed, mode=mode)
        assert rows and all("labels" not in row for row in rows), f"{mode} packed={packed}: {sorted(rows[0])}"
        assert all(("attention_mask" in row) != packed for row in rows), f"{mode} packed={packed}: {sorted(rows[0])}"


def test_packed_rows_batch_alike_with_and_without_the_copy(tmp_path, monkeypatch, tokenizer):
    """The packing collator, flattened as a dense run takes it and kept per row as PP takes it."""
    rows = _bake(tmp_path, monkeypatch, tokenizer, packed=True)
    assert any(len(row["seq_lengths"]) > 1 for row in rows), "a packed row must hold several documents"
    for flatten in (True, False):
        collator = DataCollatorWithPacking(tokenizer, emit_varlen_always=flatten)
        collator.flatten_to_single_row = flatten
        _assert_same_batches(collator, rows)


@pytest.fixture
def word_level_tokenizer():
    known_tokens = ("[UNK]", "a", "b", "c", "d", "e", "f", "g", "[EOS]")
    vocabulary = {token: index for index, token in enumerate(known_tokens)}
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="[EOS]")


def test_packed_text_only_bake_matches_masked_input_and_keeps_distinct_caches(
    tmp_path, monkeypatch, word_level_tokenizer
):
    dataset = Dataset.from_dict({"text": [None, "", None, "", None, "a", " \t", "b c", "d", "e f g"]})
    config = PreprocessingConfig(
        model_name_or_path="fake/model", mode="text", max_length=5, pack_sequences=True, append_eos=True, num_proc=2
    )
    expected_ids = [[1, 8], [8], [2, 3, 8], [4, 8], [5, 6, 7, 8]]

    for packing_first in (False, True):
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"cache-{packing_first}"))
        if packing_first:
            lean = tokenize_dataset(dataset, word_level_tokenizer, config, for_packing=True)
            masked = tokenize_dataset(dataset, word_level_tokenizer, config)
        else:
            masked = tokenize_dataset(dataset, word_level_tokenizer, config)
            lean = tokenize_dataset(dataset, word_level_tokenizer, config, for_packing=True)

        assert lean.column_names == ["input_ids"]
        assert masked.column_names == ["input_ids", "attention_mask"]
        assert lean.features["input_ids"] == masked.features["input_ids"]
        assert list(lean["input_ids"]) == list(masked["input_ids"]) == expected_ids
        assert list(masked["attention_mask"]) == [[1] * len(ids) for ids in expected_ids]
        masked_cache = {file["filename"] for file in masked.cache_files}
        lean_cache = {file["filename"] for file in lean.cache_files}
        assert masked_cache and lean_cache and masked_cache.isdisjoint(lean_cache)

        packed_masked = coordinated_pack(masked, config.max_length, config.packing_strategy, num_proc=config.num_proc)
        packed_lean = preprocess_dataset(dataset, word_level_tokenizer, config)["train"]
        assert packed_lean.column_names == ["input_ids", "seq_lengths"]
        assert packed_lean.features == packed_masked.features
        assert list(packed_lean) == list(packed_masked)
        assert any(len(row["seq_lengths"]) > 1 for row in packed_lean)


def test_packed_text_only_bake_rejects_wholly_empty_output(tmp_path, monkeypatch, word_level_tokenizer):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    dataset = Dataset.from_dict({"text": [None, "", " ", "\t"]})
    config = PreprocessingConfig(
        model_name_or_path="fake/model", mode="text", max_length=5, pack_sequences=True, append_eos=False, num_proc=2
    )

    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped during tokenization"):
        tokenize_dataset(dataset, word_level_tokenizer, config)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped during tokenization"):
        preprocess_dataset(dataset, word_level_tokenizer, config)


def test_unpacked_rows_batch_alike_with_and_without_the_copy(tmp_path, monkeypatch, tokenizer):
    """The CP padded collator, the padding-free one and TRL's own, which an unpacked full-sequence run takes."""
    rows = _bake(tmp_path, monkeypatch, tokenizer, packed=False)
    assert len({len(row["input_ids"]) for row in rows}) > 1, "rows of one length would pad nothing"
    for collator in (
        DataCollatorForCausalLMWithPadding(tokenizer=tokenizer, mlm=False, pad_to_multiple_of=2),
        DataCollatorWithFlattening(tokenizer=tokenizer),
        TRLDataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id),
    ):
        _assert_same_batches(collator, rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
