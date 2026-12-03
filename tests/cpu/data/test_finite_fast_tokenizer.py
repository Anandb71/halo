"""The raw text batch path preserves the tokenizer's finite context limit and warning behavior."""

import logging

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import _encode_text_batch


def _tokenizer():
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "café": 2, "[EOS]": 3}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="[EOS]", model_max_length=2)


def test_finite_fast_tokenizer_skips_hf_when_all_documents_fit(monkeypatch):
    tokenizer = _tokenizer()
    state = tokenizer.backend_tokenizer.to_str()

    def forbid_hf_wrapper(*_args, **_kwargs):
        raise AssertionError("in-limit exact fast tokenizer used the HF wrapper")

    monkeypatch.setattr(PreTrainedTokenizerFast, "__call__", forbid_hf_wrapper)
    assert _encode_text_batch(tokenizer, ["hello", "café hello", "[EOS]", " "]) == [[1], [2, 1], [3], []]
    assert tokenizer.backend_tokenizer.to_str() == state
    assert tokenizer.deprecation_warnings == {}


def test_finite_fast_tokenizer_matches_hf_over_limit_warning(caplog, monkeypatch):
    reference, tokenizer = _tokenizer(), _tokenizer()
    state = tokenizer.backend_tokenizer.to_str()
    # Capture at the warning's source so pytest cannot capture the same record again at a parent logger.
    logger = logging.getLogger("transformers.tokenization_utils_base")
    monkeypatch.setattr(logger, "propagate", False)
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    documents = ["hello", "hello café hello", "café hello café hello"]
    expected = [
        reference(
            documents,
            add_special_tokens=False,
            truncation=False,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]
        for _ in range(2)
    ]
    warnings = caplog.record_tuples
    assert len(warnings) == 1 and "(3 > 2)" in warnings[0][2]
    caplog.clear()

    assert [_encode_text_batch(tokenizer, documents) for _ in range(2)] == expected
    assert caplog.record_tuples == warnings
    assert tokenizer.deprecation_warnings == reference.deprecation_warnings
    assert tokenizer.backend_tokenizer.to_str() == state


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
