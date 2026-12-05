import pyarrow as pa
import pytest
from datasets import Dataset
from transformers import GemmaTokenizer

from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor


@pytest.mark.parametrize(("append_eos", "truncate"), [(False, False), (False, True), (True, False), (True, True)])
def test_gemma_arrow_preserves_scalar_rows_and_the_stock_filter(append_eos, truncate):
    vocab = {token: i for i, token in enumerate(["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", *"abcdé▁"])}
    options = {"max_length": 3, "append_eos": append_eos, "truncate": truncate, "text_field": "document"}
    scalar = build_text_row_processor(GemmaTokenizer(vocab=vocab), **options)
    typed = build_text_row_processor(GemmaTokenizer(vocab=vocab), **options, typed_arrow=True)
    texts = [None, "", "abc", "é", "abcd", " ", "<eos>", "", "b"]
    expected = [scalar({"document": text}) for text in texts]

    for inputs in (texts, [None, ""], []):
        array = typed({"document": inputs})
        assert array.schema == pa.schema({"input_ids": pa.list_(pa.int32()), "attention_mask": pa.list_(pa.int8())})
        assert array.to_pylist() == [scalar({"document": text}) for text in inputs]
        tokens, masks = (column.chunk(0) for column in array.columns)
        assert tokens.offsets.buffers()[1].address == masks.offsets.buffers()[1].address

    dataset = Dataset.from_dict({"document": texts, "labels": list(range(len(texts)))})
    old = dataset.map(scalar, remove_columns=dataset.column_names)
    new = dataset.map(typed, batched=True, batch_size=2, remove_columns=dataset.column_names)
    assert old.features == new.features
    assert old.to_list() == new.to_list() == expected
    assert new.filter(is_valid_example).to_list() == [row for row in expected if is_valid_example(row)]
