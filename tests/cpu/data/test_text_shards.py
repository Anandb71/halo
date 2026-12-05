"""Text work balancing preserves the original row order and Datasets cache behavior."""

import hashlib

import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.pipeline.text_shards import with_balanced_text_shards


def _dataset(dtype: pa.DataType | None = None) -> Dataset:
    dtype = dtype or pa.string()
    rows = [None, "", "é", "abc", "😀"] * 300
    rows[650:670] = ["abc 😀 " * 64] * 20
    chunks = [
        pa.array(["unused", *rows[lo:hi], "unused"], type=dtype).slice(1, hi - lo)
        for lo, hi in [(0, 699), (699, 1500)]
    ]
    return Dataset(pa.table({"text": pa.chunked_array(chunks), "row": range(len(rows))}))


@pytest.mark.parametrize("dtype", [pa.string(), pa.large_string()])
def test_text_shards_split_utf8_work_and_keep_order(dtype):
    dataset = _dataset(dtype)
    view = with_balanced_text_shards(dataset, "text")
    equal = [dataset.shard(4, rank) for rank in range(4)]
    balanced = [view.shard(4, rank) for rank in range(4)]

    def work(shard):
        return sum(1 + len((text or "").encode()) for text in shard["text"])

    assert max(map(work, balanced)) < 0.6 * max(map(work, equal))
    assert [row for shard in balanced for row in shard] == list(dataset)
    assert [row for shard in equal for row in shard] == list(dataset)


def test_text_shards_keep_unsupported_views_and_uniform_shards():
    source = _dataset()
    subsets = [source.select([3, 1, *range(4, len(source))]), source.with_format("arrow"), source.select(range(10))]
    for dataset in subsets:
        assert with_balanced_text_shards(dataset, "text") is dataset
    assert with_balanced_text_shards(source, "row") is source
    assert with_balanced_text_shards(source, "missing") is source
    assert list(with_balanced_text_shards(source, "text").shard(1, 0)) == list(source)

    uniform = Dataset.from_dict({"text": ["é"] * 2048})
    view = with_balanced_text_shards(uniform, "text")
    assert [len(view.shard(4, rank)) for rank in range(4)] == [512] * 4


def test_native_scalar_map_matches_on_cold_warm_and_partial_cache(tmp_path):
    dataset = _dataset()
    backend = Tokenizer(WordLevel({"<unk>": 0, "<eos>": 1, "abc": 2, "é": 3, "😀": 4}, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>")
    process = build_text_row_processor(tokenizer, max_length=32, text_field="text", append_eos=True, truncate=False)
    view = with_balanced_text_shards(dataset, "text")

    def digest(rows):
        table = rows.data.table.combine_chunks().replace_schema_metadata(None)
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        return hashlib.sha256(sink.getvalue()).hexdigest()

    stock = dataset.map(process, num_proc=4, cache_file_name=str(tmp_path / "equal.arrow"))
    path = str(tmp_path / "balanced.arrow")
    cold = view.map(process, num_proc=4, cache_file_name=path, load_from_cache_file=False)
    warm = view.map(process, num_proc=3, cache_file_name=path)
    (tmp_path / "balanced_00001_of_00004.arrow").unlink()
    partial = view.map(process, num_proc=2, cache_file_name=path)
    assert digest(stock) == digest(cold) == digest(warm) == digest(partial)
    assert list(partial["row"]) == list(range(len(dataset)))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
