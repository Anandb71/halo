"""Contiguous raw-text map shards sized by UTF-8 work rather than row count."""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset

from halo.data.pipeline.map_cache_key import rank_stable_dataset_id, stamp_cache_key

TEXT_SHARD_CACHE_POLICY = "utf8_bytes_v1"
_MIN_ROWS_PER_WORKER = 256


def _balanced_boundaries(text: pa.ChunkedArray, workers: int) -> list[int] | None:
    prefix = np.empty(len(text) + 1, dtype=np.int64)
    prefix[0] = 0
    start = 0
    for chunk in text.chunks:
        # The Arrow kernel reads string offsets; no text is decoded or copied. One unit covers empty and null rows.
        widths = pc.fill_null(pc.binary_length(chunk), 0).to_numpy(zero_copy_only=False)
        end = start + len(chunk)
        np.cumsum(np.add(widths, 1, dtype=np.int64), out=prefix[start + 1 : end + 1])
        prefix[start + 1 : end + 1] += prefix[start]
        start = end

    targets = [int(prefix[-1]) * rank // workers for rank in range(1, workers)]
    boundaries = [0]
    for rank, cut in enumerate(np.searchsorted(prefix, targets), start=1):
        boundaries.append(min(max(int(cut), boundaries[-1] + 1), len(text) - workers + rank))
    boundaries.append(len(text))

    rows_per_worker, extra = divmod(len(text), workers)
    equal = [rows_per_worker * rank + min(rank, extra) for rank in range(workers + 1)]
    if np.diff(prefix[boundaries]).max() >= np.diff(prefix[equal]).max():
        return None
    return boundaries


class _TextShardView(Dataset):
    """A map-local view of the same Arrow table; Datasets still owns worker, cache, and join behavior."""

    def __init__(self, dataset: Dataset, text_column: str):
        super().__init__(dataset.data, info=dataset.info, split=dataset.split, fingerprint=dataset._fingerprint)
        stamp_cache_key(self, rank_stable_dataset_id(dataset))
        self._text_column = text_column
        self._boundaries: dict[int, list[int] | None] = {}

    def shard(
        self,
        num_shards: int,
        index: int,
        contiguous: bool = True,
        keep_in_memory: bool = False,
        indices_cache_file_name: str | None = None,
        writer_batch_size: int | None = 1000,
    ) -> Dataset:
        # Datasets may use the shard count of an existing cache, including when it fills missing shards.
        if (
            contiguous
            and num_shards > 1
            and 0 <= index < num_shards
            and len(self) >= num_shards * _MIN_ROWS_PER_WORKER
        ):
            if num_shards not in self._boundaries:
                self._boundaries[num_shards] = _balanced_boundaries(self.data.column(self._text_column), num_shards)
            cuts = self._boundaries[num_shards]
            if cuts is not None:
                return self.select(range(cuts[index], cuts[index + 1]))
        return super().shard(num_shards, index, contiguous, keep_in_memory, indices_cache_file_name, writer_batch_size)


def with_balanced_text_shards(dataset: Dataset, text_column: str) -> Dataset:
    """Use Arrow byte lengths for sufficiently large plain datasets; keep formatted and indexed views unchanged."""
    # Keep the cache policy rank-stable even when ranks ask for different worker counts.
    if (
        len(dataset) < 2 * _MIN_ROWS_PER_WORKER
        or type(dataset) is not Dataset
        or dataset._indices is not None
        or dataset.list_indexes()
        or dataset.format
        != {"type": None, "format_kwargs": {}, "columns": dataset.column_names, "output_all_columns": False}
        or text_column not in dataset.column_names
    ):
        return dataset
    dtype = dataset.data.schema.field(text_column).type
    if not (pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
        return dataset
    return _TextShardView(dataset, text_column)
