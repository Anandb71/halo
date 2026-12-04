"""Certify the physical row width of a preprocessed, fully attended text split."""

import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset

_TEXT_COLUMNS = ("input_ids", "attention_mask", "labels")


def has_fully_attended_fixed_width(dataset, width: int | None) -> bool:
    """Inspect Arrow storage without reformatting the dataset or changing any training row."""
    if type(width) is not int or width <= 0 or type(dataset) is not Dataset or len(dataset) == 0:
        return False
    columns = set(_TEXT_COLUMNS)
    formatting = dataset.format
    if set(dataset.column_names) != columns or formatting["type"] is not None or set(formatting["columns"]) != columns:
        return False
    for name in _TEXT_COLUMNS:
        column = dataset.data.column(name)
        kind = column.type
        if not (pa.types.is_list(kind) or pa.types.is_large_list(kind) or pa.types.is_fixed_size_list(kind)):
            return False
        if not pa.types.is_integer(kind.value_type) or column.null_count:
            return False
        if pc.all(pc.equal(pc.list_value_length(column), width)).as_py() is not True:
            return False
        values = pc.list_flatten(column)
        if values.null_count or (name == "attention_mask" and pc.all(pc.equal(values, 1)).as_py() is not True):
            return False
    return True
