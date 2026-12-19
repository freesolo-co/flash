"""The SFT child must preserve row boundaries and own its tensors across repeated reads."""

import io

import numpy as np
import pytest

from flash.engine.worker.train.sft.child.dataset import FlashTokenizedSFTDataset
from flash.engine.worker.train.sft.setup.config import _write_sft_parquet

torch = pytest.importorskip("torch")


def _row(ids, mask, marker=None):
    payload = None
    if marker is not None:
        buffer = io.BytesIO()
        np.savez(buffer, pixel_values=np.asarray(marker))
        payload = buffer.getvalue()
    return {"input_ids": ids, "loss_mask": mask, "images": [], "multimodal_inputs": payload}


def test_sft_shuffled_reads_across_parquet_chunks_are_independent(tmp_path):
    rows = [
        _row([1, 2, 3], [0, 0, 1]),
        _row([2**55 + 1, 4, 5, 6], [1, 0, 1, 1], [9, 8]),
        _row([], []),
        _row([7], [1], [3]),
    ]
    paths = [str(tmp_path / f"part-{i}.parquet") for i in range(2)]
    _write_sft_parquet(rows[:2], paths[0])
    _write_sft_parquet(rows[2:], paths[1])
    dataset = FlashTokenizedSFTDataset(paths, None, {"max_length": 3, "truncation": "right"})
    for index in (-1, 1, 2, 0, 1, 3, 0):
        item = dataset[index]
        for key in ("input_ids", "loss_mask"):
            assert item[key].dtype == torch.long
            assert item[key].tolist() == rows[index][key][:3]
            item[key].fill_(-1)
        assert item["position_ids"].tolist() == list(range(len(item["input_ids"])))
        if rows[index]["multimodal_inputs"] is None:
            assert item["multi_modal_inputs"] == {}
        else:
            pixels = item["multi_modal_inputs"]["pixel_values"]
            assert pixels.tolist() == ([9, 8] if index == 1 else [3])


def test_sft_validates_full_row_before_truncation(tmp_path):
    path = str(tmp_path / "bad.parquet")
    _write_sft_parquet(
        [_row([1, 2, 3], [0, 1]), _row([1, 2], [0, None]), _row([1, 2], [0, 1])], path
    )
    dataset = FlashTokenizedSFTDataset(path, None, {"max_length": 1, "truncation": "right"})
    with pytest.raises(ValueError, match="identical lengths"):
        dataset[0]
    with pytest.raises(TypeError):
        dataset[1]
    with pytest.raises(ValueError, match="exceeds"):
        FlashTokenizedSFTDataset(path, None, {"max_length": 1})[2]
