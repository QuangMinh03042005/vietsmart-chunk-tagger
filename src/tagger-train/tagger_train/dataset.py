"""PyTorch Dataset và hàm collate padding động theo batch cho bài toán đa nhãn."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils.data import Dataset

from tagger_infer.schemas import Taxonomy
from tagger_infer.text import format_chunk_input
from tagger_infer.tokenizer import TextTokenizer
from tagger_train.data.records import LabeledChunk


@dataclass(frozen=True, slots=True)
class BatchTensors:
    """Batch tensor đưa trực tiếp vào vòng lặp huấn luyện/đánh giá PyTorch."""

    input_ids: Tensor
    targets: Tensor


class ChunkMultiLabelDataset(Dataset[tuple[str, list[float]]]):
    """Dataset ánh xạ mỗi LabeledChunk sang chuỗi đầu vào và vector multi-hot."""

    def __init__(self, records: Sequence[LabeledChunk], taxonomy: Taxonomy) -> None:
        self._samples: list[tuple[str, list[float]]] = [
            (
                format_chunk_input(rec.text, title=rec.title, section_path=rec.section_path),
                taxonomy.encode_multi_hot(rec.labels),
            )
            for rec in records
        ]

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> tuple[str, list[float]]:
        return self._samples[index]


def build_collate_fn(
    vocab: TextTokenizer,
    *,
    min_len: int = 5,
) -> Callable[[list[tuple[str, list[float]]]], BatchTensors]:
    """Tạo hàm gom batch pad động tới độ dài lớn nhất trong batch hiện tại."""

    def collate(batch: list[tuple[str, list[float]]]) -> BatchTensors:
        texts = [item[0] for item in batch]
        targets = [item[1] for item in batch]
        padded_ids, _ = vocab.encode_batch_padded(texts, min_len=min_len)
        return BatchTensors(
            input_ids=torch.tensor(padded_ids, dtype=torch.long),
            targets=torch.tensor(targets, dtype=torch.float32),
        )

    return collate
