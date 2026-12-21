"""PyTorch Dataset và hàm collate padding động theo batch cho bài toán đa nhãn & distillation."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import Dataset

from tagger_infer.schemas import Taxonomy
from tagger_infer.text import format_chunk_input
from tagger_infer.tokenizer import TextTokenizer
from tagger_train.data.records import LabeledChunk

SampleItem = tuple[str, list[float], list[float] | None]


@dataclass(frozen=True, slots=True)
class BatchTensors:
    """Batch tensor đưa trực tiếp vào vòng lặp huấn luyện/đánh giá PyTorch."""

    input_ids: Tensor
    targets: Tensor
    teacher_logits: Tensor | None = None


class ChunkMultiLabelDataset(Dataset[SampleItem]):
    """Dataset ánh xạ mỗi LabeledChunk sang chuỗi đầu vào, multi-hot và soft teacher logits."""

    def __init__(
        self,
        records: Sequence[LabeledChunk],
        taxonomy: Taxonomy,
        *,
        teacher_logits: NDArray[np.float32] | None = None,
    ) -> None:
        if teacher_logits is not None and len(teacher_logits) != len(records):
            raise ValueError(
                f"Số dòng teacher_logits ({len(teacher_logits)}) lệch với records ({len(records)})."
            )
        self._samples: list[SampleItem] = [
            (
                format_chunk_input(rec.text, title=rec.title, section_path=rec.section_path),
                taxonomy.encode_multi_hot(rec.labels),
                teacher_logits[idx].tolist() if teacher_logits is not None else None,
            )
            for idx, rec in enumerate(records)
        ]

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> SampleItem:
        return self._samples[index]


def build_collate_fn(
    vocab: TextTokenizer,
    *,
    min_len: int = 5,
) -> Callable[[list[SampleItem]], BatchTensors]:
    """Tạo hàm gom batch pad động tới độ dài lớn nhất trong batch hiện tại."""

    def collate(batch: list[SampleItem]) -> BatchTensors:
        texts = [item[0] for item in batch]
        targets = [item[1] for item in batch]
        padded_ids, _ = vocab.encode_batch_padded(texts, min_len=min_len)
        teacher_rows = [item[2] for item in batch if item[2] is not None]
        teacher_tensor = (
            torch.tensor(teacher_rows, dtype=torch.float32)
            if len(teacher_rows) == len(batch) and len(batch) > 0
            else None
        )
        return BatchTensors(
            input_ids=torch.tensor(padded_ids, dtype=torch.long),
            targets=torch.tensor(targets, dtype=torch.float32),
            teacher_logits=teacher_tensor,
        )

    return collate
