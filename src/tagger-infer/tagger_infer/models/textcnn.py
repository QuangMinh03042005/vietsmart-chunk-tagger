"""Kiến trúc TextCNN đa tỷ lệ kèm Masked Dual Pooling tự xây dựng bằng PyTorch."""

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn


@dataclass(frozen=True, slots=True)
class TextCNNConfig:
    """Siêu tham số của mạng TextCNNClassifier."""

    vocab_size: int
    num_labels: int
    embed_dim: int = 128
    num_filters: int = 128
    kernel_sizes: tuple[int, ...] = (2, 3, 4, 5)
    embed_dropout: float = 0.15
    fc_dropout: float = 0.30
    pad_id: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch": "textcnn",
            "vocab_size": self.vocab_size,
            "num_labels": self.num_labels,
            "embed_dim": self.embed_dim,
            "num_filters": self.num_filters,
            "kernel_sizes": list(self.kernel_sizes),
            "embed_dropout": self.embed_dropout,
            "fc_dropout": self.fc_dropout,
            "pad_id": self.pad_id,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TextCNNConfig":
        kernels = tuple(int(k) for k in raw.get("kernel_sizes", [2, 3, 4, 5]))
        if not kernels or min(kernels) < 1:
            raise ValueError(f"kernel_sizes không hợp lệ: {kernels}")
        return cls(
            vocab_size=int(raw["vocab_size"]),
            num_labels=int(raw["num_labels"]),
            embed_dim=int(raw.get("embed_dim", 128)),
            num_filters=int(raw.get("num_filters", 128)),
            kernel_sizes=kernels,
            embed_dropout=float(raw.get("embed_dropout", 0.15)),
            fc_dropout=float(raw.get("fc_dropout", 0.30)),
            pad_id=int(raw.get("pad_id", 0)),
        )


class TextCNNClassifier(nn.Module):
    """Mạng CNN 1 chiều đa kernel kết hợp Masked MaxPool + MeanPool cho gán nhãn đa nhãn."""

    def __init__(self, config: TextCNNConfig) -> None:
        super().__init__()
        self.config = config
        self.max_kernel = max(config.kernel_sizes)

        self.embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.embed_dim,
            padding_idx=config.pad_id,
        )
        self.embed_drop = nn.Dropout(p=config.embed_dropout)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=config.embed_dim,
                    out_channels=config.num_filters,
                    kernel_size=k,
                )
                for k in config.kernel_sizes
            ]
        )

        pooled_dim = config.num_filters * 2 * len(config.kernel_sizes)
        self.layer_norm = nn.LayerNorm(pooled_dim)
        self.fc_drop = nn.Dropout(p=config.fc_dropout)
        self.classifier = nn.Linear(pooled_dim, config.num_labels)

    def _pad_short_sequence(self, input_ids: Tensor) -> Tensor:
        """Đảm bảo chiều dài chuỗi L >= max_kernel để mọi nhánh Conv1d đều chạy được."""
        seq_len = input_ids.size(1)
        if seq_len >= self.max_kernel:
            return input_ids
        pad_cols = self.max_kernel - seq_len
        return nn.functional.pad(input_ids, (0, pad_cols), value=self.config.pad_id)

    def forward(self, input_ids: Tensor) -> Tensor:
        """Nhận input_ids [B, L] và trả về raw logits [B, num_labels]."""
        x_ids = self._pad_short_sequence(input_ids)
        # Mặt nạ token thật [B, L] để loại bỏ vị trí <pad> khỏi bước pooling
        valid_mask = x_ids != self.config.pad_id

        emb = self.embedding(x_ids)  # [B, L, D]
        emb = self.embed_drop(emb) * valid_mask.unsqueeze(-1).to(emb.dtype)
        feat_in = emb.transpose(1, 2)  # [B, D, L]

        pooled_branches: list[Tensor] = []
        for conv, k_size in zip(self.convs, self.config.kernel_sizes, strict=True):
            act = nn.functional.relu(conv(feat_in))  # [B, F, L_out]
            out_len = act.size(2)
            # Cửa sổ [i, i + k_size) chỉ hợp lệ khi điểm cuối i + k_size - 1 không phải <pad>
            win_mask = valid_mask[:, k_size - 1 : k_size - 1 + out_len].clone()
            # Với câu cực ngắn (< k_size), luôn giữ cửa sổ đầu tiên hợp lệ để không chia 0
            empty_rows = ~win_mask.any(dim=1)
            if empty_rows.any():
                win_mask[empty_rows, 0] = True
            win_mask_3d = win_mask.unsqueeze(1)  # [B, 1, L_out]

            masked_for_max = act.masked_fill(~win_mask_3d, -1e4)
            max_pooled = masked_for_max.max(dim=2).values  # [B, F]

            win_float = win_mask_3d.to(act.dtype)
            denom = win_float.sum(dim=2).clamp_min(1.0)
            mean_pooled = (act * win_float).sum(dim=2) / denom  # [B, F]

            pooled_branches.append(torch.cat([max_pooled, mean_pooled], dim=1))

        chunk_repr = torch.cat(pooled_branches, dim=1)  # [B, 2 * F * num_kernels]
        normed = self.fc_drop(self.layer_norm(chunk_repr))
        return self.classifier(normed)  # [B, num_labels]
