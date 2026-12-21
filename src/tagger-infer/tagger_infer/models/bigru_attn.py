"""Kiến trúc BiGRU 2 chiều kết hợp Multi-Head Attention + Masked Max/Mean Triple Pooling (v0.2)."""

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn


@dataclass(frozen=True, slots=True)
class BiGRUAttentionConfig:
    """Siêu tham số của mạng BiGRUAttentionClassifier."""

    vocab_size: int
    num_labels: int
    embed_dim: int = 160
    hidden_dim: int = 160
    num_layers: int = 2
    num_heads: int = 4
    embed_dropout: float = 0.15
    rnn_dropout: float = 0.20
    fc_dropout: float = 0.30
    pad_id: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch": "bigru_attn",
            "vocab_size": self.vocab_size,
            "num_labels": self.num_labels,
            "embed_dim": self.embed_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "embed_dropout": self.embed_dropout,
            "rnn_dropout": self.rnn_dropout,
            "fc_dropout": self.fc_dropout,
            "pad_id": self.pad_id,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BiGRUAttentionConfig":
        num_layers = int(raw.get("num_layers", 2))
        num_heads = int(raw.get("num_heads", 4))
        if num_layers < 1 or num_heads < 1:
            raise ValueError("num_layers và num_heads phải >= 1.")
        return cls(
            vocab_size=int(raw["vocab_size"]),
            num_labels=int(raw["num_labels"]),
            embed_dim=int(raw.get("embed_dim", 160)),
            hidden_dim=int(raw.get("hidden_dim", 160)),
            num_layers=num_layers,
            num_heads=num_heads,
            embed_dropout=float(raw.get("embed_dropout", 0.15)),
            rnn_dropout=float(raw.get("rnn_dropout", 0.20)),
            fc_dropout=float(raw.get("fc_dropout", 0.30)),
            pad_id=int(raw.get("pad_id", 0)),
        )


class BiGRUAttentionClassifier(nn.Module):
    """Mạng BiGRU hai chiều đóng gói chuỗi (packed) kết hợp Multi-Head Attention + Max + Mean."""

    def __init__(self, config: BiGRUAttentionConfig) -> None:
        super().__init__()
        self.config = config
        bi_dim = config.hidden_dim * 2

        self.embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.embed_dim,
            padding_idx=config.pad_id,
        )
        self.embed_drop = nn.Dropout(p=config.embed_dropout)

        gru_drop = config.rnn_dropout if config.num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=config.embed_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=gru_drop,
        )

        # Multi-Head Additive Attention trên trạng thái ẩn hai chiều [B, L, 2H]
        self.attn_w = nn.Linear(bi_dim, config.hidden_dim)
        self.attn_v = nn.Linear(config.hidden_dim, config.num_heads, bias=False)
        self.attn_out = nn.Linear(bi_dim * config.num_heads, bi_dim)

        triple_dim = bi_dim * 3
        self.layer_norm = nn.LayerNorm(triple_dim)
        self.fc_drop1 = nn.Dropout(p=config.fc_dropout)
        self.fc_hidden = nn.Linear(triple_dim, bi_dim)
        self.fc_drop2 = nn.Dropout(p=config.fc_dropout * 0.67)
        self.classifier = nn.Linear(bi_dim, config.num_labels)

    def forward(self, input_ids: Tensor) -> Tensor:
        """Nhận input_ids [B, L] và trả về raw logits [B, num_labels] bất biến với <pad>."""
        valid_mask = input_ids != self.config.pad_id
        empty_rows = ~valid_mask.any(dim=1, keepdim=True)
        first_col = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0) == 0
        eff_mask = valid_mask | (empty_rows & first_col)
        lengths = eff_mask.sum(dim=1)

        emb = self.embedding(input_ids)  # [B, L, D]
        emb = self.embed_drop(emb) * valid_mask.unsqueeze(-1).to(emb.dtype)

        packed = nn.utils.rnn.pack_padded_sequence(
            emb,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.gru(packed)
        h_seq, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)  # [B, L_m, 2H]

        mask_trim = eff_mask[:, : h_seq.size(1)]  # [B, L_m]

        # 1. Multi-Head Masked Attention Pooling
        attn_scores = self.attn_v(torch.tanh(self.attn_w(h_seq))).transpose(1, 2)  # [B, K, L_m]
        attn_scores = attn_scores.masked_fill(~mask_trim.unsqueeze(1), -1e4)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        head_ctx = torch.bmm(attn_weights, h_seq)  # [B, K, 2H]
        attn_pooled = self.attn_out(head_ctx.reshape(h_seq.size(0), -1))  # [B, 2H]

        # 2. Masked Max Pooling & Masked Mean Pooling
        mask_3d = mask_trim.unsqueeze(-1)  # [B, L_m, 1]
        max_pooled = h_seq.masked_fill(~mask_3d, -1e4).max(dim=1).values  # [B, 2H]

        mask_f = mask_3d.to(h_seq.dtype)
        mean_pooled = (h_seq * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)  # [B, 2H]

        chunk_repr = torch.cat([attn_pooled, max_pooled, mean_pooled], dim=1)  # [B, 6H]
        hidden = nn.functional.gelu(self.fc_hidden(self.fc_drop1(self.layer_norm(chunk_repr))))
        return self.classifier(self.fc_drop2(hidden))
