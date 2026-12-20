"""Kiến trúc Vanilla Mini Pre-LN Transformer Encoder 2 tầng tự xây dựng bằng PyTorch (v0.3)."""

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn


@dataclass(frozen=True, slots=True)
class TransformerConfig:
    """Siêu tham số của mạng TransformerClassifier tối giản."""

    vocab_size: int
    num_labels: int
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 2
    ffn_dim: int = 256
    max_pos_len: int = 512
    dropout: float = 0.15
    fc_dropout: float = 0.25
    pad_id: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch": "transformer",
            "vocab_size": self.vocab_size,
            "num_labels": self.num_labels,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "ffn_dim": self.ffn_dim,
            "max_pos_len": self.max_pos_len,
            "dropout": self.dropout,
            "fc_dropout": self.fc_dropout,
            "pad_id": self.pad_id,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TransformerConfig":
        d_model = int(raw.get("d_model", 128))
        num_heads = int(raw.get("num_heads", 4))
        num_layers = int(raw.get("num_layers", 2))
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) phải chia hết cho num_heads ({num_heads}).")
        if num_layers < 1:
            raise ValueError("num_layers phải >= 1.")
        return cls(
            vocab_size=int(raw["vocab_size"]),
            num_labels=int(raw["num_labels"]),
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            ffn_dim=int(raw.get("ffn_dim", 256)),
            max_pos_len=int(raw.get("max_pos_len", 512)),
            dropout=float(raw.get("dropout", 0.15)),
            fc_dropout=float(raw.get("fc_dropout", 0.25)),
            pad_id=int(raw.get("pad_id", 0)),
        )


class _PreLNEncoderLayer(nn.Module):
    """Một tầng Transformer Encoder Pre-LN chuẩn: Multi-Head Self-Attention + FFN."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim**-0.5

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(p=dropout)
        self.resid_drop = nn.Dropout(p=dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(p=dropout),
        )

    def forward(self, x: Tensor, valid_mask: Tensor) -> Tensor:
        bsz, seq_len, dim = x.shape

        # 1. Pre-LN Multi-Head Self-Attention (che vị trí <pad> bằng -1e4)
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # mỗi tensor: [B, H, L, d_k]

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, L, L]
        key_mask = valid_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
        scores = scores.masked_fill(~key_mask, -1e4)
        weights = self.attn_drop(torch.softmax(scores, dim=-1))

        ctx = torch.matmul(weights, v).transpose(1, 2).reshape(bsz, seq_len, dim)
        x = x + self.resid_drop(self.out_proj(ctx))

        # 2. Pre-LN Feed-Forward Network
        x = x + self.ffn(self.norm2(x))
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class TransformerClassifier(nn.Module):
    """Vanilla Mini Transformer Encoder + Masked Dual Pooling (Max + Mean) -> Linear."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.d_model,
            padding_idx=config.pad_id,
        )
        self.pos_emb = nn.Embedding(
            num_embeddings=config.max_pos_len,
            embedding_dim=config.d_model,
        )
        self.emb_norm = nn.LayerNorm(config.d_model)
        self.emb_drop = nn.Dropout(p=config.dropout)

        self.layers = nn.ModuleList(
            [
                _PreLNEncoderLayer(
                    d_model=config.d_model,
                    num_heads=config.num_heads,
                    ffn_dim=config.ffn_dim,
                    dropout=config.dropout,
                )
                for _ in range(config.num_layers)
            ]
        )

        pooled_dim = config.d_model * 2
        self.head_norm = nn.LayerNorm(pooled_dim)
        self.head_drop = nn.Dropout(p=config.fc_dropout)
        self.classifier = nn.Linear(pooled_dim, config.num_labels)

    def forward(self, input_ids: Tensor) -> Tensor:
        """Nhận input_ids [B, L] và trả về raw logits [B, num_labels] bất biến với <pad>."""
        seq_len = min(input_ids.size(1), self.config.max_pos_len)
        x_ids = input_ids[:, :seq_len]

        valid_mask = x_ids != self.config.pad_id
        eff_mask = valid_mask.clone()
        empty_rows = ~eff_mask.any(dim=1)
        if empty_rows.any():
            eff_mask[empty_rows, 0] = True

        positions = torch.arange(seq_len, device=x_ids.device).unsqueeze(0)
        x = self.emb_norm(self.tok_emb(x_ids) + self.pos_emb(positions))
        x = self.emb_drop(x) * eff_mask.unsqueeze(-1).to(x.dtype)

        for layer in self.layers:
            x = layer(x, eff_mask)

        mask_3d = eff_mask.unsqueeze(-1)
        max_pooled = x.masked_fill(~mask_3d, -1e4).max(dim=1).values
        mask_f = mask_3d.to(x.dtype)
        mean_pooled = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)

        chunk_repr = torch.cat([max_pooled, mean_pooled], dim=1)
        return self.classifier(self.head_drop(self.head_norm(chunk_repr)))
