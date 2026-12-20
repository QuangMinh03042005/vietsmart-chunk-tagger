"""Bảng đăng ký kiến trúc model để dễ mở rộng qua các phiên bản (v0.1 -> v1.0)."""

from collections.abc import Callable
from typing import Any

from torch import nn

from tagger_infer.models.bigru_attn import BiGRUAttentionClassifier, BiGRUAttentionConfig
from tagger_infer.models.textcnn import TextCNNClassifier, TextCNNConfig
from tagger_infer.models.transformer import TransformerClassifier, TransformerConfig


def _build_textcnn(raw_config: dict[str, Any]) -> nn.Module:
    return TextCNNClassifier(TextCNNConfig.from_dict(raw_config))


def _build_bigru_attn(raw_config: dict[str, Any]) -> nn.Module:
    return BiGRUAttentionClassifier(BiGRUAttentionConfig.from_dict(raw_config))


def _build_transformer(raw_config: dict[str, Any]) -> nn.Module:
    return TransformerClassifier(TransformerConfig.from_dict(raw_config))


MODEL_REGISTRY: dict[str, Callable[[dict[str, Any]], nn.Module]] = {
    "textcnn": _build_textcnn,
    "bigru_attn": _build_bigru_attn,
    "transformer": _build_transformer,
}


def build_model(raw_config: dict[str, Any]) -> nn.Module:
    """Khởi tạo nn.Module từ dictionary cấu hình đã lưu trong model_config.json."""
    arch = str(raw_config.get("arch", "")).lower()
    if arch not in MODEL_REGISTRY:
        supported = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Kiến trúc '{arch}' chưa được hỗ trợ. Hỗ trợ: [{supported}]")
    return MODEL_REGISTRY[arch](raw_config)
