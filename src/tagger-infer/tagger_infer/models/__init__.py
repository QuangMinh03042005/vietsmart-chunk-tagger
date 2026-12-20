"""Các kiến trúc mạng Deep Learning phân loại đa nhãn của vietsmart-chunk-tagger."""

from tagger_infer.models.bigru_attn import BiGRUAttentionClassifier, BiGRUAttentionConfig
from tagger_infer.models.registry import MODEL_REGISTRY, build_model
from tagger_infer.models.textcnn import TextCNNClassifier, TextCNNConfig
from tagger_infer.models.transformer import TransformerClassifier, TransformerConfig

__all__ = [
    "MODEL_REGISTRY",
    "BiGRUAttentionClassifier",
    "BiGRUAttentionConfig",
    "TextCNNClassifier",
    "TextCNNConfig",
    "TransformerClassifier",
    "TransformerConfig",
    "build_model",
]
