"""Các kiến trúc mạng Deep Learning phân loại đa nhãn của vietsmart-chunk-tagger."""

from tagger_infer.models.registry import MODEL_REGISTRY, build_model
from tagger_infer.models.textcnn import TextCNNClassifier, TextCNNConfig

__all__ = [
    "MODEL_REGISTRY",
    "TextCNNClassifier",
    "TextCNNConfig",
    "build_model",
]
