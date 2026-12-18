"""Package suy luận đa nhãn độc lập cho vietsmart-chunk-tagger."""

from tagger_infer.predictor import ChunkTagger
from tagger_infer.schemas import ChunkInput, LabelSpec, TagPrediction, TagScore, Taxonomy

__version__ = "0.1.0"

__all__ = [
    "ChunkInput",
    "ChunkTagger",
    "LabelSpec",
    "TagPrediction",
    "TagScore",
    "Taxonomy",
    "__version__",
]
