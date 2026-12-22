"""Package suy luận đa nhãn độc lập cho vietsmart-chunk-tagger."""

from tagger_infer.bpe import SubwordBPETokenizer
from tagger_infer.client import TaggerHttpClient
from tagger_infer.predictor import ChunkTagger
from tagger_infer.schemas import ChunkInput, LabelSpec, TagPrediction, TagScore, Taxonomy

__version__ = "1.0.0"

__all__ = [
    "ChunkInput",
    "ChunkTagger",
    "LabelSpec",
    "SubwordBPETokenizer",
    "TagPrediction",
    "TagScore",
    "TaggerHttpClient",
    "Taxonomy",
    "__version__",
]
