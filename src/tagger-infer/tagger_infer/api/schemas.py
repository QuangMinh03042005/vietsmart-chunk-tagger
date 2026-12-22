"""Pydantic schemas tại biên giao tiếp HTTP của FastAPI microservice."""

from pydantic import BaseModel, Field

from tagger_infer.schemas import TagPrediction


class TagRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)
    title: str = Field(default="", max_length=500)
    section_path: str = Field(default="", max_length=500)
    chunk_id: str = Field(default="", max_length=200)
    top_k: int | None = Field(default=None, ge=1, le=100)


class BatchTagRequest(BaseModel):
    chunks: list[TagRequest] = Field(..., min_length=1, max_length=256)
    batch_size: int = Field(default=64, ge=1, le=256)
    top_k: int | None = Field(default=None, ge=1, le=100)


class TagScoreOut(BaseModel):
    label_id: str
    group: str
    name_vi: str
    probability: float
    threshold: float
    active: bool


class TagResponse(BaseModel):
    chunk_id: str
    tags: list[str]
    scores: list[TagScoreOut]
    model_version: str
    latency_ms: float

    @classmethod
    def from_domain(cls, pred: TagPrediction) -> "TagResponse":
        return cls(
            chunk_id=pred.chunk_id,
            tags=list(pred.tags),
            scores=[
                TagScoreOut(
                    label_id=s.label_id,
                    group=s.group,
                    name_vi=s.name_vi,
                    probability=s.probability,
                    threshold=s.threshold,
                    active=s.active,
                )
                for s in pred.scores
            ],
            model_version=pred.model_version,
            latency_ms=pred.latency_ms,
        )


class BatchTagResponse(BaseModel):
    count: int
    model_version: str
    results: list[TagResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    device: str
    backend: str


class LabelInfoOut(BaseModel):
    id: str
    group: str
    name_vi: str
    threshold: float


class TaxonomyLabelOut(BaseModel):
    id: str
    group: str
    name_vi: str
    description: str


class TaxonomyResponse(BaseModel):
    version: str
    description: str
    num_labels: int
    labels: list[TaxonomyLabelOut]


class ModelInfoResponse(BaseModel):
    model_version: str
    arch: str
    trained_at: str
    git_sha: str
    device: str
    backend: str
    num_labels: int
    labels: list[LabelInfoOut]
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
