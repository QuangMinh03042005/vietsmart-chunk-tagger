"""Ứng dụng FastAPI phục vụ suy luận gán nhãn đa nhãn cho vietsmart-rag."""

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from tagger_infer.api.schemas import (
    BatchTagRequest,
    BatchTagResponse,
    HealthResponse,
    LabelInfoOut,
    ModelInfoResponse,
    TagRequest,
    TagResponse,
    TaxonomyLabelOut,
    TaxonomyResponse,
)
from tagger_infer.predictor import ChunkTagger
from tagger_infer.schemas import ChunkInput

logger = logging.getLogger(__name__)

ENV_ARTIFACT_DIR = "TAGGER_ARTIFACT_DIR"
ENV_DEVICE = "TAGGER_DEVICE"
ENV_BACKEND = "TAGGER_BACKEND"
ENV_ORT_THREADS = "TAGGER_ORT_THREADS"
ENV_CORS_ORIGINS = "TAGGER_CORS_ORIGINS"
ENV_HOST = "TAGGER_HOST"
ENV_PORT = "TAGGER_PORT"


def _get_tagger(request: Request) -> ChunkTagger:
    tagger: ChunkTagger | None = getattr(request.app.state, "tagger", None)
    if tagger is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifact chưa được nạp. Kiểm tra biến TAGGER_ARTIFACT_DIR.",
        )
    return tagger


def create_app(
    artifact_dir: Path | str | None = None,
    device: str | None = None,
    backend: str | None = None,
    num_threads: int | None = None,
) -> FastAPI:
    """Khởi tạo FastAPI app gắn kèm vòng đời nạp ChunkTagger vào app.state."""
    resolved_dir = Path(artifact_dir or os.environ.get(ENV_ARTIFACT_DIR, "artifacts/v0.5.1"))
    resolved_device = device or os.environ.get(ENV_DEVICE, "auto")
    resolved_backend = backend or os.environ.get(ENV_BACKEND, "auto")
    env_threads = os.environ.get(ENV_ORT_THREADS)
    resolved_threads = (
        num_threads if num_threads is not None else (int(env_threads) if env_threads else None)
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        tagger = ChunkTagger.from_artifact(
            resolved_dir,
            device=resolved_device,
            backend=resolved_backend,
            num_threads=resolved_threads,
        )
        app.state.tagger = tagger
        logger.info(
            "Đã nạp artifact v%s (arch=%s, backend=%s, device=%s, labels=%d)",
            tagger.metadata.model_version,
            tagger.metadata.arch,
            tagger.backend,
            tagger.device,
            tagger.taxonomy.num_labels,
        )
        yield
        app.state.tagger = None

    app = FastAPI(
        title="VietSmart Chunk Tagger API",
        description="Microservice gán nhãn đa nhãn PyTorch/ONNX cho các chunk của vietsmart-rag",
        version="1.0.0",
        lifespan=lifespan,
    )

    cors_raw = os.environ.get(ENV_CORS_ORIGINS, "").strip()
    if cors_raw:
        origins = [item.strip() for item in cors_raw.split(",") if item.strip()]
        if origins:
            app.add_middleware(
                CORSMiddleware,
                allow_origins=origins,
                allow_credentials=False,
                allow_methods=["GET", "POST"],
                allow_headers=["*"],
            )

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        tagger: ChunkTagger | None = getattr(request.app.state, "tagger", None)
        if tagger is None:
            return HealthResponse(
                status="unloaded",
                model_loaded=False,
                model_version="none",
                device="none",
                backend="none",
            )
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_version=tagger.metadata.model_version,
            device=tagger.device,
            backend=tagger.backend,
        )

    @app.get("/v1/taxonomy", response_model=TaxonomyResponse)
    def taxonomy_info(tagger: ChunkTagger = Depends(_get_tagger)) -> TaxonomyResponse:
        tax = tagger.taxonomy
        return TaxonomyResponse(
            version=tax.version,
            description=tax.description,
            num_labels=tax.num_labels,
            labels=[
                TaxonomyLabelOut(
                    id=spec.id,
                    group=spec.group,
                    name_vi=spec.name_vi,
                    description=spec.description,
                )
                for spec in tax.labels
            ],
        )

    @app.get("/v1/model-info", response_model=ModelInfoResponse)
    def model_info(tagger: ChunkTagger = Depends(_get_tagger)) -> ModelInfoResponse:
        thresh_map = tagger.thresholds
        meta = tagger.metadata
        return ModelInfoResponse(
            model_version=meta.model_version,
            arch=meta.arch,
            trained_at=meta.trained_at,
            git_sha=meta.git_sha,
            device=tagger.device,
            backend=tagger.backend,
            num_labels=tagger.taxonomy.num_labels,
            labels=[
                LabelInfoOut(
                    id=spec.id,
                    group=spec.group,
                    name_vi=spec.name_vi,
                    threshold=thresh_map[spec.id],
                )
                for spec in tagger.taxonomy.labels
            ],
            val_metrics=meta.val_metrics,
            test_metrics=meta.test_metrics,
        )

    @app.post("/v1/tag", response_model=TagResponse)
    def tag_single(
        payload: TagRequest,
        tagger: ChunkTagger = Depends(_get_tagger),
    ) -> TagResponse:
        pred = tagger.predict_one(
            payload.text,
            title=payload.title,
            section_path=payload.section_path,
            chunk_id=payload.chunk_id,
            top_k=payload.top_k,
        )
        return TagResponse.from_domain(pred)

    @app.post("/v1/tag/batch", response_model=BatchTagResponse)
    def tag_batch(
        payload: BatchTagRequest,
        tagger: ChunkTagger = Depends(_get_tagger),
    ) -> BatchTagResponse:
        inputs = [
            ChunkInput(
                text=item.text,
                title=item.title,
                section_path=item.section_path,
                chunk_id=item.chunk_id,
            )
            for item in payload.chunks
        ]
        preds = tagger.predict_batch(
            inputs,
            batch_size=payload.batch_size,
            top_k=payload.top_k,
        )
        return BatchTagResponse(
            count=len(preds),
            model_version=tagger.metadata.model_version,
            results=[TagResponse.from_domain(p) for p in preds],
        )

    return app


def run() -> None:
    """Entrypoint lệnh `tagger-api` chạy uvicorn server."""
    host = os.environ.get(ENV_HOST, "127.0.0.1")
    port = int(os.environ.get(ENV_PORT, "8002"))
    uvicorn.run(create_app(), host=host, port=port)
