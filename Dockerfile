# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Chỉ đóng gói tagger-infer[onnx] + PyTorch CPU-only (0 thư viện training / 0 CUDA)
COPY src/tagger-infer/pyproject.toml src/tagger-infer/pyproject.toml
COPY src/tagger-infer/tagger_infer src/tagger-infer/tagger_infer

RUN uv venv /app/.venv \
    && uv pip install --python /app/.venv/bin/python --no-cache \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        --index-strategy unsafe-best-match \
        "./src/tagger-infer[onnx]"


FROM python:3.12-slim-bookworm AS runtime

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    TAGGER_ARTIFACT_DIR=/app/artifacts/v0.5.1 \
    TAGGER_BACKEND=onnx \
    TAGGER_DEVICE=cpu \
    TAGGER_HOST=0.0.0.0 \
    TAGGER_PORT=8002

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --create-home appuser \
    && mkdir -p /app/artifacts \
    && chown -R appuser:appgroup /app/artifacts

WORKDIR /app
COPY --from=builder --chown=appuser:appgroup /app/.venv /app/.venv

USER appuser
EXPOSE 8002

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8002/health', timeout=3)"

CMD ["uvicorn", "tagger_infer.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8002", "--no-access-log"]
