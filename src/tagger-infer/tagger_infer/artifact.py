"""Đóng gói và nạp Versioned Artifact Bundle thống nhất giữa Colab Training và Inference."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from tagger_infer.models.registry import build_model
from tagger_infer.onnx_backend import OnnxModelRunner, is_onnxruntime_available
from tagger_infer.schemas import ArtifactMetadata, Taxonomy
from tagger_infer.tokenizer import TextTokenizer, load_tokenizer

WEIGHTS_FILE = "model.pt"
ONNX_FILE = "model.onnx"
ONNX_INT8_FILE = "model.int8.onnx"
CALIBRATION_FILE = "calibration.json"
MODEL_CONFIG_FILE = "model_config.json"
VOCAB_FILE = "vocab.json"
TAXONOMY_FILE = "taxonomy.json"
THRESHOLDS_FILE = "thresholds.json"
METADATA_FILE = "metadata.json"

VALID_BACKENDS = ("auto", "torch", "onnx", "onnx-int8")

REQUIRED_CONFIG_FILES = (
    MODEL_CONFIG_FILE,
    VOCAB_FILE,
    TAXONOMY_FILE,
    THRESHOLDS_FILE,
    METADATA_FILE,
)


@dataclass(frozen=True, slots=True)
class LoadedArtifact:
    """Trọn bộ tài nguyên đã nạp vào bộ nhớ để phục vụ suy luận."""

    model: nn.Module | None
    vocab: TextTokenizer
    taxonomy: Taxonomy
    thresholds: tuple[float, ...]
    metadata: ArtifactMetadata
    model_config: dict[str, Any]
    device: torch.device
    onnx_runner: OnnxModelRunner | None = None
    backend: str = "torch"
    temperature: float = 1.0


def resolve_device(device: str = "auto") -> torch.device:
    """Chọn thiết bị chạy suy luận (ưu tiên CUDA nếu có khi để 'auto')."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def resolve_backend(artifact_dir: Path, *, device: torch.device, backend: str = "auto") -> str:
    """Xác định backend thực tế dựa trên yêu cầu, thiết bị, file ONNX và gói onnxruntime."""
    if backend not in VALID_BACKENDS:
        raise ValueError(f"backend không hợp lệ: {backend!r}. Chọn một trong {VALID_BACKENDS}.")

    if backend != "auto":
        return backend

    if device.type == "cpu" and is_onnxruntime_available():
        if (artifact_dir / ONNX_INT8_FILE).is_file():
            return "onnx-int8"
        if (artifact_dir / ONNX_FILE).is_file():
            return "onnx"
    return "torch"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def save_artifact(
    artifact_dir: Path,
    *,
    model: nn.Module,
    model_config: dict[str, Any],
    vocab: TextTokenizer,
    taxonomy: Taxonomy,
    thresholds: dict[str, float],
    metadata: ArtifactMetadata,
) -> Path:
    """Lưu trọn bộ model artifact kèm kiểm tra khớp số nhãn trước khi ghi đĩa."""
    if int(model_config.get("num_labels", -1)) != taxonomy.num_labels:
        raise ValueError("num_labels trong model_config không khớp với taxonomy.")
    missing_labels = [lid for lid in taxonomy.label_ids if lid not in thresholds]
    if missing_labels:
        raise ValueError(f"Thiếu ngưỡng quyết định cho các nhãn: {missing_labels}")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(cpu_state, artifact_dir / WEIGHTS_FILE)

    _write_json(artifact_dir / MODEL_CONFIG_FILE, model_config)
    vocab.save(artifact_dir / VOCAB_FILE)
    _write_json(artifact_dir / TAXONOMY_FILE, taxonomy.to_dict())
    ordered_thresholds = {lid: round(float(thresholds[lid]), 4) for lid in taxonomy.label_ids}
    _write_json(artifact_dir / THRESHOLDS_FILE, ordered_thresholds)
    _write_json(artifact_dir / METADATA_FILE, metadata.to_dict())
    return artifact_dir


def load_artifact(
    artifact_dir: Path,
    device: str = "auto",
    *,
    backend: str = "auto",
    num_threads: int | None = None,
) -> LoadedArtifact:
    """Nạp artifact bundle an toàn theo backend ('auto' | 'torch' | 'onnx' | 'onnx-int8')."""
    if not artifact_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục artifact: {artifact_dir}")
    missing = [name for name in REQUIRED_CONFIG_FILES if not (artifact_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Artifact tại {artifact_dir} thiếu các file bắt buộc: {missing}")

    target_device = resolve_device(device)
    chosen_backend = resolve_backend(artifact_dir, device=target_device, backend=backend)

    model_config: dict[str, Any] = json.loads(
        (artifact_dir / MODEL_CONFIG_FILE).read_text(encoding="utf-8")
    )
    taxonomy = Taxonomy.from_dict(
        json.loads((artifact_dir / TAXONOMY_FILE).read_text(encoding="utf-8"))
    )
    vocab = load_tokenizer(artifact_dir / VOCAB_FILE)
    raw_thresholds: dict[str, Any] = json.loads(
        (artifact_dir / THRESHOLDS_FILE).read_text(encoding="utf-8")
    )
    metadata = ArtifactMetadata.from_dict(
        json.loads((artifact_dir / METADATA_FILE).read_text(encoding="utf-8"))
    )

    if int(model_config.get("num_labels", -1)) != taxonomy.num_labels:
        raise ValueError("Artifact hỏng: num_labels trong model_config lệch với taxonomy.json.")
    if int(model_config.get("vocab_size", -1)) != vocab.size:
        raise ValueError("Artifact hỏng: vocab_size trong model_config lệch với vocab.json.")

    thresholds = tuple(float(raw_thresholds.get(lid, 0.5)) for lid in taxonomy.label_ids)
    temperature = 1.0
    cal_path = artifact_dir / CALIBRATION_FILE
    if cal_path.is_file():
        cal_payload: dict[str, Any] = json.loads(cal_path.read_text(encoding="utf-8"))
        parsed_t = float(cal_payload.get("temperature", 1.0))
        if parsed_t > 0.0:
            temperature = parsed_t

    if chosen_backend in ("onnx", "onnx-int8"):
        onnx_name = ONNX_INT8_FILE if chosen_backend == "onnx-int8" else ONNX_FILE
        onnx_path = artifact_dir / onnx_name
        runner = OnnxModelRunner(onnx_path, num_threads=num_threads)
        return LoadedArtifact(
            model=None,
            vocab=vocab,
            taxonomy=taxonomy,
            thresholds=thresholds,
            metadata=metadata,
            model_config=model_config,
            device=torch.device("cpu"),
            onnx_runner=runner,
            backend=chosen_backend,
            temperature=temperature,
        )

    weights_path = artifact_dir / WEIGHTS_FILE
    if not weights_path.is_file():
        raise FileNotFoundError(f"Artifact tại {artifact_dir} thiếu file {WEIGHTS_FILE}.")

    model = build_model(model_config)
    state_dict = torch.load(
        weights_path,
        map_location=target_device,
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.to(target_device)
    model.eval()

    return LoadedArtifact(
        model=model,
        vocab=vocab,
        taxonomy=taxonomy,
        thresholds=thresholds,
        metadata=metadata,
        model_config=model_config,
        device=target_device,
        onnx_runner=None,
        backend="torch",
        temperature=temperature,
    )
