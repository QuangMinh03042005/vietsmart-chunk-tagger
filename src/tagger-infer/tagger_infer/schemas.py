"""Kiểu dữ liệu miền của tầng suy luận và taxonomy nhãn."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class LabelSpec:
    """Đặc tả 1 nhãn trong hệ thống đa nhãn."""

    id: str
    group: str
    name_vi: str
    description: str = ""
    keywords: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "group": self.group,
            "name_vi": self.name_vi,
            "description": self.description,
            "keywords": list(self.keywords),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "LabelSpec":
        # Any ở biên parse JSON/YAML sang kiểu miền tĩnh
        keywords = tuple(str(kw) for kw in raw.get("keywords", []))
        return cls(
            id=str(raw["id"]),
            group=str(raw["group"]),
            name_vi=str(raw["name_vi"]),
            description=str(raw.get("description", "")),
            keywords=keywords,
        )


@dataclass(frozen=True, slots=True)
class Taxonomy:
    """Bộ nhãn cố định đảm bảo thứ tự index đồng nhất giữa train và inference."""

    version: str
    labels: tuple[LabelSpec, ...]
    description: str = ""

    @property
    def num_labels(self) -> int:
        return len(self.labels)

    @property
    def label_ids(self) -> tuple[str, ...]:
        return tuple(item.id for item in self.labels)

    def index_map(self) -> dict[str, int]:
        return {item.id: idx for idx, item in enumerate(self.labels)}

    def encode_multi_hot(self, active_labels: list[str] | tuple[str, ...]) -> list[float]:
        mapping = self.index_map()
        vec = [0.0] * len(self.labels)
        for label_id in active_labels:
            if label_id not in mapping:
                raise ValueError(f"Nhãn không thuộc taxonomy ({self.version}): {label_id}")
            vec[mapping[label_id]] = 1.0
        return vec

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "description": self.description,
            "labels": [item.to_dict() for item in self.labels],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Taxonomy":
        labels = tuple(LabelSpec.from_dict(item) for item in raw.get("labels", []))
        if not labels:
            raise ValueError("Taxonomy không được rỗng.")
        seen: set[str] = set()
        for item in labels:
            if item.id in seen:
                raise ValueError(f"Trùng mã nhãn trong taxonomy: {item.id}")
            seen.add(item.id)
        return cls(
            version=str(raw.get("version", "0.1.0")),
            description=str(raw.get("description", "")),
            labels=labels,
        )

    @classmethod
    def from_yaml(cls, path: Path) -> "Taxonomy":
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"File taxonomy YAML không hợp lệ: {path}")
        return cls.from_dict(raw)


@dataclass(frozen=True, slots=True)
class ChunkInput:
    """Đầu vào 1 chunk tương thích với schema chunk của vietsmart-rag."""

    text: str
    title: str = ""
    section_path: str = ""
    chunk_id: str = ""


@dataclass(frozen=True, slots=True)
class TagScore:
    """Kết quả điểm xác suất và ngưỡng của từng nhãn."""

    label_id: str
    group: str
    name_vi: str
    probability: float
    threshold: float
    active: bool


@dataclass(frozen=True, slots=True)
class TagPrediction:
    """Kết quả dự đoán đa nhãn hoàn chỉnh cho 1 chunk."""

    chunk_id: str
    tags: tuple[str, ...]
    scores: tuple[TagScore, ...]
    model_version: str
    latency_ms: float


@dataclass(frozen=True, slots=True)
class ArtifactMetadata:
    """Thông tin định danh và truy vết phiên bản của model artifact."""

    model_version: str
    arch: str
    trained_at: str
    git_sha: str = "unknown"
    dataset_summary: dict[str, Any] = field(default_factory=dict)
    val_metrics: dict[str, float] = field(default_factory=dict)
    test_metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "arch": self.arch,
            "trained_at": self.trained_at,
            "git_sha": self.git_sha,
            "dataset_summary": self.dataset_summary,
            "val_metrics": self.val_metrics,
            "test_metrics": self.test_metrics,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ArtifactMetadata":
        return cls(
            model_version=str(raw["model_version"]),
            arch=str(raw["arch"]),
            trained_at=str(raw["trained_at"]),
            git_sha=str(raw.get("git_sha", "unknown")),
            dataset_summary=dict(raw.get("dataset_summary", {})),
            val_metrics={k: float(v) for k, v in raw.get("val_metrics", {}).items()},
            test_metrics={k: float(v) for k, v in raw.get("test_metrics", {}).items()},
        )
