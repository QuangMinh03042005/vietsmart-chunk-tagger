"""Đọc và kiểm tra cấu hình pipeline huấn luyện từ file YAML."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from tagger_infer.tokenizer import TokenizerConfig


@dataclass(frozen=True, slots=True)
class SourceSpec:
    """Cấu hình 1 nguồn dữ liệu (local_jsonl hoặc huggingface)."""

    kind: str
    path: str = ""
    name: str = ""
    split: str = "train"
    max_docs: int = 2000
    max_chunks_per_doc: int = 25
    text_fields: tuple[str, ...] = ("content", "text")
    title_fields: tuple[str, ...] = ("title",)
    category_fields: tuple[str, ...] = ("category", "topic", "type")
    default_domain: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SourceSpec":
        kind = str(raw["kind"])
        if kind not in {"local_jsonl", "huggingface"}:
            raise ValueError(f"Nguồn dữ liệu không hỗ trợ: {kind}")
        default_dom = raw.get("default_domain")
        return cls(
            kind=kind,
            path=str(raw.get("path", "")),
            name=str(raw.get("name", "")),
            split=str(raw.get("split", "train")),
            max_docs=int(raw.get("max_docs", 2000)),
            max_chunks_per_doc=int(raw.get("max_chunks_per_doc", 25)),
            text_fields=tuple(str(x) for x in raw.get("text_fields", ["content", "text"])),
            title_fields=tuple(str(x) for x in raw.get("title_fields", ["title"])),
            category_fields=tuple(str(x) for x in raw.get("category_fields", ["category"])),
            default_domain=str(default_dom) if default_dom else None,
        )


@dataclass(frozen=True, slots=True)
class DataSectionConfig:
    max_chunk_chars: int
    min_chunk_chars: int
    train_ratio: float
    val_ratio: float
    seed: int
    sources: tuple[SourceSpec, ...]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DataSectionConfig":
        sources = tuple(SourceSpec.from_dict(item) for item in raw.get("sources", []))
        if not sources:
            raise ValueError("Cấu hình data.sources không được rỗng.")
        train_ratio = float(raw.get("train_ratio", 0.8))
        val_ratio = float(raw.get("val_ratio", 0.1))
        if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1.0:
            raise ValueError("train_ratio + val_ratio phải nằm trong khoảng (0, 1).")
        return cls(
            max_chunk_chars=int(raw.get("max_chunk_chars", 1200)),
            min_chunk_chars=int(raw.get("min_chunk_chars", 40)),
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=int(raw.get("seed", 42)),
            sources=sources,
        )


@dataclass(frozen=True, slots=True)
class ModelSectionConfig:
    arch: str = "textcnn"
    embed_dim: int = 128
    num_filters: int = 128
    kernel_sizes: tuple[int, ...] = (2, 3, 4, 5)
    embed_dropout: float = 0.15
    fc_dropout: float = 0.30

    def to_model_dict(self, *, vocab_size: int, num_labels: int) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "vocab_size": vocab_size,
            "num_labels": num_labels,
            "embed_dim": self.embed_dim,
            "num_filters": self.num_filters,
            "kernel_sizes": list(self.kernel_sizes),
            "embed_dropout": self.embed_dropout,
            "fc_dropout": self.fc_dropout,
            "pad_id": 0,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ModelSectionConfig":
        return cls(
            arch=str(raw.get("arch", "textcnn")),
            embed_dim=int(raw.get("embed_dim", 128)),
            num_filters=int(raw.get("num_filters", 128)),
            kernel_sizes=tuple(int(k) for k in raw.get("kernel_sizes", [2, 3, 4, 5])),
            embed_dropout=float(raw.get("embed_dropout", 0.15)),
            fc_dropout=float(raw.get("fc_dropout", 0.30)),
        )


@dataclass(frozen=True, slots=True)
class TrainSectionConfig:
    epochs: int = 15
    batch_size: int = 64
    lr: float = 0.002
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    max_pos_weight: float = 12.0
    early_stopping_patience: int = 4
    num_workers: int = 0
    seed: int = 42

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TrainSectionConfig":
        return cls(
            epochs=int(raw.get("epochs", 15)),
            batch_size=int(raw.get("batch_size", 64)),
            lr=float(raw.get("lr", 0.002)),
            weight_decay=float(raw.get("weight_decay", 0.01)),
            max_grad_norm=float(raw.get("max_grad_norm", 1.0)),
            max_pos_weight=float(raw.get("max_pos_weight", 12.0)),
            early_stopping_patience=int(raw.get("early_stopping_patience", 4)),
            num_workers=int(raw.get("num_workers", 0)),
            seed=int(raw.get("seed", 42)),
        )


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Toàn bộ cấu hình phiên bản của một lần chạy huấn luyện."""

    version: str
    taxonomy_path: Path
    processed_dir: Path
    data: DataSectionConfig
    tokenizer: TokenizerConfig
    model: ModelSectionConfig
    train: TrainSectionConfig

    @classmethod
    def from_yaml(cls, path: Path) -> "PipelineConfig":
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"File cấu hình YAML không hợp lệ: {path}")
        return cls(
            version=str(raw.get("version", "0.1.0")),
            taxonomy_path=Path(str(raw["taxonomy_path"])),
            processed_dir=Path(str(raw["processed_dir"])),
            data=DataSectionConfig.from_dict(raw["data"]),
            tokenizer=TokenizerConfig.from_dict(raw.get("tokenizer", {})),
            model=ModelSectionConfig.from_dict(raw.get("model", {})),
            train=TrainSectionConfig.from_dict(raw.get("train", {})),
        )
