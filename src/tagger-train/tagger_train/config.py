"""Đọc và kiểm tra cấu hình pipeline huấn luyện từ file YAML (hỗ trợ cả v0.1 và v0.2)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from tagger_infer.tokenizer import TokenizerConfig


@dataclass(frozen=True, slots=True)
class SourceSpec:
    """Cấu hình 1 nguồn dữ liệu (local_jsonl hoặc huggingface kèm subset & cân bằng nhãn)."""

    kind: str
    path: str = ""
    name: str = ""
    subset: str | None = None
    split: str = "train"
    max_docs: int = 2000
    max_chunks_per_doc: int = 25
    max_per_category: int | None = None
    is_encyclopedic: bool = False
    streaming: bool = True
    text_fields: tuple[str, ...] = ("content", "text")
    title_fields: tuple[str, ...] = ("title",)
    category_fields: tuple[str, ...] = ("category", "topic", "type", "label")
    default_domain: str | None = None
    always_domains: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SourceSpec":
        kind = str(raw["kind"])
        if kind not in {"local_jsonl", "huggingface"}:
            raise ValueError(f"Nguồn dữ liệu không hỗ trợ: {kind}")
        default_dom = raw.get("default_domain")
        subset_raw = raw.get("subset")
        max_cat_raw = raw.get("max_per_category")
        return cls(
            kind=kind,
            path=str(raw.get("path", "")),
            name=str(raw.get("name", "")),
            subset=str(subset_raw) if subset_raw else None,
            split=str(raw.get("split", "train")),
            max_docs=int(raw.get("max_docs", 2000)),
            max_chunks_per_doc=int(raw.get("max_chunks_per_doc", 25)),
            max_per_category=int(max_cat_raw) if max_cat_raw is not None else None,
            is_encyclopedic=bool(raw.get("is_encyclopedic", False)),
            streaming=bool(raw.get("streaming", True)),
            text_fields=tuple(str(x) for x in raw.get("text_fields", ["content", "text"])),
            title_fields=tuple(str(x) for x in raw.get("title_fields", ["title"])),
            category_fields=tuple(str(x) for x in raw.get("category_fields", ["category"])),
            default_domain=str(default_dom) if default_dom else None,
            always_domains=tuple(str(x) for x in raw.get("always_domains", [])),
        )


@dataclass(frozen=True, slots=True)
class DataSectionConfig:
    max_chunk_chars: int
    min_chunk_chars: int
    train_ratio: float
    val_ratio: float
    seed: int
    sources: tuple[SourceSpec, ...]
    table_aug_ratio: float = 0.0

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
            table_aug_ratio=float(raw.get("table_aug_ratio", 0.0)),
        )


@dataclass(frozen=True, slots=True)
class ModelSectionConfig:
    arch: str = "textcnn"
    embed_dim: int = 128
    num_filters: int = 128
    kernel_sizes: tuple[int, ...] = (2, 3, 4, 5)
    hidden_dim: int = 160
    num_layers: int = 2
    num_heads: int = 4
    d_model: int = 128
    ffn_dim: int = 256
    max_pos_len: int = 512
    dropout: float = 0.15
    embed_dropout: float = 0.15
    rnn_dropout: float = 0.20
    fc_dropout: float = 0.30

    def min_seq_len(self) -> int:
        if self.arch == "textcnn":
            return max(self.kernel_sizes)
        return 2

    def to_model_dict(self, *, vocab_size: int, num_labels: int) -> dict[str, Any]:
        if self.arch == "transformer":
            return {
                "arch": "transformer",
                "vocab_size": vocab_size,
                "num_labels": num_labels,
                "d_model": self.d_model,
                "num_heads": self.num_heads,
                "num_layers": self.num_layers,
                "ffn_dim": self.ffn_dim,
                "max_pos_len": self.max_pos_len,
                "dropout": self.dropout,
                "fc_dropout": self.fc_dropout,
                "pad_id": 0,
            }
        if self.arch == "bigru_attn":
            return {
                "arch": "bigru_attn",
                "vocab_size": vocab_size,
                "num_labels": num_labels,
                "embed_dim": self.embed_dim,
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "num_heads": self.num_heads,
                "embed_dropout": self.embed_dropout,
                "rnn_dropout": self.rnn_dropout,
                "fc_dropout": self.fc_dropout,
                "pad_id": 0,
            }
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
            arch=str(raw.get("arch", "textcnn")).lower(),
            embed_dim=int(raw.get("embed_dim", 128)),
            num_filters=int(raw.get("num_filters", 128)),
            kernel_sizes=tuple(int(k) for k in raw.get("kernel_sizes", [2, 3, 4, 5])),
            hidden_dim=int(raw.get("hidden_dim", 160)),
            num_layers=int(raw.get("num_layers", 2)),
            num_heads=int(raw.get("num_heads", 4)),
            d_model=int(raw.get("d_model", 128)),
            ffn_dim=int(raw.get("ffn_dim", 256)),
            max_pos_len=int(raw.get("max_pos_len", 512)),
            dropout=float(raw.get("dropout", 0.15)),
            embed_dropout=float(raw.get("embed_dropout", 0.15)),
            rnn_dropout=float(raw.get("rnn_dropout", 0.20)),
            fc_dropout=float(raw.get("fc_dropout", 0.30)),
        )


@dataclass(frozen=True, slots=True)
class TrainSectionConfig:
    loss: str = "bce"
    asl_gamma_neg: float = 2.0
    asl_gamma_pos: float = 1.0
    asl_clip: float = 0.05
    epochs: int = 15
    warmup_epochs: int = 1
    batch_size: int = 64
    lr: float = 0.002
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    max_pos_weight: float = 12.0
    early_stopping_patience: int = 4
    num_workers: int = 0
    seed: int = 42
    calibrate_temperature: bool = False
    min_threshold: float = 0.25
    max_threshold: float = 0.68

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TrainSectionConfig":
        loss = str(raw.get("loss", "bce")).lower()
        if loss not in {"bce", "asl"}:
            raise ValueError(f"Hàm loss không hỗ trợ: {loss} (chỉ hỗ trợ bce | asl)")
        return cls(
            loss=loss,
            asl_gamma_neg=float(raw.get("asl_gamma_neg", 4.0)),
            asl_gamma_pos=float(raw.get("asl_gamma_pos", 0.0)),
            asl_clip=float(raw.get("asl_clip", 0.05)),
            epochs=int(raw.get("epochs", 15)),
            warmup_epochs=int(raw.get("warmup_epochs", 1)),
            batch_size=int(raw.get("batch_size", 64)),
            lr=float(raw.get("lr", 0.002)),
            weight_decay=float(raw.get("weight_decay", 0.01)),
            max_grad_norm=float(raw.get("max_grad_norm", 1.0)),
            max_pos_weight=float(raw.get("max_pos_weight", 12.0)),
            early_stopping_patience=int(raw.get("early_stopping_patience", 4)),
            num_workers=int(raw.get("num_workers", 0)),
            seed=int(raw.get("seed", 42)),
            calibrate_temperature=bool(raw.get("calibrate_temperature", False)),
            min_threshold=float(raw.get("min_threshold", 0.25)),
            max_threshold=float(raw.get("max_threshold", 0.68)),
        )


@dataclass(frozen=True, slots=True)
class DistillSectionConfig:
    """Cấu hình Teacher–Student Knowledge Distillation cho v0.5.0."""

    enabled: bool = False
    teacher_model: str = "FacebookAI/xlm-roberta-base"
    teacher_max_length: int = 384
    teacher_epochs: int = 4
    teacher_batch_size: int = 16
    teacher_grad_accum: int = 2
    teacher_lr: float = 2e-5
    teacher_weight_decay: float = 0.01
    alpha: float = 0.25
    temperature: float = 1.5
    scale_by_temp_sq: bool = False
    logits_filename: str = "teacher_logits.npz"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DistillSectionConfig":
        alpha = float(raw.get("alpha", 0.6))
        temperature = float(raw.get("temperature", 2.0))
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"distill.alpha phải nằm trong [0.0, 1.0] (nhận {alpha}).")
        if temperature <= 0.0:
            raise ValueError(f"distill.temperature phải > 0.0 (nhận {temperature}).")
        return cls(
            enabled=bool(raw.get("enabled", False)),
            teacher_model=str(raw.get("teacher_model", "FacebookAI/xlm-roberta-base")),
            teacher_max_length=int(raw.get("teacher_max_length", 384)),
            teacher_epochs=int(raw.get("teacher_epochs", 4)),
            teacher_batch_size=int(raw.get("teacher_batch_size", 16)),
            teacher_grad_accum=max(1, int(raw.get("teacher_grad_accum", 2))),
            teacher_lr=float(raw.get("teacher_lr", 2e-5)),
            teacher_weight_decay=float(raw.get("teacher_weight_decay", 0.01)),
            alpha=alpha,
            temperature=temperature,
            scale_by_temp_sq=bool(raw.get("scale_by_temp_sq", False)),
            logits_filename=str(raw.get("logits_filename", "teacher_logits.npz")),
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
    distill: DistillSectionConfig = DistillSectionConfig()

    @classmethod
    def from_yaml(cls, path: Path) -> "PipelineConfig":
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"File cấu hình YAML không hợp lệ: {path}")
        return cls(
            version=str(raw.get("version", "0.2.0")),
            taxonomy_path=Path(str(raw["taxonomy_path"])),
            processed_dir=Path(str(raw["processed_dir"])),
            data=DataSectionConfig.from_dict(raw["data"]),
            tokenizer=TokenizerConfig.from_dict(raw.get("tokenizer", {})),
            model=ModelSectionConfig.from_dict(raw.get("model", {})),
            train=TrainSectionConfig.from_dict(raw.get("train", {})),
            distill=DistillSectionConfig.from_dict(raw.get("distill", {})),
        )
