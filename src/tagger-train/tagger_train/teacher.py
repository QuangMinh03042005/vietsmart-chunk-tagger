"""Stage 1 Knowledge Distillation: Fine-tune Pretrained Teacher và xuất soft logits cache."""

import gc
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, LRScheduler, SequentialLR
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from tagger_infer.artifact import resolve_device
from tagger_infer.schemas import Taxonomy
from tagger_infer.text import format_chunk_input
from tagger_train.config import PipelineConfig
from tagger_train.data.records import LabeledChunk, read_jsonl
from tagger_train.data.split import prepare_dataset
from tagger_train.losses import AsymmetricLoss
from tagger_train.metrics import evaluate_predictions, tune_thresholds

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TeacherBatch:
    """Batch tensor đã tokenize cho Pretrained Hugging Face Encoder."""

    input_ids: Tensor
    attention_mask: Tensor
    targets: Tensor


class _TeacherDataset(Dataset[tuple[str, list[float]]]):
    def __init__(self, records: Sequence[LabeledChunk], taxonomy: Taxonomy) -> None:
        self._items: list[tuple[str, list[float]]] = [
            (
                format_chunk_input(rec.text, title=rec.title, section_path=rec.section_path),
                taxonomy.encode_multi_hot(rec.labels),
            )
            for rec in records
        ]

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> tuple[str, list[float]]:
        return self._items[index]


def _build_teacher_collate(
    hf_tokenizer: Any,
    *,
    max_length: int,
) -> Callable[[list[tuple[str, list[float]]]], TeacherBatch]:
    def collate(batch: list[tuple[str, list[float]]]) -> TeacherBatch:
        texts = [item[0] for item in batch]
        targets = [item[1] for item in batch]
        encoded: Any = hf_tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return TeacherBatch(
            input_ids=encoded["input_ids"].to(dtype=torch.long),
            attention_mask=encoded["attention_mask"].to(dtype=torch.long),
            targets=torch.tensor(targets, dtype=torch.float32),
        )

    return collate


class PretrainedTeacherClassifier(nn.Module):
    """Mạng Teacher dựa trên AutoModel (XLM-R / PhoBERT) + Masked Mean Pooling."""

    def __init__(
        self,
        model_name_or_path: str,
        *,
        num_labels: int,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.encoder: Any = AutoModel.from_pretrained(model_name_or_path)
        hidden_size = int(self.encoder.config.hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        outputs: Any = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden: Tensor = outputs.last_hidden_state
        mask_f = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        pooled = (last_hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return self.classifier(self.dropout(self.layer_norm(pooled)))


def _build_step_scheduler(optimizer: torch.optim.Optimizer, total_steps: int) -> LRScheduler:
    warmup_steps = max(1, round(total_steps * 0.10))
    if total_steps > warmup_steps:
        warmup = LinearLR(optimizer, start_factor=0.10, total_iters=warmup_steps)
        cosine = CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps))
        return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])
    return CosineAnnealingLR(optimizer, T_max=max(1, total_steps))


def _infer_teacher_loader(
    model: PretrainedTeacherClassifier,
    loader: DataLoader[TeacherBatch],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, NDArray[np.float64], NDArray[np.float32]]:
    """Trả về (avg_loss, targets_float64, raw_logits_float32) trên toàn bộ DataLoader."""
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_targets: list[NDArray[np.float64]] = []
    all_logits: list[NDArray[np.float32]] = []
    use_amp = device.type == "cuda"

    with torch.inference_mode():
        for batch in loader:
            ids = batch.input_ids.to(device)
            mask = batch.attention_mask.to(device)
            y = batch.targets.to(device)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(ids, mask)
                loss = criterion(logits, y)
            bs = ids.size(0)
            total_loss += float(loss.item()) * bs
            total_items += bs
            all_targets.append(y.cpu().numpy().astype(np.float64))
            all_logits.append(logits.float().cpu().numpy().astype(np.float32))

    avg_loss = total_loss / max(1, total_items)
    return avg_loss, np.vstack(all_targets), np.vstack(all_logits)


def _evaluate_teacher_on_gold(
    model: PretrainedTeacherClassifier,
    hf_tokenizer: Any,
    taxonomy: Taxonomy,
    thresholds: dict[str, float],
    gold_jsonl: Path,
    *,
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Chấm điểm chỉ đọc (read-only) của Teacher trên bộ Gold JSONL để đối sánh với Student."""
    valid_ids = set(taxonomy.label_ids)
    gold_records: list[LabeledChunk] = []
    for idx, line in enumerate(gold_jsonl.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        raw = json.loads(line)
        labels = tuple(str(x) for x in raw.get("labels", []) if str(x) in valid_ids)
        if not labels:
            continue
        gold_records.append(
            LabeledChunk(
                chunk_id=str(raw.get("chunk_id", f"gold_{idx}")),
                document_id=str(raw.get("document_id", f"gold_doc_{idx}")),
                title=str(raw.get("title", "")),
                section_path=str(raw.get("section_path", "")),
                text=str(raw["text"]),
                labels=labels,
                source="gold_eval",
            )
        )

    collate = _build_teacher_collate(hf_tokenizer, max_length=max_length)
    loader: DataLoader[TeacherBatch] = DataLoader(
        _TeacherDataset(gold_records, taxonomy),  # type: ignore[arg-type]
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,  # type: ignore[arg-type]
    )
    dummy_crit = nn.BCEWithLogitsLoss()
    _, y_true, raw_logits = _infer_teacher_loader(model, loader, dummy_crit, device)
    probs = 1.0 / (1.0 + np.exp(-np.clip(raw_logits.astype(np.float64), -50.0, 50.0)))
    metrics = evaluate_predictions(y_true, probs, thresholds, taxonomy.label_ids)
    return {
        "evaluated_gold_chunks": len(gold_records),
        "overall_metrics": metrics.summary_dict(),
        "per_label_f1": metrics.per_label_f1,
    }


def _ensure_processed_splits(
    config: PipelineConfig,
) -> tuple[list[LabeledChunk], list[LabeledChunk], list[LabeledChunk]]:
    train_path = config.processed_dir / "train.jsonl"
    val_path = config.processed_dir / "val.jsonl"
    test_path = config.processed_dir / "test.jsonl"
    if not (train_path.is_file() and val_path.is_file() and test_path.is_file()):
        logger.info("Chưa có dữ liệu tại %s, chạy prepare_dataset...", config.processed_dir)
        prepare_dataset(config)
    return read_jsonl(train_path), read_jsonl(val_path), read_jsonl(test_path)


def train_teacher_and_cache_logits(
    config: PipelineConfig,
    *,
    device_name: str = "auto",
    gold_jsonl: Path | None = None,
    save_teacher_dir: Path | None = None,
) -> dict[str, Any]:
    """Fine-tune Teacher trên train.jsonl và xuất soft logits ra teacher_logits.npz."""
    device = resolve_device(device_name)
    use_amp = device.type == "cuda"
    dcfg = config.distill

    taxonomy = Taxonomy.from_yaml(config.taxonomy_path)
    train_recs, val_recs, test_recs = _ensure_processed_splits(config)

    logger.info("Nạp Teacher tokenizer & encoder từ %s...", dcfg.teacher_model)
    hf_tokenizer: Any = AutoTokenizer.from_pretrained(dcfg.teacher_model)
    collate_fn = _build_teacher_collate(hf_tokenizer, max_length=dcfg.teacher_max_length)

    train_loader: DataLoader[TeacherBatch] = DataLoader(
        _TeacherDataset(train_recs, taxonomy),  # type: ignore[arg-type]
        batch_size=dcfg.teacher_batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,  # type: ignore[arg-type]
    )
    train_eval_loader: DataLoader[TeacherBatch] = DataLoader(
        _TeacherDataset(train_recs, taxonomy),  # type: ignore[arg-type]
        batch_size=dcfg.teacher_batch_size * 2,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,  # type: ignore[arg-type]
    )
    val_loader: DataLoader[TeacherBatch] = DataLoader(
        _TeacherDataset(val_recs, taxonomy),  # type: ignore[arg-type]
        batch_size=dcfg.teacher_batch_size * 2,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,  # type: ignore[arg-type]
    )
    test_loader: DataLoader[TeacherBatch] = DataLoader(
        _TeacherDataset(test_recs, taxonomy),  # type: ignore[arg-type]
        batch_size=dcfg.teacher_batch_size * 2,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,  # type: ignore[arg-type]
    )

    model = PretrainedTeacherClassifier(
        dcfg.teacher_model,
        num_labels=taxonomy.num_labels,
    ).to(device)
    criterion: nn.Module = AsymmetricLoss(
        gamma_neg=config.train.asl_gamma_neg,
        gamma_pos=config.train.asl_gamma_pos,
        clip=config.train.asl_clip,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=dcfg.teacher_lr,
        weight_decay=dcfg.teacher_weight_decay,
    )
    steps_per_epoch = max(
        1, (len(train_loader) + dcfg.teacher_grad_accum - 1) // dcfg.teacher_grad_accum
    )
    scheduler = _build_step_scheduler(optimizer, steps_per_epoch * max(1, dcfg.teacher_epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_state: dict[str, Tensor] = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    history: list[dict[str, float | int]] = []

    for epoch in range(1, dcfg.teacher_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        seen = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            ids = batch.input_ids.to(device)
            mask = batch.attention_mask.to(device)
            y = batch.targets.to(device)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(ids, mask)
                raw_loss = criterion(logits, y)
                scaled_loss = raw_loss / dcfg.teacher_grad_accum

            scaler.scale(scaled_loss).backward()
            bs = ids.size(0)
            running_loss += float(raw_loss.item()) * bs
            seen += bs

            if step_idx % dcfg.teacher_grad_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), config.train.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        train_loss = running_loss / max(1, seen)
        val_loss, val_true, val_logits = _infer_teacher_loader(model, val_loader, criterion, device)
        val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits.astype(np.float64), -50.0, 50.0)))
        epoch_th = tune_thresholds(val_true, val_probs, taxonomy.label_ids)
        val_metrics = evaluate_predictions(val_true, val_probs, epoch_th, taxonomy.label_ids)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_macro_f1": round(val_metrics.macro_f1, 4),
                "val_micro_f1": round(val_metrics.micro_f1, 4),
            }
        )
        logger.info(
            "[Teacher] Epoch %02d/%02d | loss=%.4f | val=%.4f | macro_f1=%.4f | micro_f1=%.4f",
            epoch,
            dcfg.teacher_epochs,
            train_loss,
            val_loss,
            val_metrics.macro_f1,
            val_metrics.micro_f1,
        )
        if val_metrics.macro_f1 > best_val_f1:
            best_val_f1 = val_metrics.macro_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    _, val_true_best, val_logits_best = _infer_teacher_loader(model, val_loader, criterion, device)
    val_probs_best = 1.0 / (1.0 + np.exp(-np.clip(val_logits_best.astype(np.float64), -50.0, 50.0)))
    tuned_th = tune_thresholds(val_true_best, val_probs_best, taxonomy.label_ids)
    calibrated_val = evaluate_predictions(
        val_true_best, val_probs_best, tuned_th, taxonomy.label_ids
    )

    _, test_true, test_logits = _infer_teacher_loader(model, test_loader, criterion, device)
    test_probs = 1.0 / (1.0 + np.exp(-np.clip(test_logits.astype(np.float64), -50.0, 50.0)))
    test_metrics = evaluate_predictions(test_true, test_probs, tuned_th, taxonomy.label_ids)

    gold_eval: dict[str, Any] | None = None
    if gold_jsonl is not None and gold_jsonl.is_file():
        gold_eval = _evaluate_teacher_on_gold(
            model,
            hf_tokenizer,
            taxonomy,
            tuned_th,
            gold_jsonl,
            max_length=dcfg.teacher_max_length,
            batch_size=dcfg.teacher_batch_size * 2,
            device=device,
        )
        logger.info(
            "[Teacher Gold Benchmark] Macro-F1=%.4f | Micro-F1=%.4f",
            gold_eval["overall_metrics"]["macro_f1"],
            gold_eval["overall_metrics"]["micro_f1"],
        )

    logger.info(
        "Đang trích xuất soft logits của Teacher cho %d chunk tập train...", len(train_recs)
    )
    _, _, train_logits = _infer_teacher_loader(model, train_eval_loader, criterion, device)
    chunk_ids = np.asarray([rec.chunk_id for rec in train_recs], dtype=np.str_)

    logits_path = config.processed_dir / dcfg.logits_filename
    logits_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(logits_path, chunk_ids=chunk_ids, logits=train_logits)

    if save_teacher_dir is not None:
        save_teacher_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_teacher_dir / "teacher_state.pt")
        hf_tokenizer.save_pretrained(str(save_teacher_dir))

    report: dict[str, Any] = {
        "teacher_model": dcfg.teacher_model,
        "device": str(device),
        "train_chunks": len(train_recs),
        "logits_cache_path": str(logits_path),
        "val_metrics": calibrated_val.summary_dict(),
        "test_metrics": test_metrics.summary_dict(),
        "test_per_label_f1": test_metrics.per_label_f1,
        "gold_evaluation": gold_eval,
        "history": history,
    }
    report_path = config.processed_dir / "teacher_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Giải phóng VRAM hoàn toàn trước khi sang Stage 2 Student Distillation
    del model, optimizer, scheduler, scaler, best_state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return report


def load_cached_teacher_logits(
    npz_path: Path,
    train_records: Sequence[LabeledChunk],
    *,
    num_labels: int,
) -> NDArray[np.float32]:
    """Đọc soft logits đã cache và đối chiếu khớp 1-1 theo chunk_id của tập train."""
    if not npz_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file cache Teacher logits: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as archive:
        cached_ids = [str(x) for x in archive["chunk_ids"].tolist()]
        cached_logits: NDArray[np.float32] = archive["logits"].astype(np.float32)

    if cached_logits.ndim != 2 or cached_logits.shape[1] != num_labels:
        raise ValueError(
            f"Kích thước teacher logits sai: {cached_logits.shape}, kỳ vọng [N, {num_labels}]."
        )

    expected_ids = [rec.chunk_id for rec in train_records]
    if cached_ids == expected_ids:
        return cached_logits

    id_to_row = {cid: idx for idx, cid in enumerate(cached_ids)}
    missing = [cid for cid in expected_ids if cid not in id_to_row]
    if missing:
        raise ValueError(
            f"Teacher logits tại {npz_path} thiếu {len(missing)} chunk_id của train.jsonl "
            f"(ví dụ: {missing[:3]}). Hãy chạy lại train-teacher."
        )
    aligned_indices = [id_to_row[cid] for cid in expected_ids]
    return cached_logits[aligned_indices]
