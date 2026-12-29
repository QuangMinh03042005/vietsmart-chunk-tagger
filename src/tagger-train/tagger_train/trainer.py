"""Vòng lặp huấn luyện PyTorch chuẩn (BCE/ASL, Warmup+Cosine) và xuất Artifact Bundle."""

import copy
import json
import logging
import random
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, LRScheduler, SequentialLR
from torch.utils.data import DataLoader

from tagger_infer.artifact import resolve_device, save_artifact
from tagger_infer.models.registry import build_model
from tagger_infer.schemas import ArtifactMetadata, Taxonomy
from tagger_infer.text import format_chunk_input
from tagger_infer.tokenizer import build_tokenizer
from tagger_train.calibration import (
    CalibrationReport,
    fit_temperature_scaling,
    save_calibration,
    sigmoid_np,
)
from tagger_train.config import PipelineConfig
from tagger_train.data.records import LabeledChunk, read_jsonl
from tagger_train.data.split import prepare_dataset
from tagger_train.dataset import BatchTensors, ChunkMultiLabelDataset, build_collate_fn
from tagger_train.losses import AsymmetricLoss, MultiLabelDistillationLoss
from tagger_train.metrics import EvalMetrics, evaluate_predictions, tune_thresholds
from tagger_train.onnx_export import export_artifact_to_onnx
from tagger_train.teacher import load_cached_teacher_logits, train_teacher_and_cache_logits

logger = logging.getLogger(__name__)


def set_global_seed(seed: int) -> None:
    """Cố định seed toàn cục để đảm bảo khả năng tái lập giữa các lần chạy."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _detect_git_sha() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=3,
        )
        return res.stdout.strip() or "uncommitted"
    except Exception:
        return "uncommitted"


def compute_pos_weight(
    records: list[LabeledChunk],
    taxonomy: Taxonomy,
    *,
    max_pos_weight: float,
) -> Tensor:
    """Tính trọng số mẫu dương (neg / pos) có cắt trần để bù mất cân bằng nhãn."""
    total = len(records)
    counts = np.zeros(taxonomy.num_labels, dtype=np.float64)
    idx_map = taxonomy.index_map()
    for rec in records:
        for lid in rec.labels:
            if lid in idx_map:
                counts[idx_map[lid]] += 1.0

    pos = np.maximum(counts, 1.0)
    neg = np.maximum(total - counts, 1.0)
    weights = np.clip(neg / pos, 1.0, max_pos_weight)
    return torch.tensor(weights, dtype=torch.float32)


def _build_criterion(
    config: PipelineConfig,
    train_recs: list[LabeledChunk],
    taxonomy: Taxonomy,
    device: torch.device,
) -> nn.Module:
    if config.train.loss == "asl":
        return AsymmetricLoss(
            gamma_neg=config.train.asl_gamma_neg,
            gamma_pos=config.train.asl_gamma_pos,
            clip=config.train.asl_clip,
        )
    pos_weight = compute_pos_weight(
        train_recs,
        taxonomy,
        max_pos_weight=config.train.max_pos_weight,
    ).to(device)
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    epochs: int,
    warmup_epochs: int,
) -> LRScheduler:
    if 0 < warmup_epochs < epochs:
        warmup = LinearLR(optimizer, start_factor=0.25, total_iters=warmup_epochs)
        cosine = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs))
        return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
    return CosineAnnealingLR(optimizer, T_max=max(1, epochs))


def _predict_loader(
    model: nn.Module,
    loader: DataLoader[BatchTensors],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Trả về (avg_loss, targets_float64, raw_logits_float64) trên DataLoader."""
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_targets: list[NDArray[np.float64]] = []
    all_logits: list[NDArray[np.float64]] = []

    with torch.inference_mode():
        for batch in loader:
            x = batch.input_ids.to(device)
            y = batch.targets.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            bs = x.size(0)
            total_loss += float(loss.item()) * bs
            total_items += bs
            all_targets.append(y.cpu().numpy().astype(np.float64))
            all_logits.append(logits.float().cpu().numpy().astype(np.float64))

    avg_loss = total_loss / max(1, total_items)
    return avg_loss, np.vstack(all_targets), np.vstack(all_logits)


def _ensure_splits_exist(config: PipelineConfig) -> tuple[list[LabeledChunk], ...]:
    train_path = config.processed_dir / "train.jsonl"
    val_path = config.processed_dir / "val.jsonl"
    test_path = config.processed_dir / "test.jsonl"
    if not (train_path.is_file() and val_path.is_file() and test_path.is_file()):
        logger.info(
            "Chưa có dữ liệu đã xử lý tại %s, tự động chạy prepare_dataset...",
            config.processed_dir,
        )
        prepare_dataset(config)
    return read_jsonl(train_path), read_jsonl(val_path), read_jsonl(test_path)


def run_training(
    config: PipelineConfig,
    *,
    output_dir: Path,
    device_name: str = "auto",
    gold_jsonl: Path | None = None,
    force_distill: bool = False,
    teacher_logits_path: Path | None = None,
) -> dict[str, Any]:
    """Chạy toàn bộ chu trình huấn luyện PyTorch (chuẩn hoặc KD) -> tune ngưỡng -> xuất artifact."""
    set_global_seed(config.train.seed)
    device = resolve_device(device_name)
    use_amp = device.type == "cuda"
    use_kd = config.distill.enabled or force_distill

    taxonomy = Taxonomy.from_yaml(config.taxonomy_path)
    train_recs, val_recs, test_recs = _ensure_splits_exist(config)

    teacher_logits: NDArray[np.float32] | None = None
    teacher_report: dict[str, Any] | None = None
    resolved_logits_path: Path | None = None
    if use_kd:
        resolved_logits_path = teacher_logits_path or (
            config.processed_dir / config.distill.logits_filename
        )
        report_path = resolved_logits_path.parent / "teacher_report.json"
        if not resolved_logits_path.is_file():
            logger.info(
                "Chưa có cache Teacher logits tại %s, chạy Stage 1 Teacher...",
                resolved_logits_path,
            )
            teacher_report = train_teacher_and_cache_logits(
                config,
                device_name=device_name,
                gold_jsonl=gold_jsonl,
            )
            resolved_logits_path = config.processed_dir / config.distill.logits_filename
        elif report_path.is_file():
            teacher_report = json.loads(report_path.read_text(encoding="utf-8"))
        teacher_logits = load_cached_teacher_logits(
            resolved_logits_path,
            train_recs,
            num_labels=taxonomy.num_labels,
        )

    train_texts = [
        format_chunk_input(r.text, title=r.title, section_path=r.section_path) for r in train_recs
    ]
    vocab = build_tokenizer(train_texts, config.tokenizer)

    collate_fn = build_collate_fn(vocab, min_len=config.model.min_seq_len())
    train_loader: DataLoader[BatchTensors] = DataLoader(
        ChunkMultiLabelDataset(train_recs, taxonomy, teacher_logits=teacher_logits),  # type: ignore[arg-type]
        batch_size=config.train.batch_size,
        shuffle=True,
        num_workers=config.train.num_workers,
        collate_fn=collate_fn,  # type: ignore[arg-type]
    )
    val_loader: DataLoader[BatchTensors] = DataLoader(
        ChunkMultiLabelDataset(val_recs, taxonomy),  # type: ignore[arg-type]
        batch_size=config.train.batch_size,
        shuffle=False,
        num_workers=config.train.num_workers,
        collate_fn=collate_fn,  # type: ignore[arg-type]
    )
    test_loader: DataLoader[BatchTensors] = DataLoader(
        ChunkMultiLabelDataset(test_recs, taxonomy),  # type: ignore[arg-type]
        batch_size=config.train.batch_size,
        shuffle=False,
        num_workers=config.train.num_workers,
        collate_fn=collate_fn,  # type: ignore[arg-type]
    )

    model_cfg_dict = config.model.to_model_dict(
        vocab_size=vocab.size,
        num_labels=taxonomy.num_labels,
    )
    model = build_model(model_cfg_dict).to(device)
    criterion = _build_criterion(config, train_recs, taxonomy, device)
    kd_criterion = (
        MultiLabelDistillationLoss(
            criterion,
            alpha=config.distill.alpha,
            temperature=config.distill.temperature,
            scale_by_temp_sq=config.distill.scale_by_temp_sq,
        )
        if use_kd
        else None
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.lr,
        weight_decay=config.train.weight_decay,
    )
    scheduler = _build_scheduler(
        optimizer,
        epochs=config.train.epochs,
        warmup_epochs=config.train.warmup_epochs,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    default_thresholds = dict.fromkeys(taxonomy.label_ids, 0.5)
    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    patience_left = config.train.early_stopping_patience
    history: list[dict[str, float | int]] = []

    for epoch in range(1, config.train.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for batch in train_loader:
            x = batch.input_ids.to(device)
            y = batch.targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                if kd_criterion is not None and batch.teacher_logits is not None:
                    loss = kd_criterion(logits, y, batch.teacher_logits.to(device))
                else:
                    loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config.train.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            bs = x.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs

        scheduler.step()
        train_loss = running_loss / max(1, seen)
        val_loss, val_true, val_logits = _predict_loader(model, val_loader, criterion, device)
        val_prob = sigmoid_np(val_logits)
        # Dùng mAP + F1 sau tune có biên trên val để chọn epoch tốt nhất công bằng cho BCE & ASL
        epoch_th = tune_thresholds(
            val_true,
            val_prob,
            taxonomy.label_ids,
            min_threshold=config.train.min_threshold,
            max_threshold=config.train.max_threshold,
        )
        val_metrics: EvalMetrics = evaluate_predictions(
            val_true,
            val_prob,
            epoch_th if config.train.loss == "asl" else default_thresholds,
            taxonomy.label_ids,
        )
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
            "Epoch %02d/%02d | train_loss=%.4f | val_loss=%.4f | macro_f1=%.4f | micro_f1=%.4f",
            epoch,
            config.train.epochs,
            train_loss,
            val_loss,
            val_metrics.macro_f1,
            val_metrics.micro_f1,
        )

        if val_metrics.macro_f1 > best_val_f1:
            best_val_f1 = val_metrics.macro_f1
            best_state = copy.deepcopy(model.state_dict())
            patience_left = config.train.early_stopping_patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                logger.info("Early stopping kích hoạt tại epoch %d.", epoch)
                break

    model.load_state_dict(best_state)
    _, val_true_best, val_logits_best = _predict_loader(model, val_loader, criterion, device)
    cal_report: CalibrationReport | None = None
    cal_temp = 1.0
    if config.train.calibrate_temperature:
        cal_report = fit_temperature_scaling(val_logits_best, val_true_best)
        cal_temp = cal_report.temperature
        logger.info(
            "Calibration T=%.3f | ECE %.4f -> %.4f | Brier %.4f -> %.4f",
            cal_report.temperature,
            cal_report.ece_before,
            cal_report.ece_after,
            cal_report.brier_before,
            cal_report.brier_after,
        )

    val_prob_best = sigmoid_np(val_logits_best / cal_temp)
    tuned_thresholds = tune_thresholds(
        val_true_best,
        val_prob_best,
        taxonomy.label_ids,
        min_threshold=config.train.min_threshold,
        max_threshold=config.train.max_threshold,
    )
    calibrated_val = evaluate_predictions(
        val_true_best,
        val_prob_best,
        tuned_thresholds,
        taxonomy.label_ids,
    )

    _, test_true, test_logits = _predict_loader(model, test_loader, criterion, device)
    test_prob = sigmoid_np(test_logits / cal_temp)
    test_metrics = evaluate_predictions(
        test_true,
        test_prob,
        tuned_thresholds,
        taxonomy.label_ids,
    )

    dataset_summary: dict[str, Any] = {
        "train_chunks": len(train_recs),
        "val_chunks": len(val_recs),
        "test_chunks": len(test_recs),
        "vocab_size": vocab.size,
        "tokenizer_kind": vocab.kind,
        "loss": f"{config.train.loss}+kd" if use_kd else config.train.loss,
    }
    if use_kd:
        dataset_summary["distillation"] = {
            "teacher_model": config.distill.teacher_model,
            "alpha": config.distill.alpha,
            "temperature": config.distill.temperature,
        }

    metadata = ArtifactMetadata(
        model_version=config.version,
        arch=config.model.arch,
        trained_at=datetime.now(UTC).isoformat(),
        git_sha=_detect_git_sha(),
        dataset_summary=dataset_summary,
        val_metrics=calibrated_val.summary_dict(),
        test_metrics=test_metrics.summary_dict(),
    )

    save_artifact(
        output_dir,
        model=model,
        model_config=model_cfg_dict,
        vocab=vocab,
        taxonomy=taxonomy,
        thresholds=tuned_thresholds,
        metadata=metadata,
    )
    if cal_report is not None:
        save_calibration(output_dir, cal_report)
    if teacher_report is not None:
        (output_dir / "teacher_report.json").write_text(
            json.dumps(teacher_report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if resolved_logits_path is not None and resolved_logits_path.is_file():
        dst_logits = output_dir / config.distill.logits_filename
        if resolved_logits_path.resolve() != dst_logits.resolve():
            shutil.copy2(resolved_logits_path, dst_logits)
    report: dict[str, Any] = {
        "artifact_dir": str(output_dir),
        "device": str(device),
        "arch": config.model.arch,
        "tokenizer_kind": vocab.kind,
        "vocab_size": vocab.size,
        "loss": f"{config.train.loss}+kd" if use_kd else config.train.loss,
        "distillation": (
            {
                "enabled": True,
                "teacher_model": config.distill.teacher_model,
                "alpha": config.distill.alpha,
                "temperature": config.distill.temperature,
                "teacher_val_metrics": teacher_report.get("val_metrics")
                if teacher_report
                else None,
                "teacher_test_metrics": teacher_report.get("test_metrics")
                if teacher_report
                else None,
                "teacher_gold_evaluation": teacher_report.get("gold_evaluation")
                if teacher_report
                else None,
            }
            if use_kd
            else {"enabled": False}
        ),
        "val_metrics": calibrated_val.summary_dict(),
        "test_metrics": test_metrics.summary_dict(),
        "test_per_label_f1": test_metrics.per_label_f1,
        "thresholds": tuned_thresholds,
        "calibration": cal_report.to_dict() if cal_report is not None else None,
        "history": history,
    }
    (output_dir / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def run_distillation_pipeline(
    config: PipelineConfig,
    *,
    output_dir: Path,
    device_name: str = "auto",
    gold_jsonl: Path | None = None,
    export_onnx: bool = True,
    retrain_teacher: bool = False,
    teacher_logits_path: Path | None = None,
) -> dict[str, Any]:
    """Điều phối trọn gói Stage 1 (Teacher) -> Stage 2 (Student KD) -> ONNX FP32 & INT8."""
    logits_path = teacher_logits_path or (config.processed_dir / config.distill.logits_filename)
    if retrain_teacher or not logits_path.is_file():
        train_teacher_and_cache_logits(
            config,
            device_name=device_name,
            gold_jsonl=gold_jsonl,
        )
        logits_path = config.processed_dir / config.distill.logits_filename
    train_report = run_training(
        config,
        output_dir=output_dir,
        device_name=device_name,
        gold_jsonl=gold_jsonl,
        force_distill=True,
        teacher_logits_path=logits_path,
    )
    if export_onnx:
        onnx_report = export_artifact_to_onnx(output_dir, quantize_int8=True)
        train_report["onnx_export"] = onnx_report
        (output_dir / "training_report.json").write_text(
            json.dumps(train_report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return train_report
