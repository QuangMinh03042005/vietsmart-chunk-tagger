"""Xuất model artifact sang ONNX FP32, lượng tử hóa động INT8 và đo benchmark CPU."""

import json
import logging
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from tagger_infer.artifact import ONNX_FILE, ONNX_INT8_FILE, WEIGHTS_FILE, load_artifact
from tagger_infer.onnx_backend import OnnxModelRunner
from tagger_infer.predictor import ChunkTagger
from tagger_infer.schemas import ChunkInput
from tagger_train.metrics import evaluate_predictions

logger = logging.getLogger(__name__)


def _file_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024.0 * 1024.0), 3)


def _verify_onnx_parity(
    model: torch.nn.Module,
    onnx_path: Path,
    vocab_size: int,
    pad_id: int,
    *,
    atol: float = 1e-4,
) -> float:
    """Kiểm tra sai số lớn nhất giữa raw logits PyTorch FP32 và ONNX FP32 trên nhiều kích thước."""
    runner = OnnxModelRunner(onnx_path)
    rng = np.random.default_rng(42)
    max_diff = 0.0

    # Mẫu 1: batch=1, seq=12 (mô phỏng API realtime)
    sample_1 = rng.integers(low=1, high=max(2, vocab_size), size=(1, 12), dtype=np.int64)
    # Mẫu 2: batch=4, seq=64 có padding đuôi (mô phỏng batch indexing)
    sample_2 = rng.integers(low=1, high=max(2, vocab_size), size=(4, 64), dtype=np.int64)
    sample_2[0, 20:] = pad_id
    sample_2[1, 45:] = pad_id
    sample_2[2, 5:] = pad_id

    for sample in (sample_1, sample_2):
        with torch.inference_mode():
            pt_logits = model(torch.from_numpy(sample)).cpu().numpy()
        ort_logits = np.asarray(runner.predict_logits(sample.tolist()), dtype=np.float32)
        diff = float(np.max(np.abs(pt_logits - ort_logits)))
        max_diff = max(max_diff, diff)

    if max_diff > atol:
        raise ValueError(
            f"Sai số giữa PyTorch và ONNX vượt ngưỡng ({max_diff:.6f} > {atol:.6f}). "
            f"Kiểm tra lại đồ thị tại {onnx_path}."
        )
    return round(max_diff, 7)


def export_artifact_to_onnx(
    artifact_dir: Path,
    *,
    quantize_int8: bool = True,
    opset: int = 17,
    verify: bool = True,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Xuất model.pt trong artifact sang model.onnx (FP32) và model.int8.onnx (Dynamic INT8)."""
    bundle = load_artifact(artifact_dir, device="cpu", backend="torch")
    if bundle.model is None:
        raise RuntimeError(f"Không thể nạp model PyTorch từ {artifact_dir}.")
    model = bundle.model
    model.eval()

    vocab_size = bundle.vocab.size
    pad_id = int(bundle.model_config.get("pad_id", 0))
    dummy_ids = torch.randint(
        low=1,
        high=max(2, vocab_size),
        size=(2, 32),
        dtype=torch.long,
    )
    dummy_ids[1, 20:] = pad_id

    onnx_path = artifact_dir / ONNX_FILE
    logger.info("Đang xuất %s sang %s (opset=%d)...", bundle.metadata.arch, onnx_path, opset)
    torch.onnx.export(
        model,
        (dummy_ids,),
        str(onnx_path),
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )

    max_abs_diff: float | None = None
    if verify:
        max_abs_diff = _verify_onnx_parity(model, onnx_path, vocab_size, pad_id, atol=atol)
        logger.info("Kiểm chứng parity PyTorch vs ONNX FP32 đạt max_abs_diff=%.7f", max_abs_diff)

    pt_path = artifact_dir / WEIGHTS_FILE
    pt_size = _file_size_mb(pt_path)
    onnx_size = _file_size_mb(onnx_path)
    report: dict[str, Any] = {
        "artifact_dir": str(artifact_dir),
        "model_version": bundle.metadata.model_version,
        "arch": bundle.metadata.arch,
        "opset": opset,
        "pt_path": str(pt_path),
        "pt_size_mb": pt_size,
        "onnx_path": str(onnx_path),
        "onnx_size_mb": onnx_size,
        "max_abs_diff_fp32": max_abs_diff,
    }

    if quantize_int8:
        int8_path = artifact_dir / ONNX_INT8_FILE
        logger.info("Đang lượng tử hóa động INT8 (MatMul, Gemm) -> %s", int8_path)
        quantize_dynamic(
            model_input=str(onnx_path),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        int8_size = _file_size_mb(int8_path)
        report["int8_path"] = str(int8_path)
        report["int8_size_mb"] = int8_size
        report["compression_ratio_vs_pt"] = round(pt_size / max(1e-6, int8_size), 2)

    return report


def _load_gold_rows(gold_jsonl: Path) -> tuple[list[ChunkInput], list[list[str]]]:
    if not gold_jsonl.is_file():
        raise FileNotFoundError(f"Không tìm thấy file Gold JSONL: {gold_jsonl}")
    inputs: list[ChunkInput] = []
    labels_list: list[list[str]] = []
    for line in gold_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        inputs.append(
            ChunkInput(
                chunk_id=str(row["chunk_id"]),
                title=str(row.get("title", "")),
                section_path=str(row.get("section_path", "")),
                text=str(row["text"]),
            )
        )
        labels_list.append([str(x) for x in row.get("labels", [])])
    return inputs, labels_list


def _available_backends(artifact_dir: Path) -> list[str]:
    backends = ["torch"]
    if (artifact_dir / ONNX_FILE).is_file():
        backends.append("onnx")
    if (artifact_dir / ONNX_INT8_FILE).is_file():
        backends.append("onnx-int8")
    return backends


def benchmark_artifact(
    artifact_dir: Path,
    gold_jsonl: Path,
    *,
    batch_sizes: tuple[int, ...] = (1, 16, 64),
    warmup: int = 3,
    repeats: int = 5,
    num_threads: int | None = None,
    output_report: Path | None = None,
) -> dict[str, Any]:
    """Đo độ trễ CPU, throughput, dung lượng và độ chính xác Gold F1 giữa các backend."""
    inputs, raw_labels = _load_gold_rows(gold_jsonl)
    backends = _available_backends(artifact_dir)
    results: dict[str, Any] = {}

    file_sizes = {
        "torch": _file_size_mb(artifact_dir / WEIGHTS_FILE),
    }
    if (artifact_dir / ONNX_FILE).is_file():
        file_sizes["onnx"] = _file_size_mb(artifact_dir / ONNX_FILE)
    if (artifact_dir / ONNX_INT8_FILE).is_file():
        file_sizes["onnx-int8"] = _file_size_mb(artifact_dir / ONNX_INT8_FILE)

    for backend in backends:
        logger.info("Đang benchmark backend=%s trên %d chunk Gold...", backend, len(inputs))
        tagger = ChunkTagger.from_artifact(
            artifact_dir,
            device="cpu",
            backend=backend,
            num_threads=num_threads,
        )
        taxonomy = tagger.taxonomy
        valid_ids = set(taxonomy.label_ids)

        # Warmup trước khi đo thời gian và đánh giá chất lượng
        for _ in range(max(0, warmup)):
            tagger.predict_batch(inputs[: min(16, len(inputs))], batch_size=16)

        preds = tagger.predict_batch(inputs, batch_size=64)
        y_true = np.asarray(
            [taxonomy.encode_multi_hot([x for x in lbls if x in valid_ids]) for lbls in raw_labels],
            dtype=np.float64,
        )
        y_prob = np.asarray(
            [
                [{s.label_id: s.probability for s in p.scores}[lid] for lid in taxonomy.label_ids]
                for p in preds
            ],
            dtype=np.float64,
        )
        metrics = evaluate_predictions(y_true, y_prob, tagger.thresholds, taxonomy.label_ids)

        latency_by_bs: dict[str, dict[str, float]] = {}
        for bs in batch_sizes:
            per_chunk_runs: list[float] = []
            for _ in range(max(1, repeats)):
                t0 = time.perf_counter()
                tagger.predict_batch(inputs, batch_size=bs)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                per_chunk_runs.append(elapsed_ms / max(1, len(inputs)))
            avg_ms = statistics.fmean(per_chunk_runs)
            p50_ms = statistics.median(per_chunk_runs)
            latency_by_bs[str(bs)] = {
                "avg_ms_per_chunk": round(avg_ms, 3),
                "p50_ms_per_chunk": round(p50_ms, 3),
                "chunks_per_sec": round(1000.0 / max(1e-6, avg_ms), 1),
            }

        results[backend] = {
            "model_size_mb": file_sizes[backend],
            "metrics": metrics.summary_dict(),
            "latency_by_batch_size": latency_by_bs,
        }

    # Tính tốc độ tăng và chênh lệch Macro-F1 so với PyTorch FP32
    base_macro = float(results["torch"]["metrics"]["macro_f1"])
    base_lat = results["torch"]["latency_by_batch_size"]
    for info in results.values():
        info["delta_macro_f1_vs_torch"] = round(
            float(info["metrics"]["macro_f1"]) - base_macro,
            4,
        )
        info["speedup_vs_torch"] = {
            bs: round(base_lat[bs]["avg_ms_per_chunk"] / max(1e-6, vals["avg_ms_per_chunk"]), 2)
            for bs, vals in info["latency_by_batch_size"].items()
        }

    report: dict[str, Any] = {
        "artifact_dir": str(artifact_dir),
        "gold_path": str(gold_jsonl),
        "num_chunks": len(inputs),
        "num_threads": num_threads,
        "warmup": warmup,
        "repeats": repeats,
        "backends": results,
    }
    if output_report is not None:
        output_report.parent.mkdir(parents=True, exist_ok=True)
        output_report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return report
