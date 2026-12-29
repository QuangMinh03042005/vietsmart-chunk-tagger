"""CLI điều phối pipeline chuẩn bị dữ liệu, huấn luyện PyTorch và đánh giá trên rag.db."""

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from tagger_train.active_learning import select_uncertain_chunks
from tagger_train.config import PipelineConfig
from tagger_train.data.split import prepare_dataset
from tagger_train.onnx_export import benchmark_artifact, export_artifact_to_onnx
from tagger_train.rag_eval import (
    compare_artifacts_on_gold,
    evaluate_on_gold_jsonl,
    evaluate_on_rag_db,
    export_rag_sample_for_labeling,
)
from tagger_train.release import package_release_bundle
from tagger_train.teacher import train_teacher_and_cache_logits
from tagger_train.trainer import run_distillation_pipeline, run_training


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tagger-train",
        description="Công cụ huấn luyện và đánh giá model đa nhãn vietsmart-chunk-tagger.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare-data", help="Thu thập dữ liệu, ánh xạ nhãn và chia tập")
    p_prep.add_argument("--config", type=Path, required=True, help="Đường dẫn YAML config")

    p_train = sub.add_parser("train", help="Huấn luyện model PyTorch và xuất artifact bundle")
    p_train.add_argument("--config", type=Path, required=True, help="Đường dẫn YAML config")
    p_train.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Thư mục xuất artifact (VD: artifacts/v0.1.0)",
    )
    p_train.add_argument("--device", default="auto", help="Thiết bị: auto | cpu | cuda")

    p_eval = sub.add_parser(
        "eval-rag", help="Đánh giá model đã train trên rag.db của vietsmart-rag"
    )
    p_eval.add_argument("--artifact", type=Path, required=True, help="Thư mục artifact")
    p_eval.add_argument("--rag-db", type=Path, required=True, help="Đường dẫn tới rag.db")
    p_eval.add_argument(
        "--output-report",
        type=Path,
        default=Path("reports/rag_eval_report.json"),
        help="File JSON lưu báo cáo đánh giá",
    )
    p_eval.add_argument("--gold", type=Path, default=None, help="File JSONL nhãn chuẩn (tuỳ chọn)")
    p_eval.add_argument("--limit", type=int, default=None, help="Giới hạn số chunk đọc thử")
    p_eval.add_argument("--batch-size", type=int, default=128, help="Batch size khi suy luận")
    p_eval.add_argument("--device", default="auto", help="Thiết bị: auto | cpu | cuda")

    p_gold = sub.add_parser(
        "eval-gold",
        help="Chấm điểm model trực tiếp trên bộ Gold Eval tự chứa (eval/rag_gold_v1.jsonl)",
    )
    p_gold.add_argument("--artifact", type=Path, required=True, help="Thư mục artifact")
    p_gold.add_argument(
        "--gold",
        type=Path,
        default=Path("eval/rag_gold_v1.jsonl"),
        help="Đường dẫn file Gold JSONL",
    )
    p_gold.add_argument(
        "--output-report",
        type=Path,
        default=None,
        help="File JSON lưu báo cáo (tuỳ chọn)",
    )
    p_gold.add_argument("--batch-size", type=int, default=64, help="Batch size khi suy luận")
    p_gold.add_argument("--device", default="auto", help="Thiết bị: auto | cpu | cuda")

    p_cmp = sub.add_parser(
        "compare-gold",
        help="So sánh trực diện nhiều phiên bản artifact trên cùng bộ Gold Eval",
    )
    p_cmp.add_argument(
        "--artifacts",
        type=Path,
        nargs="+",
        required=True,
        help="Danh sách các thư mục artifact (VD: artifacts/v0.1.0 artifacts/v0.2.0)",
    )
    p_cmp.add_argument(
        "--gold",
        type=Path,
        default=Path("eval/rag_gold_v1.jsonl"),
        help="Đường dẫn file Gold JSONL",
    )
    p_cmp.add_argument(
        "--output-report",
        type=Path,
        default=None,
        help="File JSON lưu bảng so sánh (tuỳ chọn)",
    )
    p_cmp.add_argument("--device", default="auto", help="Thiết bị: auto | cpu | cuda")

    p_sample = sub.add_parser(
        "export-rag-sample",
        help="Xuất mẫu chunk từ rag.db ra JSONL để hỗ trợ gán nhãn tay làm tập Gold",
    )
    p_sample.add_argument("--rag-db", type=Path, required=True, help="Đường dẫn tới rag.db")
    p_sample.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/rag_gold_template.jsonl"),
        help="File JSONL đầu ra",
    )
    p_sample.add_argument("--n-samples", type=int, default=120, help="Số lượng mẫu xuất")

    p_exp = sub.add_parser(
        "export-onnx",
        help="Xuất model.pt trong artifact sang ONNX FP32 và Dynamic INT8",
    )
    p_exp.add_argument("--artifact", type=Path, required=True, help="Thư mục artifact")
    p_exp.add_argument(
        "--no-int8",
        action="store_true",
        help="Chỉ xuất model.onnx (FP32), bỏ qua lượng tử hóa INT8",
    )
    p_exp.add_argument("--opset", type=int, default=17, help="Phiên bản ONNX opset")
    p_exp.add_argument(
        "--no-verify",
        action="store_true",
        help="Bỏ qua bước kiểm chứng sai số PyTorch vs ONNX FP32",
    )

    p_bmk = sub.add_parser(
        "benchmark",
        help="Đo tốc độ CPU, dung lượng và F1 giữa PyTorch FP32, ONNX FP32 và ONNX INT8",
    )
    p_bmk.add_argument("--artifact", type=Path, required=True, help="Thư mục artifact")
    p_bmk.add_argument(
        "--gold",
        type=Path,
        default=Path("eval/rag_gold_v1.jsonl"),
        help="Đường dẫn file Gold JSONL",
    )
    p_bmk.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 16, 64],
        help="Danh sách batch size cần đo (mặc định: 1 16 64)",
    )
    p_bmk.add_argument("--warmup", type=int, default=3, help="Số lượt chạy warmup")
    p_bmk.add_argument("--repeats", type=int, default=5, help="Số lượt lặp đo latency")
    p_bmk.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Số luồng CPU intra-op cho ONNX Runtime (tuỳ chọn)",
    )
    p_bmk.add_argument(
        "--output-report",
        type=Path,
        default=None,
        help="File JSON lưu báo cáo benchmark (tuỳ chọn)",
    )

    p_tchr = sub.add_parser(
        "train-teacher",
        help="Stage 1 KD: Fine-tune Pretrained Teacher và xuất soft logits cache",
    )
    p_tchr.add_argument("--config", type=Path, required=True, help="Đường dẫn YAML config")
    p_tchr.add_argument(
        "--gold",
        type=Path,
        default=None,
        help="File Gold JSONL chỉ đọc để chấm điểm đối sánh Teacher (tuỳ chọn)",
    )
    p_tchr.add_argument(
        "--save-teacher-dir",
        type=Path,
        default=None,
        help="Thư mục lưu checkpoint Teacher (mặc định không lưu để tiết kiệm đĩa)",
    )
    p_tchr.add_argument("--device", default="auto", help="Thiết bị: auto | cpu | cuda")

    p_kd = sub.add_parser(
        "distill",
        help="Chạy trọn gói Knowledge Distillation (Teacher -> Student BiGRU-Attn -> ONNX INT8)",
    )
    p_kd.add_argument("--config", type=Path, required=True, help="Đường dẫn YAML config")
    p_kd.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Thư mục xuất Student artifact (VD: artifacts/v0.5.0)",
    )
    p_kd.add_argument(
        "--gold",
        type=Path,
        default=None,
        help="File Gold JSONL chỉ đọc để chấm điểm đối sánh Teacher (tuỳ chọn)",
    )
    p_kd.add_argument(
        "--no-export-onnx",
        action="store_true",
        help="Bỏ qua bước tự động xuất model.onnx và model.int8.onnx",
    )
    p_kd.add_argument(
        "--retrain-teacher",
        action="store_true",
        help="Buộc fine-tune lại Teacher ngay cả khi đã có teacher_logits.npz",
    )
    p_kd.add_argument(
        "--teacher-logits",
        type=Path,
        default=None,
        help="Đường dẫn file teacher_logits.npz có sẵn để tái sử dụng nhanh (tuỳ chọn)",
    )
    p_kd.add_argument("--device", default="auto", help="Thiết bị: auto | cpu | cuda")

    p_rel = sub.add_parser(
        "package-release",
        help="Đóng gói artifact inference thành file .tar.gz kèm SHA256SUMS.txt cho Release",
    )
    p_rel.add_argument("--artifact", type=Path, required=True, help="Thư mục artifact")
    p_rel.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Đường dẫn file .tar.gz đầu ra (VD: dist/vietsmart-chunk-tagger-v1.0.0.tar.gz)",
    )
    p_rel.add_argument(
        "--no-pt",
        action="store_true",
        help="Loại bỏ model.pt, chỉ đóng gói file ONNX (nhỏ nhất cho CPU)",
    )
    p_rel.add_argument(
        "--no-onnx",
        action="store_true",
        help="Loại bỏ file ONNX, chỉ đóng gói model.pt",
    )

    p_al = sub.add_parser(
        "select-uncertain",
        help="Active Learning: chọn các chunk bất định nhất từ rag.db (loại trừ document_id Gold)",
    )
    p_al.add_argument("--artifact", type=Path, required=True, help="Thư mục artifact")
    p_al.add_argument("--rag-db", type=Path, required=True, help="Đường dẫn tới rag.db (read-only)")
    p_al.add_argument(
        "--exclude-jsonl",
        type=Path,
        default=Path("eval/rag_gold_v1.jsonl"),
        help="File Gold JSONL cần loại trừ theo cả chunk_id lẫn document_id",
    )
    p_al.add_argument(
        "--out",
        type=Path,
        default=Path("reports/active_learning_candidates.jsonl"),
        help="File JSONL đầu ra chứa mẫu bất định để gán nhãn tay",
    )
    p_al.add_argument("--n-samples", type=int, default=80, help="Số lượng mẫu bất định cần chọn")
    p_al.add_argument(
        "--focus-labels",
        nargs="*",
        default=["xa_hoi_tong_hop", "che_tai_xu_phat", "quy_dinh_nghia_vu"],
        help="Các nhãn yếu được ưu tiên nhẹ khi chấm điểm bất định",
    )
    p_al.add_argument("--batch-size", type=int, default=64, help="Batch size suy luận")
    p_al.add_argument("--device", default="auto", help="Thiết bị: auto | cpu | cuda")
    p_al.add_argument(
        "--backend",
        default="auto",
        choices=("auto", "torch", "onnx", "onnx-int8"),
        help="Backend suy luận",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _setup_logging()
    args = _build_parser().parse_args(argv)

    if args.command == "prepare-data":
        cfg = PipelineConfig.from_yaml(args.config)
        summary = prepare_dataset(cfg)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "train":
        cfg = PipelineConfig.from_yaml(args.config)
        report = run_training(cfg, output_dir=args.output_dir, device_name=args.device)
        print(
            json.dumps(
                {
                    "artifact_dir": report["artifact_dir"],
                    "device": report["device"],
                    "vocab_size": report["vocab_size"],
                    "val_metrics": report["val_metrics"],
                    "test_metrics": report["test_metrics"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "eval-rag":
        report = evaluate_on_rag_db(
            args.artifact,
            args.rag_db,
            output_report=args.output_report,
            gold_jsonl=args.gold,
            limit=args.limit,
            batch_size=args.batch_size,
            device=args.device,
        )
        print(
            json.dumps(
                {
                    "model_version": report["model_version"],
                    "total_chunks_evaluated": report["total_chunks_evaluated"],
                    "avg_tags_per_chunk": report["avg_tags_per_chunk"],
                    "zero_tag_rate": report["zero_tag_rate"],
                    "label_distribution": report["label_distribution"],
                    "gold_evaluation": report.get("gold_evaluation"),
                    "report_saved_to": str(args.output_report),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "eval-gold":
        report = evaluate_on_gold_jsonl(
            args.artifact,
            args.gold,
            output_report=args.output_report,
            batch_size=args.batch_size,
            device=args.device,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.command == "compare-gold":
        cmp_report = compare_artifacts_on_gold(
            list(args.artifacts),
            args.gold,
            output_report=args.output_report,
            device=args.device,
        )
        print(json.dumps(cmp_report, ensure_ascii=False, indent=2))
        return 0

    if args.command == "export-rag-sample":
        count = export_rag_sample_for_labeling(
            args.rag_db,
            args.out,
            n_samples=args.n_samples,
        )
        print(f"Đã xuất {count} chunk mẫu từ rag.db ra {args.out}")
        return 0

    if args.command == "export-onnx":
        report = export_artifact_to_onnx(
            args.artifact,
            quantize_int8=not args.no_int8,
            opset=args.opset,
            verify=not args.no_verify,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.command == "benchmark":
        report = benchmark_artifact(
            args.artifact,
            args.gold,
            batch_sizes=tuple(args.batch_sizes),
            warmup=args.warmup,
            repeats=args.repeats,
            num_threads=args.threads,
            output_report=args.output_report,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.command == "train-teacher":
        cfg = PipelineConfig.from_yaml(args.config)
        report = train_teacher_and_cache_logits(
            cfg,
            device_name=args.device,
            gold_jsonl=args.gold,
            save_teacher_dir=args.save_teacher_dir,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.command == "distill":
        cfg = PipelineConfig.from_yaml(args.config)
        report = run_distillation_pipeline(
            cfg,
            output_dir=args.output_dir,
            device_name=args.device,
            gold_jsonl=args.gold,
            export_onnx=not args.no_export_onnx,
            retrain_teacher=args.retrain_teacher,
            teacher_logits_path=args.teacher_logits,
        )
        print(
            json.dumps(
                {
                    "artifact_dir": report["artifact_dir"],
                    "device": report["device"],
                    "loss": report["loss"],
                    "distillation": report.get("distillation"),
                    "val_metrics": report["val_metrics"],
                    "test_metrics": report["test_metrics"],
                    "onnx_export": report.get("onnx_export"),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "package-release":
        report = package_release_bundle(
            args.artifact,
            args.out,
            include_pt=not args.no_pt,
            include_onnx=not args.no_onnx,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.command == "select-uncertain":
        report = select_uncertain_chunks(
            args.artifact,
            args.rag_db,
            args.out,
            exclude_jsonl=args.exclude_jsonl,
            n_samples=args.n_samples,
            focus_labels=args.focus_labels,
            batch_size=args.batch_size,
            device=args.device,
            backend=args.backend,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
