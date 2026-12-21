"""CLI suy luận độc lập từ terminal cho 1 đoạn text hoặc file batch JSONL."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tagger_infer.predictor import ChunkTagger
from tagger_infer.schemas import ChunkInput, TagPrediction


def _prediction_to_dict(pred: TagPrediction) -> dict[str, Any]:
    return {
        "chunk_id": pred.chunk_id,
        "tags": list(pred.tags),
        "model_version": pred.model_version,
        "latency_ms": pred.latency_ms,
        "scores": [
            {
                "label_id": s.label_id,
                "group": s.group,
                "name_vi": s.name_vi,
                "probability": s.probability,
                "threshold": s.threshold,
                "active": s.active,
            }
            for s in pred.scores
        ],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tagger-infer",
        description="Suy luận gán nhãn đa nhãn cho chunk tiếng Việt từ model artifact.",
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        required=True,
        help="Đường dẫn thư mục artifact (VD: artifacts/v0.1.0)",
    )
    parser.add_argument("--device", default="auto", help="Thiết bị: auto | cpu | cuda")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=("auto", "torch", "onnx", "onnx-int8"),
        help="Backend suy luận: auto | torch | onnx | onnx-int8",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Số luồng CPU intra-op cho ONNX Runtime (tuỳ chọn)",
    )
    parser.add_argument("--text", type=str, default=None, help="Nội dung 1 chunk cần gán nhãn")
    parser.add_argument("--title", type=str, default="", help="Tiêu đề tài liệu (tuỳ chọn)")
    parser.add_argument("--section", type=str, default="", help="Đường dẫn mục/Điều (tuỳ chọn)")
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=None,
        help="File JSONL đầu vào gồm các dòng {chunk_id, title, section_path, text}",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=None,
        help="File JSONL ghi kết quả dự đoán theo lô",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Kích thước batch")
    parser.add_argument("--top-k", type=int, default=None, help="Giới hạn số nhãn hiển thị")
    return parser


def _run_batch_jsonl(
    tagger: ChunkTagger,
    input_path: Path,
    output_path: Path | None,
    batch_size: int,
    top_k: int | None,
) -> None:
    lines = [line for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    items: list[ChunkInput] = []
    for idx, line in enumerate(lines):
        row = json.loads(line)
        items.append(
            ChunkInput(
                chunk_id=str(row.get("chunk_id", row.get("id", f"row_{idx}"))),
                title=str(row.get("title", row.get("document", ""))),
                section_path=str(row.get("section_path", row.get("section", ""))),
                text=str(row["text"]),
            )
        )
    preds = tagger.predict_batch(items, batch_size=batch_size, top_k=top_k)
    rendered = [json.dumps(_prediction_to_dict(p), ensure_ascii=False) for p in preds]
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(rendered) + "\n", encoding="utf-8")
        print(f"Đã ghi {len(preds)} kết quả vào {output_path}")
    else:
        for row_str in rendered:
            print(row_str)


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.text is None and args.input_jsonl is None:
        raise SystemExit("Cần truyền --text hoặc --input-jsonl.")

    tagger = ChunkTagger.from_artifact(
        args.artifact,
        device=args.device,
        backend=args.backend,
        num_threads=args.threads,
    )
    if args.text is not None:
        pred = tagger.predict_one(
            args.text,
            title=args.title,
            section_path=args.section,
            chunk_id="cli_single",
            top_k=args.top_k,
        )
        print(json.dumps(_prediction_to_dict(pred), ensure_ascii=False, indent=2))
        return 0

    _run_batch_jsonl(
        tagger=tagger,
        input_path=args.input_jsonl,
        output_path=args.output_jsonl,
        batch_size=args.batch_size,
        top_k=args.top_k,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
