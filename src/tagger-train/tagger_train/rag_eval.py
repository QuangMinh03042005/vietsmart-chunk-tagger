"""Kết nối read-only tới rag.db của vietsmart-rag để đánh giá domain shift và F1 thực tế."""

import json
import random
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from tagger_infer.predictor import ChunkTagger
from tagger_infer.schemas import ChunkInput, TagPrediction
from tagger_train.metrics import evaluate_predictions


def load_chunks_from_rag_db(
    rag_db_path: Path,
    *,
    limit: int | None = None,
) -> list[ChunkInput]:
    """Đọc danh sách chunk thực tế từ SQLite rag.db của vietsmart-rag ở chế độ chỉ đọc."""
    if not rag_db_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy cơ sở dữ liệu rag.db: {rag_db_path}")

    uri = f"{rag_db_path.resolve().as_uri()}?mode=ro"
    sql = """
        SELECT c.id AS chunk_id, d.title AS title, c.section_path AS section_path, c.text AS text
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        ORDER BY d.id, c.ordinal
    """
    params: tuple[int, ...] = ()
    if limit is not None and limit > 0:
        sql += " LIMIT ?"
        params = (limit,)

    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql, params).fetchall()

    return [
        ChunkInput(
            chunk_id=str(row["chunk_id"]),
            title=str(row["title"]),
            section_path=str(row["section_path"]),
            text=str(row["text"]),
        )
        for row in rows
    ]


def export_rag_sample_for_labeling(
    rag_db_path: Path,
    out_jsonl: Path,
    *,
    n_samples: int = 120,
    seed: int = 42,
) -> int:
    """Lấy mẫu ngẫu nhiên phân tầng từ rag.db để hỗ trợ chấm nhãn tay làm tập Gold Eval."""
    chunks = load_chunks_from_rag_db(rag_db_path)
    rng = random.Random(seed)
    sampled = rng.sample(chunks, k=min(n_samples, len(chunks)))

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "chunk_id": item.chunk_id,
                "title": item.title,
                "section_path": item.section_path,
                "text": item.text,
                "labels": [],
            },
            ensure_ascii=False,
        )
        for item in sampled
    ]
    out_jsonl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def _score_against_gold(
    preds_by_id: dict[str, TagPrediction],
    tagger: ChunkTagger,
    gold_jsonl: Path,
) -> dict[str, Any]:
    taxonomy = tagger.taxonomy
    valid_ids = set(taxonomy.label_ids)
    y_true_rows: list[list[float]] = []
    y_prob_rows: list[list[float]] = []

    for line in gold_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        cid = str(raw["chunk_id"])
        gold_labels = [str(x) for x in raw.get("labels", []) if str(x) in valid_ids]
        if cid not in preds_by_id or not gold_labels:
            continue
        pred = preds_by_id[cid]
        prob_map = {s.label_id: s.probability for s in pred.scores}
        y_true_rows.append(taxonomy.encode_multi_hot(gold_labels))
        y_prob_rows.append([prob_map[lid] for lid in taxonomy.label_ids])

    if not y_true_rows:
        return {"evaluated_gold_chunks": 0}

    metrics = evaluate_predictions(
        np.asarray(y_true_rows, dtype=np.float64),
        np.asarray(y_prob_rows, dtype=np.float64),
        tagger.thresholds,
        taxonomy.label_ids,
    )
    return {
        "evaluated_gold_chunks": len(y_true_rows),
        "metrics": metrics.summary_dict(),
        "per_label_f1": metrics.per_label_f1,
    }


def evaluate_on_rag_db(
    artifact_dir: Path,
    rag_db_path: Path,
    *,
    output_report: Path,
    gold_jsonl: Path | None = None,
    limit: int | None = None,
    batch_size: int = 128,
    device: str = "auto",
) -> dict[str, Any]:
    """Chạy suy luận hàng loạt trên các chunk của rag.db và xuất báo cáo JSON chi tiết."""
    tagger = ChunkTagger.from_artifact(artifact_dir, device=device)
    chunks = load_chunks_from_rag_db(rag_db_path, limit=limit)
    preds = tagger.predict_batch(chunks, batch_size=batch_size)

    label_counter: Counter[str] = Counter()
    zero_tag_count = 0
    total_tags = 0
    samples_preview: list[dict[str, Any]] = []

    for item, pred in zip(chunks, preds, strict=True):
        if not pred.tags:
            zero_tag_count += 1
        total_tags += len(pred.tags)
        label_counter.update(pred.tags)
        if len(samples_preview) < 10:
            samples_preview.append(
                {
                    "chunk_id": item.chunk_id,
                    "title": item.title,
                    "section_path": item.section_path,
                    "text_preview": item.text[:180],
                    "predicted_tags": list(pred.tags),
                    "top3_scores": [
                        {"label": s.label_id, "prob": s.probability} for s in pred.scores[:3]
                    ],
                }
            )

    n_chunks = max(1, len(chunks))
    report: dict[str, Any] = {
        "model_version": tagger.metadata.model_version,
        "rag_db_path": str(rag_db_path),
        "total_chunks_evaluated": len(chunks),
        "avg_tags_per_chunk": round(total_tags / n_chunks, 3),
        "zero_tag_rate": round(zero_tag_count / n_chunks, 4),
        "label_distribution": {lid: label_counter.get(lid, 0) for lid in tagger.taxonomy.label_ids},
        "samples_preview": samples_preview,
    }

    if gold_jsonl is not None and gold_jsonl.is_file():
        preds_by_id = {p.chunk_id: p for p in preds}
        report["gold_evaluation"] = _score_against_gold(preds_by_id, tagger, gold_jsonl)

    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
