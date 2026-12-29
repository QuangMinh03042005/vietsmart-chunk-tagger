"""Active Learning CLI: chọn mẫu bất định nhất từ rag.db (read-only, chống leak theo doc)."""

import json
import math
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tagger_infer.predictor import ChunkTagger
from tagger_infer.schemas import ChunkInput


def _binary_entropy(prob: float) -> float:
    p = min(1.0 - 1e-6, max(1e-6, prob))
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


def _load_exclusions(exclude_jsonl: Path | None) -> tuple[set[str], set[str]]:
    if exclude_jsonl is None or not exclude_jsonl.is_file():
        return set(), set()
    chunk_ids: set[str] = set()
    doc_ids: set[str] = set()
    for line in exclude_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        cid = str(raw.get("chunk_id", "")).strip()
        did = str(raw.get("document_id", "")).strip()
        if cid:
            chunk_ids.add(cid)
        if did:
            doc_ids.add(did)
    return chunk_ids, doc_ids


def _read_rag_rows_readonly(rag_db_path: Path) -> list[dict[str, str]]:
    if not rag_db_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy cơ sở dữ liệu rag.db: {rag_db_path}")
    uri = f"{rag_db_path.resolve().as_uri()}?mode=ro"
    sql = """
        SELECT
            c.id AS chunk_id,
            c.document_id AS document_id,
            d.title AS title,
            c.section_path AS section_path,
            c.text AS text
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        ORDER BY d.id, c.ordinal
    """
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql).fetchall()
    return [
        {
            "chunk_id": str(row["chunk_id"]),
            "document_id": str(row["document_id"]),
            "title": str(row["title"]),
            "section_path": str(row["section_path"]),
            "text": str(row["text"]),
        }
        for row in rows
    ]


def select_uncertain_chunks(
    artifact_dir: Path,
    rag_db_path: Path,
    out_jsonl: Path,
    *,
    exclude_jsonl: Path | None = None,
    n_samples: int = 80,
    focus_labels: Sequence[str] = (),
    batch_size: int = 64,
    device: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Chấm điểm Boundary Uncertainty + Entropy trên rag.db (loại trừ document_id của Gold)."""
    excluded_chunks, excluded_docs = _load_exclusions(exclude_jsonl)
    all_rows = _read_rag_rows_readonly(rag_db_path)

    # Nếu file exclude_jsonl chỉ có chunk_id (chưa lưu document_id), suy ngược document_id từ rag.db
    for row in all_rows:
        if row["chunk_id"] in excluded_chunks:
            excluded_docs.add(row["document_id"])

    eligible = [
        row
        for row in all_rows
        if row["chunk_id"] not in excluded_chunks and row["document_id"] not in excluded_docs
    ]
    if not eligible:
        raise ValueError("Không còn chunk hợp lệ nào sau khi loại trừ tập Gold.")

    tagger = ChunkTagger.from_artifact(artifact_dir, device=device, backend=backend)
    inputs = [
        ChunkInput(
            chunk_id=r["chunk_id"],
            title=r["title"],
            section_path=r["section_path"],
            text=r["text"],
        )
        for r in eligible
    ]
    preds = tagger.predict_batch(inputs, batch_size=batch_size)
    focus_set = set(focus_labels)

    scored_items: list[dict[str, Any]] = []
    for row, pred in zip(eligible, preds, strict=True):
        margin_scores: list[tuple[float, str]] = []
        entropies: list[float] = []
        for s in pred.scores:
            norm_span = max(s.threshold, 1.0 - s.threshold, 1e-6)
            closeness = max(0.0, 1.0 - abs(s.probability - s.threshold) / norm_span)
            weight = 1.25 if s.label_id in focus_set else 1.0
            margin_scores.append((closeness * weight, s.label_id))
            entropies.append(_binary_entropy(s.probability))

        margin_scores.sort(key=lambda item: item[0], reverse=True)
        max_boundary = margin_scores[0][0] if margin_scores else 0.0
        mean_entropy = sum(entropies) / max(1, len(entropies))
        uncertainty = max_boundary + 0.5 * mean_entropy
        borderline = [lid for score, lid in margin_scores[:3] if score >= 0.55]

        scored_items.append(
            {
                "chunk_id": row["chunk_id"],
                "document_id": row["document_id"],
                "title": row["title"],
                "section_path": row["section_path"],
                "text": row["text"],
                "uncertainty_score": round(uncertainty, 4),
                "predicted_tags": list(pred.tags),
                "borderline_labels": borderline,
                "labels": [],
            }
        )

    scored_items.sort(key=lambda item: float(item["uncertainty_score"]), reverse=True)
    selected = scored_items[: max(1, n_samples)]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(item, ensure_ascii=False) for item in selected]
    out_jsonl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    return {
        "total_rag_chunks": len(all_rows),
        "excluded_gold_documents": len(excluded_docs),
        "eligible_chunks": len(eligible),
        "selected_candidates": len(selected),
        "focus_labels": list(focus_labels),
        "output_path": str(out_jsonl),
        "top_uncertainty_score": selected[0]["uncertainty_score"] if selected else 0.0,
        "min_selected_uncertainty": selected[-1]["uncertainty_score"] if selected else 0.0,
    }
