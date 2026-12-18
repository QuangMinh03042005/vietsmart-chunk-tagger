"""Khử trùng lặp, chia tập theo document_id và tăng cường mẫu bảng Markdown trên tập train."""

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from tagger_infer.schemas import Taxonomy
from tagger_train.config import PipelineConfig
from tagger_train.data.records import LabeledChunk, write_jsonl
from tagger_train.data.sources import collect_all_sources

_SENT_SPLIT_RE = re.compile(r"(?<=[.;])\s+|\n+")


@dataclass(frozen=True, slots=True)
class SplitBundle:
    train: list[LabeledChunk]
    val: list[LabeledChunk]
    test: list[LabeledChunk]


def deduplicate_chunks(records: list[LabeledChunk]) -> list[LabeledChunk]:
    """Loại bỏ các chunk trùng khít nội dung (giữ nguyên chữ số để không mất điều khoản khác số)."""
    seen_hashes: set[str] = set()
    unique: list[LabeledChunk] = []
    for rec in records:
        canonical = " ".join(unicodedata.normalize("NFC", rec.text).lower().split())
        if not canonical:
            continue
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        unique.append(rec)
    return unique


def group_split_by_document(
    records: list[LabeledChunk],
    *,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> SplitBundle:
    """Chia train/val/test theo document_id để không lộ các chunk cùng văn bản sang tập đánh giá."""
    by_doc: dict[str, list[LabeledChunk]] = defaultdict(list)
    for rec in records:
        by_doc[rec.document_id].append(rec)

    doc_ids = sorted(by_doc.keys())
    if len(doc_ids) < 3:
        msg = f"Cần >= 3 document_id khác nhau để chia train/val/test (hiện có {len(doc_ids)})."
        raise ValueError(msg)

    rng = random.Random(seed)
    rng.shuffle(doc_ids)

    n_docs = len(doc_ids)
    n_val = max(1, round(n_docs * val_ratio))
    n_test = max(1, round(n_docs * (1.0 - train_ratio - val_ratio)))
    n_train = max(1, n_docs - n_val - n_test)
    while n_train + n_val + n_test > n_docs:
        if n_train > 1:
            n_train -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            n_test -= 1

    train_docs = set(doc_ids[:n_train])
    val_docs = set(doc_ids[n_train : n_train + n_val])

    train_split: list[LabeledChunk] = []
    val_split: list[LabeledChunk] = []
    test_split: list[LabeledChunk] = []
    for doc_id in sorted(by_doc.keys()):
        group = by_doc[doc_id]
        if doc_id in train_docs:
            train_split.extend(group)
        elif doc_id in val_docs:
            val_split.extend(group)
        else:
            test_split.extend(group)

    return SplitBundle(train=train_split, val=val_split, test=test_split)


def _render_as_markdown_table(rec: LabeledChunk, *, single_col: bool) -> str:
    clauses = [s.strip() for s in _SENT_SPLIT_RE.split(rec.text) if len(s.strip()) >= 15][:5]
    if not clauses:
        clauses = [rec.text.strip()[:200]]

    if single_col:
        # Mẫu bảng infobox 1 cột giống Wikipedia trong rag.db
        header = rec.title.strip() or "Thông tin tổng hợp"
        rows = [f"| {header} |", "|---|"]
        for idx, item in enumerate(clauses, start=1):
            rows.append(f"| Mục {idx} | {item} |")
        return "\n".join(rows)

    # Mẫu bảng nhiều cột giống Phụ lục Luật / Thông tư trong rag.db
    rows = ["| STT | Hạng mục / Chỉ tiêu | Nội dung chi tiết |", "|---|---|---|"]
    for idx, item in enumerate(clauses, start=1):
        topic = rec.section_path.strip() or rec.title.strip() or f"Chỉ tiêu {idx}"
        rows.append(f"| {idx} | {topic[:45]} | {item} |")
    return "\n".join(rows)


def augment_train_tables(
    train_records: list[LabeledChunk],
    taxonomy: Taxonomy,
    *,
    ratio: float,
    seed: int,
) -> list[LabeledChunk]:
    """Sinh mẫu bảng Markdown đa lĩnh vực CHỈ trên tập train để tăng độ phủ bang_bieu_so_lieu."""
    if ratio <= 0.0 or "bang_bieu_so_lieu" not in taxonomy.label_ids:
        return list(train_records)

    candidates = [r for r in train_records if "bang_bieu_so_lieu" not in r.labels]
    if not candidates:
        return list(train_records)

    rng = random.Random(seed + 101)
    n_aug = min(len(candidates), max(1, round(len(train_records) * ratio)))
    picked = rng.sample(candidates, k=n_aug)
    order = {lid: i for i, lid in enumerate(taxonomy.label_ids)}

    augmented = list(train_records)
    for idx, rec in enumerate(picked):
        table_text = _render_as_markdown_table(rec, single_col=(idx % 2 == 1))
        new_labels = tuple(sorted({*rec.labels, "bang_bieu_so_lieu"}, key=lambda lid: order[lid]))
        augmented.append(
            LabeledChunk(
                chunk_id=f"{rec.chunk_id}::tbl_aug",
                document_id=rec.document_id,
                title=rec.title,
                section_path=rec.section_path,
                text=table_text,
                labels=new_labels,
                source=f"{rec.source}+tbl_aug",
            )
        )
    return augmented


def _label_counts(records: list[LabeledChunk], taxonomy: Taxonomy) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for rec in records:
        counter.update(rec.labels)
    return {lid: counter.get(lid, 0) for lid in taxonomy.label_ids}


def prepare_dataset(config: PipelineConfig) -> dict[str, Any]:
    """Chạy trọn bước thu thập -> khử trùng -> group split -> augment bảng train -> lưu JSONL."""
    taxonomy = Taxonomy.from_yaml(config.taxonomy_path)
    raw_records = collect_all_sources(
        config.data.sources,
        taxonomy,
        max_chunk_chars=config.data.max_chunk_chars,
        min_chunk_chars=config.data.min_chunk_chars,
    )
    deduped = deduplicate_chunks(raw_records)
    splits = group_split_by_document(
        deduped,
        train_ratio=config.data.train_ratio,
        val_ratio=config.data.val_ratio,
        seed=config.data.seed,
    )
    train_final = augment_train_tables(
        splits.train,
        taxonomy,
        ratio=config.data.table_aug_ratio,
        seed=config.data.seed,
    )

    out_dir = config.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "train.jsonl", train_final)
    write_jsonl(out_dir / "val.jsonl", splits.val)
    write_jsonl(out_dir / "test.jsonl", splits.test)

    summary: dict[str, Any] = {
        "version": config.version,
        "raw_chunks": len(raw_records),
        "deduped_chunks": len(deduped),
        "table_augmented_added": len(train_final) - len(splits.train),
        "splits": {
            "train": len(train_final),
            "val": len(splits.val),
            "test": len(splits.test),
        },
        "train_label_counts": _label_counts(train_final, taxonomy),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
