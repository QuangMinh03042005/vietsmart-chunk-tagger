"""Thu thập dữ liệu từ file JSONL cục bộ hoặc stream đa nguồn từ Hugging Face."""

import hashlib
import json
import logging
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tagger_infer.schemas import Taxonomy
from tagger_train.config import SourceSpec
from tagger_train.data.mapper import LabelMapper
from tagger_train.data.records import LabeledChunk

logger = logging.getLogger(__name__)

_ARTICLE_SPLIT_RE = re.compile(r"\n(?=(?:Chương\s+[IVXLCDM\d]+|Điều\s+\d+[.:]))", re.IGNORECASE)
_PARA_SPLIT_RE = re.compile(r"\n{2,}")
_HEADING_RE = re.compile(r"^((?:Chương\s+[IVXLCDM\d]+|Điều\s+\d+)[.:]?\s*[^\n]{0,80})", re.I)


def split_document_to_chunks(
    text: str,
    *,
    max_chars: int = 1200,
    min_chars: int = 40,
) -> list[tuple[str, str]]:
    """Cắt tài liệu dài thành danh sách (section_path, chunk_text) giống quy tắc vietsmart-rag."""
    cleaned = text.replace("\r\n", "\n").strip()
    if not cleaned:
        return []

    raw_sections = _ARTICLE_SPLIT_RE.split(cleaned)
    chunks: list[tuple[str, str]] = []
    for sec in raw_sections:
        sec_str = sec.strip()
        if not sec_str:
            continue
        match = _HEADING_RE.match(sec_str)
        section_path = match.group(1).strip() if match else ""
        paragraphs = _PARA_SPLIT_RE.split(sec_str)
        buffer = ""
        for para in paragraphs:
            p_clean = para.strip()
            if not p_clean:
                continue
            for start in range(0, len(p_clean), max_chars):
                piece = p_clean[start : start + max_chars]
                if buffer and len(buffer) + 1 + len(piece) > max_chars:
                    if len(buffer) >= min_chars:
                        chunks.append((section_path, buffer))
                    buffer = piece
                else:
                    buffer = f"{buffer}\n{piece}".strip() if buffer else piece
        if len(buffer) >= min_chars:
            chunks.append((section_path, buffer))
    return chunks


def _pick_first_str(row: dict[str, Any], fields: tuple[str, ...]) -> str:
    for name in fields:
        val = row.get(name)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def _load_local_jsonl(
    spec: SourceSpec,
    taxonomy: Taxonomy,
    mapper: LabelMapper,
    min_chars: int,
) -> list[LabeledChunk]:
    path = Path(spec.path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy nguồn dữ liệu local_jsonl: {path}")

    valid_ids = set(taxonomy.label_ids)
    records: list[LabeledChunk] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        raw: dict[str, Any] = json.loads(line)
        text = str(raw.get("text", "")).strip()
        if len(text) < min_chars:
            continue
        title = str(raw.get("title", "")).strip()
        section_path = str(raw.get("section_path", "")).strip()
        doc_id = str(raw.get("document_id", f"local_doc_{idx}"))
        raw_labels = [str(x) for x in raw.get("labels", []) if str(x) in valid_ids]
        labels = (
            tuple(raw_labels)
            if raw_labels
            else mapper.map_chunk(
                text=text,
                title=title,
                section_path=section_path,
                raw_category=str(raw.get("category", "")),
                default_domain=spec.default_domain,
                always_domains=spec.always_domains,
            )
        )
        if not labels:
            continue
        chunk_id = str(raw.get("chunk_id") or f"{doc_id}::c{idx}")
        records.append(
            LabeledChunk(
                chunk_id=chunk_id,
                document_id=doc_id,
                title=title,
                section_path=section_path,
                text=text,
                labels=labels,
                source=f"local:{path.name}",
            )
        )
    return records


def _decode_class_labels(row: dict[str, Any], features: dict[str, Any]) -> dict[str, Any]:
    decoded: dict[str, Any] | None = None
    for col, feat in features.items():
        int2str = getattr(feat, "int2str", None)
        val = row.get(col)
        if callable(int2str) and isinstance(val, int):
            if decoded is None:
                decoded = dict(row)
            decoded[col] = str(int2str(val))
    return decoded if decoded is not None else row


def _iter_hf_rows(
    dataset_name: str,
    subset: str | None,
    requested_split: str,
    *,
    streaming: bool = True,
    seed: int = 42,
) -> Iterable[dict[str, Any]]:
    from datasets import get_dataset_split_names, load_dataset

    split_to_use = requested_split
    try:
        available = (
            get_dataset_split_names(dataset_name, subset)
            if subset
            else get_dataset_split_names(dataset_name)
        )
        if available and requested_split not in available:
            split_to_use = available[0]
    except Exception:
        split_to_use = requested_split

    ds = (
        load_dataset(dataset_name, subset, split=split_to_use, streaming=streaming)
        if subset
        else load_dataset(dataset_name, split=split_to_use, streaming=streaming)
    )
    if not streaming and hasattr(ds, "shuffle"):
        ds = ds.shuffle(seed=seed)

    raw_features = getattr(ds, "features", None)
    features: dict[str, Any] = dict(raw_features) if isinstance(raw_features, dict) else {}

    yielded = 0
    try:
        for row in ds:
            if isinstance(row, dict):
                yielded += 1
                yield _decode_class_labels(row, features)
    except OSError as exc:
        if yielded == 0:
            raise
        logger.warning(
            "Luồng stream %s gặp lỗi socket (%s) sau %d dòng; giữ lại dữ liệu đã thu thập.",
            dataset_name,
            exc,
            yielded,
        )


def _load_huggingface_source(
    spec: SourceSpec,
    mapper: LabelMapper,
    max_chunk_chars: int,
    min_chunk_chars: int,
) -> list[LabeledChunk]:
    records: list[LabeledChunk] = []
    docs_taken = 0
    cat_counts: Counter[str] = Counter()
    scan_ceiling = spec.max_docs * 10

    rows_iter = _iter_hf_rows(
        spec.name,
        spec.subset,
        spec.split,
        streaming=spec.streaming,
    )
    for row_idx, row in enumerate(rows_iter):
        if docs_taken >= spec.max_docs or row_idx >= scan_ceiling:
            break
        category = _pick_first_str(row, spec.category_fields)
        if (
            spec.max_per_category is not None
            and category
            and cat_counts[category] >= spec.max_per_category
        ):
            continue

        text = _pick_first_str(row, spec.text_fields)
        if len(text) < min_chunk_chars:
            continue
        title = _pick_first_str(row, spec.title_fields)
        src_tag = f"{spec.name}:{spec.subset}" if spec.subset else spec.name
        digest = hashlib.sha1(f"{src_tag}:{row_idx}:{title[:80]}".encode()).hexdigest()[:12]
        doc_id = f"hf_{digest}"

        doc_chunks = split_document_to_chunks(
            text,
            max_chars=max_chunk_chars,
            min_chars=min_chunk_chars,
        )[: spec.max_chunks_per_doc]

        added_for_doc = 0
        for c_idx, (sec_path, chunk_text) in enumerate(doc_chunks):
            effective_sec = sec_path or (title if spec.is_encyclopedic else "")
            labels = mapper.map_chunk(
                text=chunk_text,
                title=title,
                section_path=effective_sec,
                raw_category=category,
                default_domain=spec.default_domain,
                always_domains=spec.always_domains,
                is_lead_encyclopedic=(spec.is_encyclopedic and c_idx == 0),
            )
            if not labels:
                continue
            records.append(
                LabeledChunk(
                    chunk_id=f"{doc_id}::c{c_idx}",
                    document_id=doc_id,
                    title=title,
                    section_path=effective_sec,
                    text=chunk_text,
                    labels=labels,
                    source=f"hf:{src_tag}",
                )
            )
            added_for_doc += 1
        if added_for_doc > 0:
            docs_taken += 1
            if category:
                cat_counts[category] += 1
    return records


def collect_all_sources(
    sources: tuple[SourceSpec, ...],
    taxonomy: Taxonomy,
    *,
    max_chunk_chars: int,
    min_chunk_chars: int,
) -> list[LabeledChunk]:
    """Thu thập và gán nhãn đa nhãn từ tất cả nguồn dữ liệu đã khai báo."""
    mapper = LabelMapper(taxonomy)
    collected: list[LabeledChunk] = []
    for spec in sources:
        if spec.kind == "local_jsonl":
            collected.extend(_load_local_jsonl(spec, taxonomy, mapper, min_chunk_chars))
        elif spec.kind == "huggingface":
            collected.extend(
                _load_huggingface_source(
                    spec,
                    mapper,
                    max_chunk_chars=max_chunk_chars,
                    min_chunk_chars=min_chunk_chars,
                )
            )
    return collected
