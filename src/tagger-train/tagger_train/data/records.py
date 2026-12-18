"""Định dạng bản ghi chunk đa nhãn lưu trữ ở dạng JSONL chuẩn hóa."""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class LabeledChunk:
    """Một chunk đã chuẩn hóa kèm danh sách nhãn hợp lệ thuộc taxonomy."""

    chunk_id: str
    document_id: str
    title: str
    section_path: str
    text: str
    labels: tuple[str, ...]
    source: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "title": self.title,
            "section_path": self.section_path,
            "text": self.text,
            "labels": list(self.labels),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "LabeledChunk":
        return cls(
            chunk_id=str(raw.get("chunk_id", "")),
            document_id=str(raw["document_id"]),
            title=str(raw.get("title", "")),
            section_path=str(raw.get("section_path", "")),
            text=str(raw["text"]),
            labels=tuple(str(x) for x in raw.get("labels", [])),
            source=str(raw.get("source", "local")),
        )


def write_jsonl(path: Path, records: Iterable[LabeledChunk]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(rec.to_dict(), ensure_ascii=False) for rec in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def read_jsonl(path: Path) -> list[LabeledChunk]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu JSONL: {path}")
    records: list[LabeledChunk] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(LabeledChunk.from_dict(json.loads(line)))
    return records
