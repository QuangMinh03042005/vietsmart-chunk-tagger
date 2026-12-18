"""Tiền xử lý văn bản tiếng Việt thuần hàm để dùng chung giữa train và inference."""

import re
import unicodedata

_TABLE_SEP_RE = re.compile(r"\|(?:\s*:?-{2,}:?\s*\|)+")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,/\-]\d+)*\b")
_TOKEN_RE = re.compile(r"<num>|<table>|[\wÀ-ỹ]+", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")

TABLE_TOKEN = "<table>"
NUM_TOKEN = "<num>"


def format_chunk_input(text: str, title: str = "", section_path: str = "") -> str:
    """Ghép tiêu đề + đường dẫn mục vào text giống build_embed_text của vietsmart-rag."""
    header = " | ".join(part.strip() for part in (title, section_path) if part.strip())
    body = text.strip()
    return f"{header}\n{body}" if header else body


def normalize_text(text: str) -> str:
    """Chuẩn hóa Unicode NFC, chữ thường, gom dấu bảng Markdown và chữ số về token chuẩn."""
    normalized = unicodedata.normalize("NFC", text).lower()
    # Giữ tín hiệu cấu trúc bảng Markdown trước khi tách từ để bắt nhãn bang_bieu_so_lieu
    normalized = _TABLE_SEP_RE.sub(f" {TABLE_TOKEN} ", normalized)
    normalized = _NUMBER_RE.sub(f" {NUM_TOKEN} ", normalized)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def tokenize_words(text: str) -> list[str]:
    """Tách văn bản đã chuẩn hóa thành danh sách âm tiết / token đặc biệt."""
    cleaned = normalize_text(text)
    if not cleaned:
        return []
    return _TOKEN_RE.findall(cleaned)
