"""Bộ từ điển WordVocab (v0.1) và Factory nạp/xây dựng Tokenizer đa thế hệ (word | bpe)."""

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tagger_infer.bpe import SubwordBPETokenizer
from tagger_infer.text import NUM_TOKEN, TABLE_TOKEN, tokenize_words

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1


@dataclass(frozen=True, slots=True)
class TokenizerConfig:
    """Cấu hình loại tokenizer (word | bpe), kích thước từ điển và chiều dài tối đa."""

    kind: str = "word"
    max_vocab_size: int = 30000
    min_freq: int = 2
    max_seq_len: int = 256

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "max_vocab_size": self.max_vocab_size,
            "min_freq": self.min_freq,
            "max_seq_len": self.max_seq_len,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TokenizerConfig":
        kind = str(raw.get("kind", "word")).lower()
        if kind not in {"word", "bpe"}:
            raise ValueError(f"Loại tokenizer không hợp lệ: {kind} (chỉ hỗ trợ word | bpe)")
        return cls(
            kind=kind,
            max_vocab_size=int(raw.get("max_vocab_size", 30000)),
            min_freq=int(raw.get("min_freq", 2)),
            max_seq_len=int(raw.get("max_seq_len", 256)),
        )


class WordVocab:
    """Từ điển ánh xạ token âm tiết tiếng Việt sang số nguyên (tương thích ngược v0.1.0)."""

    def __init__(self, token_to_id: dict[str, int], config: TokenizerConfig) -> None:
        if token_to_id.get(PAD_TOKEN) != PAD_ID or token_to_id.get(UNK_TOKEN) != UNK_ID:
            raise ValueError("Từ điển bắt buộc có <pad>=0 và <unk>=1.")
        self._token_to_id = dict(token_to_id)
        self._config = config

    @property
    def kind(self) -> str:
        return "word"

    @property
    def size(self) -> int:
        return len(self._token_to_id)

    @property
    def config(self) -> TokenizerConfig:
        return self._config

    @classmethod
    def build(cls, texts: Iterable[str], config: TokenizerConfig) -> "WordVocab":
        """Xây dựng từ điển từ tập văn bản huấn luyện (luôn giữ <num> và <table>)."""
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(tokenize_words(text))

        token_to_id: dict[str, int] = {
            PAD_TOKEN: PAD_ID,
            UNK_TOKEN: UNK_ID,
            NUM_TOKEN: 2,
            TABLE_TOKEN: 3,
        }
        max_regular = max(0, config.max_vocab_size - len(token_to_id))
        candidates = [
            (tok, freq)
            for tok, freq in counter.items()
            if freq >= config.min_freq and tok not in token_to_id
        ]
        candidates.sort(key=lambda item: (-item[1], item[0]))
        for tok, _ in candidates[:max_regular]:
            token_to_id[tok] = len(token_to_id)
        return cls(token_to_id=token_to_id, config=config)

    def encode(self, text: str, max_seq_len: int | None = None) -> list[int]:
        limit = max_seq_len if max_seq_len is not None else self._config.max_seq_len
        tokens = tokenize_words(text)[:limit]
        if not tokens:
            return [UNK_ID]
        return [self._token_to_id.get(tok, UNK_ID) for tok in tokens]

    def encode_batch_padded(
        self,
        texts: list[str],
        min_len: int = 5,
    ) -> tuple[list[list[int]], list[int]]:
        encoded = [self.encode(text) for text in texts]
        lengths = [len(seq) for seq in encoded]
        target_len = max([min_len, *lengths])
        padded = [seq + [PAD_ID] * (target_len - len(seq)) for seq in encoded]
        return padded, lengths

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "word",
            "config": self._config.to_dict(),
            "token_to_id": self._token_to_id,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "WordVocab":
        config = TokenizerConfig.from_dict(raw["config"])
        mapping = {str(k): int(v) for k, v in raw["token_to_id"].items()}
        return cls(token_to_id=mapping, config=config)

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "WordVocab":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(raw)


TextTokenizer = WordVocab | SubwordBPETokenizer


def build_tokenizer(texts: Iterable[str], config: TokenizerConfig) -> TextTokenizer:
    """Khởi tạo và huấn luyện WordVocab hoặc SubwordBPETokenizer tùy theo config.kind."""
    if config.kind == "bpe":
        return SubwordBPETokenizer.build(
            texts,
            max_vocab_size=config.max_vocab_size,
            min_freq=config.min_freq,
            max_seq_len=config.max_seq_len,
        )
    return WordVocab.build(texts, config)


def load_tokenizer(path: Path) -> TextTokenizer:
    """Đọc vocab.json và tự động khôi phục đúng lớp tokenizer (hỗ trợ cả artifact v0.1.0)."""
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    kind = str(raw.get("kind") or raw.get("config", {}).get("kind", "word")).lower()
    if kind == "bpe":
        return SubwordBPETokenizer.from_dict(raw)
    return WordVocab.from_dict(raw)
