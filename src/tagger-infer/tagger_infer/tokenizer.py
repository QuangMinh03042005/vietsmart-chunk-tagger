"""Bộ từ điển và mã hóa chuỗi âm tiết tiếng Việt tự xây dựng từ đầu."""

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tagger_infer.text import tokenize_words

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1


@dataclass(frozen=True, slots=True)
class TokenizerConfig:
    """Cấu hình kích thước từ điển và chiều dài chuỗi tối đa."""

    max_vocab_size: int = 30000
    min_freq: int = 2
    max_seq_len: int = 256

    def to_dict(self) -> dict[str, int]:
        return {
            "max_vocab_size": self.max_vocab_size,
            "min_freq": self.min_freq,
            "max_seq_len": self.max_seq_len,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TokenizerConfig":
        return cls(
            max_vocab_size=int(raw.get("max_vocab_size", 30000)),
            min_freq=int(raw.get("min_freq", 2)),
            max_seq_len=int(raw.get("max_seq_len", 256)),
        )


class WordVocab:
    """Từ điển ánh xạ token tiếng Việt sang số nguyên cho tầng nn.Embedding."""

    def __init__(self, token_to_id: dict[str, int], config: TokenizerConfig) -> None:
        if token_to_id.get(PAD_TOKEN) != PAD_ID or token_to_id.get(UNK_TOKEN) != UNK_ID:
            raise ValueError("Từ điển bắt buộc có <pad>=0 và <unk>=1.")
        self._token_to_id = dict(token_to_id)
        self._config = config

    @property
    def size(self) -> int:
        return len(self._token_to_id)

    @property
    def config(self) -> TokenizerConfig:
        return self._config

    @classmethod
    def build(cls, texts: Iterable[str], config: TokenizerConfig) -> "WordVocab":
        """Xây dựng từ điển từ tập văn bản huấn luyện (chỉ fit trên tập train)."""
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(tokenize_words(text))

        token_to_id: dict[str, int] = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
        max_regular = max(0, config.max_vocab_size - len(token_to_id))
        candidates = [
            (tok, freq)
            for tok, freq in counter.items()
            if freq >= config.min_freq and tok not in token_to_id
        ]
        # Sắp xếp giảm dần theo tần suất, hòa thì theo bảng chữ cái để tái lập 100%
        candidates.sort(key=lambda item: (-item[1], item[0]))
        for tok, _ in candidates[:max_regular]:
            token_to_id[tok] = len(token_to_id)
        return cls(token_to_id=token_to_id, config=config)

    def encode(self, text: str, max_seq_len: int | None = None) -> list[int]:
        """Mã hóa văn bản thành dãy ID cắt theo max_seq_len (luôn có ít nhất 1 token)."""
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
        """Mã hóa và pad động theo chiều dài lớn nhất trong batch (tối thiểu min_len cho Conv1d)."""
        encoded = [self.encode(text) for text in texts]
        lengths = [len(seq) for seq in encoded]
        target_len = max([min_len, *lengths])
        padded = [seq + [PAD_ID] * (target_len - len(seq)) for seq in encoded]
        return padded, lengths

    def to_dict(self) -> dict[str, Any]:
        return {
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
