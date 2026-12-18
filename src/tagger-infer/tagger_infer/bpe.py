"""Bộ Subword BPE Tokenizer thuần Python tự xây dựng từ đầu (0 thư viện ngoài)."""

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tagger_infer.text import NUM_TOKEN, TABLE_TOKEN, tokenize_words

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
WORD_END = "</w>"

PAD_ID = 0
UNK_ID = 1
NUM_ID = 2
TABLE_ID = 3

RESERVED_TOKENS: tuple[tuple[str, int], ...] = (
    (PAD_TOKEN, PAD_ID),
    (UNK_TOKEN, UNK_ID),
    (NUM_TOKEN, NUM_ID),
    (TABLE_TOKEN, TABLE_ID),
)
ATOMIC_SPECIALS = {PAD_TOKEN, UNK_TOKEN, NUM_TOKEN, TABLE_TOKEN}


def _word_to_chars(word: str) -> tuple[str, ...]:
    if len(word) == 1:
        return (f"{word}{WORD_END}",)
    return (*tuple(word[:-1]), f"{word[-1]}{WORD_END}")


def _merge_pair_in_seq(seq: tuple[str, ...], pair: tuple[str, str], merged: str) -> tuple[str, ...]:
    out: list[str] = []
    idx = 0
    n = len(seq)
    a, b = pair
    while idx < n:
        if idx < n - 1 and seq[idx] == a and seq[idx + 1] == b:
            out.append(merged)
            idx += 2
        else:
            out.append(seq[idx])
            idx += 1
    return tuple(out)


class SubwordBPETokenizer:
    """Bộ tách từ con BPE học từ đầu giúp giảm tỷ lệ OOV (<unk>) về sát 0%."""

    def __init__(
        self,
        token_to_id: dict[str, int],
        merges: list[tuple[str, str]],
        config_dict: dict[str, Any],
    ) -> None:
        for tok, expected_id in RESERVED_TOKENS:
            if token_to_id.get(tok) != expected_id:
                raise ValueError(f"BPE bắt buộc ghim {tok}={expected_id}.")
        self._token_to_id = dict(token_to_id)
        self._merges = list(merges)
        self._merge_ranks = {pair: rank for rank, pair in enumerate(self._merges)}
        self._config_dict = dict(config_dict)
        self._max_seq_len = int(config_dict.get("max_seq_len", 320))
        self._word_cache: dict[str, tuple[int, ...]] = {
            NUM_TOKEN: (NUM_ID,),
            TABLE_TOKEN: (TABLE_ID,),
        }

    @property
    def kind(self) -> str:
        return "bpe"

    @property
    def size(self) -> int:
        return len(self._token_to_id)

    @property
    def max_seq_len(self) -> int:
        return self._max_seq_len

    @classmethod
    def build(
        cls,
        texts: Iterable[str],
        *,
        max_vocab_size: int = 12000,
        min_freq: int = 2,
        max_seq_len: int = 320,
    ) -> "SubwordBPETokenizer":
        """Huấn luyện quy tắc gộp cặp ký tự BPE trực tiếp trên bảng tần suất từ."""
        word_counts: Counter[str] = Counter()
        for text in texts:
            for tok in tokenize_words(text):
                if tok not in ATOMIC_SPECIALS:
                    word_counts[tok] += 1

        token_to_id: dict[str, int] = dict(RESERVED_TOKENS)
        char_counts: Counter[str] = Counter()
        vocab_words: list[tuple[tuple[str, ...], int]] = []

        for word, freq in word_counts.items():
            symbols = _word_to_chars(word)
            for sym in symbols:
                char_counts[sym] += freq
            if freq >= min_freq:
                vocab_words.append((symbols, freq))

        # Nạp toàn bộ ký tự cơ sở xuất hiện trong tập train (sắp xếp tất định)
        base_chars = sorted(char_counts.items(), key=lambda item: (-item[1], item[0]))
        for sym, _ in base_chars:
            if len(token_to_id) >= max_vocab_size:
                break
            if sym not in token_to_id:
                token_to_id[sym] = len(token_to_id)

        merges: list[tuple[str, str]] = []
        while len(token_to_id) < max_vocab_size and vocab_words:
            pair_counts: Counter[tuple[str, str]] = Counter()
            for seq, freq in vocab_words:
                if len(seq) < 2:
                    continue
                for i in range(len(seq) - 1):
                    pair_counts[(seq[i], seq[i + 1])] += freq

            if not pair_counts:
                break
            # Chọn cặp có tần suất cao nhất, hòa thì theo thứ tự từ điển để tái lập 100%
            best_pair, best_freq = min(
                pair_counts.items(),
                key=lambda item: (-item[1], item[0]),
            )
            if best_freq < min_freq:
                break

            merged_tok = best_pair[0] + best_pair[1]
            merges.append(best_pair)
            if merged_tok not in token_to_id:
                token_to_id[merged_tok] = len(token_to_id)

            a, b = best_pair
            vocab_words = [
                (
                    _merge_pair_in_seq(seq, best_pair, merged_tok)
                    if (a in seq and b in seq)
                    else seq,
                    freq,
                )
                for seq, freq in vocab_words
            ]

        cfg_dict: dict[str, Any] = {
            "kind": "bpe",
            "max_vocab_size": max_vocab_size,
            "min_freq": min_freq,
            "max_seq_len": max_seq_len,
        }
        return cls(token_to_id=token_to_id, merges=merges, config_dict=cfg_dict)

    def _encode_word(self, word: str) -> tuple[int, ...]:
        cached = self._word_cache.get(word)
        if cached is not None:
            return cached

        seq = _word_to_chars(word)
        while len(seq) >= 2:
            best_rank = 1_000_000_000
            best_pair: tuple[str, str] | None = None
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                rank = self._merge_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            seq = _merge_pair_in_seq(seq, best_pair, best_pair[0] + best_pair[1])

        ids = tuple(self._token_to_id.get(sym, UNK_ID) for sym in seq)
        if len(self._word_cache) < 100_000:
            self._word_cache[word] = ids
        return ids

    def encode(self, text: str, max_seq_len: int | None = None) -> list[int]:
        limit = max_seq_len if max_seq_len is not None else self._max_seq_len
        words = tokenize_words(text)
        if not words:
            return [UNK_ID]

        out_ids: list[int] = []
        for word in words:
            piece_ids = self._encode_word(word)
            remaining = limit - len(out_ids)
            if remaining <= 0:
                break
            out_ids.extend(piece_ids[:remaining])
        return out_ids or [UNK_ID]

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
            "kind": "bpe",
            "config": self._config_dict,
            "token_to_id": self._token_to_id,
            "merges": [[a, b] for a, b in self._merges],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SubwordBPETokenizer":
        mapping = {str(k): int(v) for k, v in raw["token_to_id"].items()}
        merges = [(str(pair[0]), str(pair[1])) for pair in raw.get("merges", [])]
        cfg_dict = dict(raw.get("config", {}))
        cfg_dict["kind"] = "bpe"
        return cls(token_to_id=mapping, merges=merges, config_dict=cfg_dict)

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "SubwordBPETokenizer":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(raw)
