"""Kiểm thử chuẩn hóa văn bản tiếng Việt và từ điển WordVocab."""

from pathlib import Path

from tagger_infer.text import NUM_TOKEN, TABLE_TOKEN, format_chunk_input, tokenize_words
from tagger_infer.tokenizer import PAD_ID, UNK_ID, TokenizerConfig, WordVocab


def test_format_chunk_input_matches_rag_convention() -> None:
    out = format_chunk_input("Nội dung điều khoản", title="Luật Giá", section_path="Điều 4")
    assert out == "Luật Giá | Điều 4\nNội dung điều khoản"
    assert format_chunk_input("Chỉ có nội dung") == "Chỉ có nội dung"


def test_tokenize_words_preserves_vietnamese_and_special_tokens() -> None:
    sample = "Phạt tiền 50.000.000 đồng:\n| Mức | Phạt |\n|---|---|\n| 1 | 20% |"
    tokens = tokenize_words(sample)
    assert "phạt" in tokens
    assert "đồng" in tokens
    assert NUM_TOKEN in tokens
    assert TABLE_TOKEN in tokens


def test_word_vocab_build_encode_and_roundtrip(tmp_path: Path) -> None:
    texts = [
        "an ninh mạng bảo vệ dữ liệu cá nhân",
        "an ninh mạng và hệ thống thông tin",
        "dữ liệu cá nhân trên không gian mạng",
    ]
    cfg = TokenizerConfig(max_vocab_size=20, min_freq=2, max_seq_len=6)
    vocab = WordVocab.build(texts, cfg)

    encoded = vocab.encode("an ninh mạng bảo vệ từ_lạ_chưa_gặp thêm token dài")
    assert len(encoded) == 6
    assert UNK_ID in encoded

    padded, lengths = vocab.encode_batch_padded(["an ninh", "dữ liệu cá nhân"], min_len=5)
    assert lengths == [2, 4]
    assert len(padded[0]) == 5
    assert padded[0][-1] == PAD_ID

    vocab_path = tmp_path / "vocab.json"
    vocab.save(vocab_path)
    reloaded = WordVocab.load(vocab_path)
    assert reloaded.size == vocab.size
    assert reloaded.encode("an ninh mạng") == vocab.encode("an ninh mạng")
