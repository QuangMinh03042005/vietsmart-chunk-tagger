"""Kiểm thử SubwordBPETokenizer, BiGRUAttentionClassifier và tương thích đa thế hệ artifact."""

from pathlib import Path

import torch

from tagger_infer.artifact import save_artifact
from tagger_infer.bpe import NUM_ID, PAD_ID, TABLE_ID, UNK_ID, SubwordBPETokenizer
from tagger_infer.models.bigru_attn import BiGRUAttentionClassifier, BiGRUAttentionConfig
from tagger_infer.predictor import ChunkTagger
from tagger_infer.schemas import ArtifactMetadata, LabelSpec, Taxonomy
from tagger_infer.tokenizer import TokenizerConfig, build_tokenizer, load_tokenizer


def test_subword_bpe_pins_specials_and_decomposes_unseen_words(tmp_path: Path) -> None:
    corpus = [
        "học máy và học sâu sử dụng mạng thần kinh nhân tạo",
        "học máy xử lý dữ liệu lớn bằng thuật toán python",
        "bảng số liệu 2026:\n| Tiêu đề |\n|---|\n| Giá trị 100 |",
    ] * 3
    cfg = TokenizerConfig(kind="bpe", max_vocab_size=120, min_freq=2, max_seq_len=64)
    tok = build_tokenizer(corpus, cfg)
    assert isinstance(tok, SubwordBPETokenizer)
    assert tok.kind == "bpe"

    # Kiểm tra cả bảng 1 cột |---| lẫn chữ số đều ánh xạ đúng về ID ghim cứng
    table_ids = tok.encode("| Thông tin |\n|---|\n| Năm 2026 |")
    assert TABLE_ID in table_ids
    assert NUM_ID in table_ids

    # Từ ghép mới có chung gốc ký tự "python" -> tách thành subword đã biết thay vì toàn <unk>
    unseen_ids = tok.encode("pythonista")
    assert any(tid != UNK_ID for tid in unseen_ids)

    path = tmp_path / "vocab.json"
    tok.save(path)
    reloaded = load_tokenizer(path)
    assert reloaded.kind == "bpe"
    assert reloaded.encode("học máy pythonista") == tok.encode("học máy pythonista")


def test_bigru_attention_handles_short_sequences_and_is_padding_invariant() -> None:
    torch.manual_seed(19)
    cfg = BiGRUAttentionConfig(
        vocab_size=80,
        num_labels=4,
        embed_dim=24,
        hidden_dim=20,
        num_layers=2,
        num_heads=4,
        embed_dropout=0.0,
        rnn_dropout=0.0,
        fc_dropout=0.0,
        pad_id=PAD_ID,
    )
    model = BiGRUAttentionClassifier(cfg)
    model.eval()

    # Chuỗi 1 token và chuỗi toàn <pad> vẫn forward an toàn không lỗi
    short_in = torch.tensor([[9], [0]], dtype=torch.long)
    with torch.inference_mode():
        short_out = model(short_in)
    assert short_out.shape == (2, 4)
    assert torch.isfinite(short_out).all()

    # Bất biến toán học tuyệt đối khi thêm <pad>=0 vào cuối chuỗi
    seq = torch.tensor([[5, 11, 23, 37, 41, 59]], dtype=torch.long)
    seq_padded = torch.tensor([[5, 11, 23, 37, 41, 59, 0, 0, 0, 0, 0, 0]], dtype=torch.long)
    with torch.inference_mode():
        out_clean = model(seq)
        out_padded = model(seq_padded)
    assert torch.allclose(out_clean, out_padded, atol=1e-5)


def test_bigru_bpe_artifact_roundtrip(tmp_path: Path) -> None:
    taxonomy = Taxonomy(
        version="0.2.0-unit",
        labels=(
            LabelSpec(id="cong_nghe_an_ninh_mang", group="domain", name_vi="Công nghệ"),
            LabelSpec(id="dinh_nghia_giai_thich", group="function", name_vi="Định nghĩa"),
        ),
    )
    tok = SubwordBPETokenizer.build(
        ["trí tuệ nhân tạo và học máy", "blockchain là cơ chế đồng thuận phân tán"],
        max_vocab_size=90,
        min_freq=1,
        max_seq_len=64,
    )
    cfg = BiGRUAttentionConfig(
        vocab_size=tok.size,
        num_labels=2,
        embed_dim=16,
        hidden_dim=16,
        num_layers=1,
        num_heads=2,
    )
    art_dir = tmp_path / "v02_art"
    save_artifact(
        art_dir,
        model=BiGRUAttentionClassifier(cfg),
        model_config=cfg.to_dict(),
        vocab=tok,
        taxonomy=taxonomy,
        thresholds={"cong_nghe_an_ninh_mang": 0.4, "dinh_nghia_giai_thich": 0.5},
        metadata=ArtifactMetadata(
            model_version="0.2.0-unit",
            arch="bigru_attn",
            trained_at="2026-12-18T00:00:00Z",
        ),
    )

    tagger = ChunkTagger.from_artifact(art_dir, device="cpu")
    pred = tagger.predict_one("Học máy là một lĩnh vực của trí tuệ nhân tạo.", chunk_id="bpe_1")
    assert pred.model_version == "0.2.0-unit"
    assert len(pred.scores) == 2
