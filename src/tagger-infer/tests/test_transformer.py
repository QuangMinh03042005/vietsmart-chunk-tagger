"""Kiểm thử kiến trúc Vanilla Mini TransformerClassifier và tương thích artifact v0.3."""

from pathlib import Path

import torch

from tagger_infer.artifact import save_artifact
from tagger_infer.bpe import PAD_ID, SubwordBPETokenizer
from tagger_infer.models.transformer import TransformerClassifier, TransformerConfig
from tagger_infer.predictor import ChunkTagger
from tagger_infer.schemas import ArtifactMetadata, LabelSpec, Taxonomy


def test_transformer_handles_short_sequences_and_is_padding_invariant() -> None:
    torch.manual_seed(23)
    cfg = TransformerConfig(
        vocab_size=80,
        num_labels=4,
        d_model=32,
        num_heads=4,
        num_layers=2,
        ffn_dim=64,
        max_pos_len=64,
        dropout=0.0,
        fc_dropout=0.0,
        pad_id=PAD_ID,
    )
    model = TransformerClassifier(cfg)
    model.eval()

    # Chuỗi cực ngắn (1 token) và chuỗi toàn <pad> vẫn forward an toàn không NaN
    short_in = torch.tensor([[7], [0]], dtype=torch.long)
    with torch.inference_mode():
        short_out = model(short_in)
    assert short_out.shape == (2, 4)
    assert torch.isfinite(short_out).all()

    # Bất biến toán học tuyệt đối khi thêm <pad>=0 vào cuối chuỗi
    seq = torch.tensor([[4, 12, 19, 25, 31]], dtype=torch.long)
    seq_padded = torch.tensor([[4, 12, 19, 25, 31, 0, 0, 0, 0, 0]], dtype=torch.long)
    with torch.inference_mode():
        out_clean = model(seq)
        out_padded = model(seq_padded)
    assert torch.allclose(out_clean, out_padded, atol=1e-5)


def test_transformer_bpe_artifact_roundtrip(tmp_path: Path) -> None:
    taxonomy = Taxonomy(
        version="0.3.0-unit",
        labels=(
            LabelSpec(id="phap_luat_hanh_chinh", group="domain", name_vi="Pháp luật"),
            LabelSpec(id="dinh_nghia_giai_thich", group="function", name_vi="Định nghĩa"),
        ),
    )
    tok = SubwordBPETokenizer.build(
        ["luật giá giải thích từ ngữ", "bình ổn giá là việc cơ quan nhà nước"],
        max_vocab_size=90,
        min_freq=1,
        max_seq_len=64,
    )
    cfg = TransformerConfig(
        vocab_size=tok.size,
        num_labels=2,
        d_model=32,
        num_heads=4,
        num_layers=2,
        ffn_dim=64,
    )
    art_dir = tmp_path / "v03_art"
    save_artifact(
        art_dir,
        model=TransformerClassifier(cfg),
        model_config=cfg.to_dict(),
        vocab=tok,
        taxonomy=taxonomy,
        thresholds={"phap_luat_hanh_chinh": 0.4, "dinh_nghia_giai_thich": 0.5},
        metadata=ArtifactMetadata(
            model_version="0.3.0-unit",
            arch="transformer",
            trained_at="2026-12-20T00:00:00Z",
        ),
    )

    tagger = ChunkTagger.from_artifact(art_dir, device="cpu")
    pred = tagger.predict_one("Bình ổn giá theo Luật Giá.", chunk_id="tr_1")
    assert pred.model_version == "0.3.0-unit"
    assert len(pred.scores) == 2
