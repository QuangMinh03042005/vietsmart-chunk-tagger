"""Kiểm thử kiến trúc TextCNNClassifier, tính bất biến với padding và đóng gói artifact."""

from pathlib import Path

import pytest
import torch

from tagger_infer.artifact import load_artifact, save_artifact
from tagger_infer.models.textcnn import TextCNNClassifier, TextCNNConfig
from tagger_infer.predictor import ChunkTagger
from tagger_infer.schemas import ArtifactMetadata, LabelSpec, Taxonomy
from tagger_infer.tokenizer import TokenizerConfig, WordVocab


def _make_dummy_taxonomy() -> Taxonomy:
    return Taxonomy(
        version="0.1.0-test",
        labels=(
            LabelSpec(id="phap_luat_hanh_chinh", group="domain", name_vi="Pháp luật"),
            LabelSpec(id="cong_nghe_an_ninh_mang", group="domain", name_vi="An ninh mạng"),
            LabelSpec(id="quy_dinh_nghia_vu", group="function", name_vi="Quy định"),
        ),
    )


def test_textcnn_forward_handles_short_inputs_and_padding_mask() -> None:
    torch.manual_seed(7)
    cfg = TextCNNConfig(
        vocab_size=50,
        num_labels=3,
        embed_dim=16,
        num_filters=8,
        kernel_sizes=(2, 3, 4, 5),
        embed_dropout=0.0,
        fc_dropout=0.0,
    )
    model = TextCNNClassifier(cfg)
    model.eval()

    # Chuỗi cực ngắn (1 token < max_kernel=5) vẫn forward an toàn
    short_ids = torch.tensor([[5], [12]], dtype=torch.long)
    short_out = model(short_ids)
    assert short_out.shape == (2, 3)

    # Masked Dual Pooling đảm bảo thêm <pad>=0 ở đuôi không làm lệch logits
    seq_a = torch.tensor([[4, 8, 15, 16, 23, 42]], dtype=torch.long)
    seq_a_padded = torch.tensor([[4, 8, 15, 16, 23, 42, 0, 0, 0, 0]], dtype=torch.long)
    with torch.inference_mode():
        logits_a = model(seq_a)
        logits_padded = model(seq_a_padded)
    assert torch.allclose(logits_a, logits_padded, atol=1e-5)


def test_artifact_save_load_and_predictor(tmp_path: Path) -> None:
    taxonomy = _make_dummy_taxonomy()
    vocab = WordVocab.build(
        ["an ninh mạng quy định pháp luật", "bảo vệ hệ thống thông tin"],
        TokenizerConfig(max_vocab_size=100, min_freq=1, max_seq_len=32),
    )
    cfg = TextCNNConfig(
        vocab_size=vocab.size,
        num_labels=taxonomy.num_labels,
        embed_dim=16,
        num_filters=8,
    )
    model = TextCNNClassifier(cfg)
    thresholds = dict.fromkeys(taxonomy.label_ids, 0.45)
    meta = ArtifactMetadata(
        model_version="0.1.0-unit",
        arch="textcnn",
        trained_at="2026-12-18T00:00:00Z",
        git_sha="abc1234",
    )

    art_dir = tmp_path / "art"
    save_artifact(
        art_dir,
        model=model,
        model_config=cfg.to_dict(),
        vocab=vocab,
        taxonomy=taxonomy,
        thresholds=thresholds,
        metadata=meta,
    )

    loaded = load_artifact(art_dir, device="cpu")
    assert loaded.taxonomy.num_labels == 3

    tagger = ChunkTagger.from_artifact(art_dir, device="cpu")
    pred = tagger.predict_one("Quy định về an ninh mạng", title="Luật An ninh mạng", chunk_id="c1")
    assert pred.chunk_id == "c1"
    assert pred.model_version == "0.1.0-unit"
    assert len(pred.scores) == 3

    # Thiếu ngưỡng của nhãn phải báo lỗi ngay lúc save
    with pytest.raises(ValueError, match="Thiếu ngưỡng"):
        save_artifact(
            tmp_path / "bad_art",
            model=model,
            model_config=cfg.to_dict(),
            vocab=vocab,
            taxonomy=taxonomy,
            thresholds={"phap_luat_hanh_chinh": 0.5},
            metadata=meta,
        )
