"""Kiểm thử AsymmetricLoss, tăng cường bảng Markdown và E2E v0.2 so sánh cùng v0.1."""

from pathlib import Path

import torch

from tagger_infer.schemas import Taxonomy
from tagger_infer.tokenizer import TokenizerConfig
from tagger_train.config import (
    DataSectionConfig,
    ModelSectionConfig,
    PipelineConfig,
    SourceSpec,
    TrainSectionConfig,
)
from tagger_train.data.mapper import LabelMapper
from tagger_train.data.records import LabeledChunk
from tagger_train.data.sources import _decode_class_labels
from tagger_train.data.split import augment_train_tables
from tagger_train.losses import AsymmetricLoss
from tagger_train.rag_eval import compare_artifacts_on_gold
from tagger_train.trainer import run_training


class _DummyClassLabel:
    def int2str(self, val: int) -> str:
        return ["Thời sự", "Khoa học", "Sức khỏe"][val]


def test_asymmetric_loss_zeros_easy_negatives_and_keeps_finite_gradients() -> None:
    criterion = AsymmetricLoss(gamma_neg=4.0, gamma_pos=0.0, clip=0.05)

    # Mẫu âm cực dễ (logit = -6.0 -> p ≈ 0.0025 < clip=0.05) phải có loss = 0 và grad = 0
    easy_neg_logits = torch.tensor([[-6.0, -7.0]], requires_grad=True)
    zero_targets = torch.zeros((1, 2), dtype=torch.float32)
    loss_easy = criterion(easy_neg_logits, zero_targets)
    loss_easy.backward()
    assert float(loss_easy.item()) == 0.0
    assert easy_neg_logits.grad is not None
    assert torch.all(easy_neg_logits.grad == 0.0)

    # Mẫu hỗn hợp có cả dương và âm khó phải cho loss dương và gradient hữu hạn
    mixed_logits = torch.tensor([[1.2, -0.5, 0.8]], requires_grad=True)
    mixed_targets = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32)
    loss_mixed = criterion(mixed_logits, mixed_targets)
    loss_mixed.backward()
    assert float(loss_mixed.item()) > 0.0
    assert mixed_logits.grad is not None
    assert torch.isfinite(mixed_logits.grad).all()


def test_class_label_decode_encyclopedic_def_and_table_augmentation() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    taxonomy = Taxonomy.from_yaml(repo_root / "configs" / "taxonomy.yaml")
    mapper = LabelMapper(taxonomy)

    decoded = _decode_class_labels({"label": 1, "text": "AI"}, {"label": _DummyClassLabel()})
    assert decoded["label"] == "Khoa học"

    # Bài báo Khoa học nói về thuật toán/học máy -> cong_nghe_an_ninh_mang
    tech_labels = mapper.map_chunk(
        title="Mô hình mới",
        text="Thuật toán học máy này tối ưu mạng nơ-ron sâu.",
        raw_category=str(decoded["label"]),
    )
    assert "cong_nghe_an_ninh_mang" in tech_labels

    # Đoạn mở đầu Wikipedia định nghĩa khái niệm + bảng 1 cột |---|
    wiki_labels = mapper.map_chunk(
        title="Vắc-xin",
        text="Vắc-xin là một chế phẩm sinh học cung cấp miễn dịch.\n| Vắc-xin |\n|---|\n| Y học |",
        is_lead_encyclopedic=True,
    )
    assert "y_te_suc_khoe" in wiki_labels
    assert "dinh_nghia_giai_thich" in wiki_labels
    assert "bang_bieu_so_lieu" in wiki_labels

    # Tăng cường bảng trên tập train phải gắn nhãn bang_bieu_so_lieu
    base = [
        LabeledChunk(
            chunk_id=f"c{i}",
            document_id=f"d{i}",
            title="Học máy",
            section_path="Tổng quan",
            text="Học máy xây dựng thuật toán từ dữ liệu huấn luyện. Mạng thần kinh học đặc trưng.",
            labels=("cong_nghe_an_ninh_mang",),
        )
        for i in range(4)
    ]
    aug = augment_train_tables(base, taxonomy, ratio=0.5, seed=7)
    assert len(aug) == 6
    added = aug[4:]
    assert all("bang_bieu_so_lieu" in rec.labels for rec in added)
    assert all("|---|" in rec.text for rec in added)


def test_v01_and_v02_train_and_compare_gold_side_by_side(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    fixture_jsonl = repo_root / "data" / "fixtures" / "smoke_chunks.jsonl"
    taxonomy_yaml = repo_root / "configs" / "taxonomy.yaml"
    gold_jsonl = repo_root / "eval" / "rag_gold_v1.jsonl"

    data_cfg = DataSectionConfig(
        max_chunk_chars=1200,
        min_chunk_chars=20,
        train_ratio=0.7,
        val_ratio=0.15,
        seed=42,
        sources=(SourceSpec(kind="local_jsonl", path=str(fixture_jsonl)),),
        table_aug_ratio=0.15,
    )

    cfg_v01 = PipelineConfig(
        version="0.1.0-cmp",
        taxonomy_path=taxonomy_yaml,
        processed_dir=tmp_path / "proc_v01",
        data=data_cfg,
        tokenizer=TokenizerConfig(kind="word", max_vocab_size=500, min_freq=1, max_seq_len=96),
        model=ModelSectionConfig(arch="textcnn", embed_dim=24, num_filters=12, kernel_sizes=(2, 3)),
        train=TrainSectionConfig(loss="bce", epochs=2, warmup_epochs=0, batch_size=8, seed=42),
    )
    cfg_v02 = PipelineConfig(
        version="0.2.0-cmp",
        taxonomy_path=taxonomy_yaml,
        processed_dir=tmp_path / "proc_v02",
        data=data_cfg,
        tokenizer=TokenizerConfig(kind="bpe", max_vocab_size=300, min_freq=1, max_seq_len=120),
        model=ModelSectionConfig(
            arch="bigru_attn",
            embed_dim=24,
            hidden_dim=24,
            num_layers=2,
            num_heads=2,
        ),
        train=TrainSectionConfig(loss="asl", epochs=2, warmup_epochs=1, batch_size=8, seed=42),
    )

    art_v01 = tmp_path / "art_v01"
    art_v02 = tmp_path / "art_v02"
    run_training(cfg_v01, output_dir=art_v01, device_name="cpu")
    run_training(cfg_v02, output_dir=art_v02, device_name="cpu")

    cmp_out = tmp_path / "cmp.json"
    cmp_report = compare_artifacts_on_gold(
        [art_v01, art_v02],
        gold_jsonl,
        output_report=cmp_out,
        device="cpu",
    )
    assert len(cmp_report["models"]) == 2
    assert cmp_report["models"][0]["model_version"] == "0.1.0-cmp"
    assert cmp_report["models"][1]["model_version"] == "0.2.0-cmp"
    assert cmp_out.is_file()
