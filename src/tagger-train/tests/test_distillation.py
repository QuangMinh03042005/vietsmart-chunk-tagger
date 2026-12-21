"""Kiểm thử offline cho Knowledge Distillation (v0.5.0): Loss, Cache Alignment & E2E Pipeline."""

from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizer

from tagger_infer.predictor import ChunkTagger
from tagger_train.config import PipelineConfig
from tagger_train.data.records import LabeledChunk
from tagger_train.losses import AsymmetricLoss, MultiLabelDistillationLoss
from tagger_train.teacher import load_cached_teacher_logits
from tagger_train.trainer import run_distillation_pipeline


def _create_tiny_local_hf_backbone(target_dir: Path) -> Path:
    """Tạo một backbone + tokenizer Hugging Face siêu nhỏ cục bộ để test offline 100%."""
    target_dir.mkdir(parents=True, exist_ok=True)
    tokens = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "luật",
        "hành",
        "chính",
        "quy",
        "định",
        "xử",
        "phạt",
        "tài",
        "ngân",
        "hàng",
        "y",
        "tế",
        "giáo",
        "dục",
        "bảng",
        "số",
        "liệu",
    ]
    vocab_file = target_dir / "vocab.txt"
    vocab_file.write_text("\n".join(tokens) + "\n", encoding="utf-8")

    tokenizer = BertTokenizer(vocab_file=str(vocab_file), do_lower_case=True)
    tokenizer.save_pretrained(str(target_dir))

    config = BertConfig(
        vocab_size=len(tokens),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=128,
    )
    model = BertModel(config)
    model.save_pretrained(str(target_dir))
    return target_dir


def test_multilabel_distillation_loss_math_and_gradients() -> None:
    hard_crit = AsymmetricLoss(gamma_neg=2.0, gamma_pos=1.0, clip=0.05)
    student_logits = torch.tensor([[1.2, -0.8, 0.3], [-0.5, 2.0, -1.1]], requires_grad=True)
    teacher_logits = torch.tensor([[2.5, -2.0, 0.1], [-1.5, 3.0, -2.5]])
    targets = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    # Khi alpha=0.0, KD loss phải trùng khít hard_criterion
    kd_zero = MultiLabelDistillationLoss(hard_crit, alpha=0.0, temperature=2.0)
    loss_zero = kd_zero(student_logits, targets, teacher_logits)
    expected_hard = hard_crit(student_logits, targets)
    assert torch.allclose(loss_zero, expected_hard, atol=1e-6)

    # Khi alpha=1.0 và student == teacher, Bernoulli KL Divergence phải bằng 0.0
    kd_pure = MultiLabelDistillationLoss(
        hard_crit,
        alpha=1.0,
        temperature=1.5,
        scale_by_temp_sq=False,
    )
    loss_same = kd_pure(teacher_logits.clone(), targets, teacher_logits)
    assert torch.allclose(loss_same, torch.tensor(0.0), atol=1e-5)

    # Khi alpha=0.25, T=1.5: loss hữu hạn và truyền gradient bình thường về student_logits
    kd_mix = MultiLabelDistillationLoss(
        hard_crit,
        alpha=0.25,
        temperature=1.5,
        scale_by_temp_sq=False,
    )
    loss_mix = kd_mix(student_logits, targets, teacher_logits)
    assert torch.isfinite(loss_mix)
    loss_mix.backward()
    assert student_logits.grad is not None
    assert torch.isfinite(student_logits.grad).all()
    assert float(student_logits.grad.abs().sum().item()) > 0.0


def test_cached_teacher_logits_alignment_and_missing_id(tmp_path: Path) -> None:
    recs = [
        LabeledChunk("c_1", "d1", "T1", "", "văn bản 1", ("phap_luat_hanh_chinh",), "test"),
        LabeledChunk("c_2", "d2", "T2", "", "văn bản 2", ("y_te_suc_khoe",), "test"),
    ]
    npz_path = tmp_path / "teacher_logits.npz"
    # Lưu ngược thứ tự c_2 rồi c_1 để kiểm tra khả năng tự căn chỉnh theo chunk_id
    np.savez_compressed(
        npz_path,
        chunk_ids=np.asarray(["c_2", "c_1"], dtype=np.str_),
        logits=np.asarray([[10.0, 20.0], [1.0, 2.0]], dtype=np.float32),
    )
    loaded = load_cached_teacher_logits(npz_path, recs, num_labels=2)
    assert np.allclose(loaded[0], [1.0, 2.0])
    assert np.allclose(loaded[1], [10.0, 20.0])

    # Thiếu chunk_id phải báo lỗi ValueError rõ ràng
    bad_recs = [
        *recs,
        LabeledChunk("c_missing", "d3", "T3", "", "văn bản 3", ("y_te_suc_khoe",), "t"),
    ]
    with pytest.raises(ValueError, match="thiếu 1 chunk_id"):
        load_cached_teacher_logits(npz_path, bad_recs, num_labels=2)


def test_end_to_end_offline_distillation_pipeline(tmp_path: Path) -> None:
    tiny_hf_dir = _create_tiny_local_hf_backbone(tmp_path / "tiny_teacher")
    processed_dir = tmp_path / "processed_v05"
    artifact_dir = tmp_path / "artifact_v05"

    cfg_yaml = tmp_path / "kd_smoke.yaml"
    cfg_yaml.write_text(
        f"""
version: "0.5.0-test"
taxonomy_path: "configs/taxonomy.yaml"
processed_dir: "{processed_dir.as_posix()}"

data:
  max_chunk_chars: 1200
  min_chunk_chars: 25
  train_ratio: 0.7
  val_ratio: 0.15
  seed: 42
  table_aug_ratio: 0.10
  sources:
    - kind: "local_jsonl"
      path: "data/fixtures/smoke_chunks.jsonl"

tokenizer:
  kind: "bpe"
  max_vocab_size: 400
  min_freq: 1
  max_seq_len: 96

model:
  arch: "bigru_attn"
  embed_dim: 24
  hidden_dim: 24
  num_layers: 2
  num_heads: 2
  embed_dropout: 0.0
  rnn_dropout: 0.0
  fc_dropout: 0.0

train:
  loss: "asl"
  asl_gamma_neg: 2.0
  asl_gamma_pos: 1.0
  asl_clip: 0.05
  epochs: 2
  warmup_epochs: 1
  batch_size: 4
  lr: 0.003
  weight_decay: 0.005
  max_grad_norm: 1.0
  max_pos_weight: 8.0
  early_stopping_patience: 2
  num_workers: 0
  seed: 42

distill:
  enabled: true
  teacher_model: "{tiny_hf_dir.as_posix()}"
  teacher_max_length: 64
  teacher_epochs: 1
  teacher_batch_size: 4
  teacher_grad_accum: 1
  teacher_lr: 0.0005
  teacher_weight_decay: 0.01
  alpha: 0.60
  temperature: 2.0
  logits_filename: "teacher_logits.npz"
""",
        encoding="utf-8",
    )

    cfg = PipelineConfig.from_yaml(cfg_yaml)
    report = run_distillation_pipeline(
        cfg,
        output_dir=artifact_dir,
        device_name="cpu",
        export_onnx=True,
    )

    assert report["loss"] == "asl+kd"
    assert report["distillation"]["enabled"] is True
    assert (processed_dir / "teacher_logits.npz").is_file()
    assert (artifact_dir / "teacher_logits.npz").is_file()
    assert (artifact_dir / "teacher_report.json").is_file()
    assert (artifact_dir / "model.pt").is_file()
    assert (artifact_dir / "model.onnx").is_file()
    assert (artifact_dir / "model.int8.onnx").is_file()

    # Kiểm tra tagger-infer nạp Student đã chưng cất ở chế độ ONNX INT8 không cần transformers
    tagger = ChunkTagger.from_artifact(artifact_dir, device="cpu", backend="auto")
    assert tagger.backend == "onnx-int8"
    pred = tagger.predict_one(
        "Nghị định quy định xử phạt vi phạm hành chính trong lĩnh vực an ninh mạng.",
        title="Nghị định xử phạt",
        chunk_id="kd_1",
    )
    assert pred.model_version == "0.5.0-test"
    assert len(pred.scores) == 14
