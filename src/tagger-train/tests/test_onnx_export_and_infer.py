"""Kiểm thử xuất ONNX FP32, lượng tử hóa INT8, suy luận đa backend và FastAPI /health."""

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tagger_infer.api.app import create_app
from tagger_infer.artifact import load_artifact, save_artifact
from tagger_infer.models.registry import build_model
from tagger_infer.predictor import ChunkTagger
from tagger_infer.schemas import ArtifactMetadata, LabelSpec, Taxonomy
from tagger_infer.tokenizer import TokenizerConfig, WordVocab
from tagger_train.onnx_export import export_artifact_to_onnx


def _build_mini_artifact(artifact_dir: Path, arch: str) -> Path:
    taxonomy = Taxonomy(
        version="test",
        labels=(
            LabelSpec(id="phap_luat_hanh_chinh", group="domain", name_vi="Pháp luật"),
            LabelSpec(id="dinh_nghia_khai_niem", group="function", name_vi="Định nghĩa"),
            LabelSpec(id="che_tai_xu_ly", group="function", name_vi="Chế tài"),
        ),
    )
    vocab = WordVocab.build(
        [
            "luật hành chính quy định xử phạt vi phạm tại điều khoản này",
            "định nghĩa khái niệm cơ bản về hệ thống tìm kiếm văn bản tiếng việt",
        ],
        TokenizerConfig(kind="word", min_freq=1, max_seq_len=64),
    )

    model_config: dict[str, Any]
    if arch == "textcnn":
        model_config = {
            "arch": "textcnn",
            "vocab_size": vocab.size,
            "num_labels": taxonomy.num_labels,
            "embed_dim": 16,
            "num_filters": 8,
            "kernel_sizes": [2, 3],
            "dropout": 0.0,
            "pad_id": 0,
        }
    elif arch == "bigru_attn":
        model_config = {
            "arch": "bigru_attn",
            "vocab_size": vocab.size,
            "num_labels": taxonomy.num_labels,
            "embed_dim": 16,
            "hidden_dim": 16,
            "num_layers": 2,
            "num_heads": 2,
            "embed_dropout": 0.0,
            "rnn_dropout": 0.0,
            "fc_dropout": 0.0,
            "pad_id": 0,
        }
    elif arch == "transformer":
        model_config = {
            "arch": "transformer",
            "vocab_size": vocab.size,
            "num_labels": taxonomy.num_labels,
            "embed_dim": 16,
            "num_layers": 1,
            "num_heads": 2,
            "ffn_dim": 32,
            "max_len": 64,
            "dropout": 0.0,
            "pad_id": 0,
        }
    else:
        raise ValueError(f"Kiến trúc không hỗ trợ trong test: {arch}")

    model = build_model(model_config)
    model.eval()
    thresholds = dict.fromkeys(taxonomy.label_ids, 0.5)
    metadata = ArtifactMetadata(
        model_version="0.4.0-test",
        arch=arch,
        trained_at="2026-12-21T00:00:00+00:00",
        git_sha="testsha",
        dataset_summary={"sources": ["synthetic"], "train_chunks": 2},
        val_metrics={"macro_f1": 0.8},
        test_metrics={"macro_f1": 0.8},
    )
    save_artifact(
        artifact_dir,
        model=model,
        model_config=model_config,
        vocab=vocab,
        taxonomy=taxonomy,
        thresholds=thresholds,
        metadata=metadata,
    )
    return artifact_dir


@pytest.mark.parametrize("arch", ["textcnn", "bigru_attn", "transformer"])
def test_export_and_infer_all_architectures(tmp_path: Path, arch: str) -> None:
    art_dir = _build_mini_artifact(tmp_path / f"art_{arch}", arch=arch)
    report = export_artifact_to_onnx(art_dir, quantize_int8=True, opset=17, verify=True)

    assert (art_dir / "model.onnx").is_file()
    assert (art_dir / "model.int8.onnx").is_file()
    assert report["max_abs_diff_fp32"] is not None
    assert float(report["max_abs_diff_fp32"]) < 1e-4

    # auto trên CPU phải ưu tiên onnx-int8 và không nạp model.pt
    auto_bundle = load_artifact(art_dir, device="cpu", backend="auto")
    assert auto_bundle.backend == "onnx-int8"
    assert auto_bundle.model is None
    assert auto_bundle.onnx_runner is not None

    # So sánh xác suất dự đoán giữa PyTorch FP32 và ONNX FP32
    pt_tagger = ChunkTagger.from_artifact(art_dir, device="cpu", backend="torch")
    onnx_tagger = ChunkTagger.from_artifact(art_dir, device="cpu", backend="onnx")
    int8_tagger = ChunkTagger.from_artifact(art_dir, device="cpu", backend="onnx-int8")

    sample_text = "luật hành chính quy định xử phạt vi phạm"
    p_pt = pt_tagger.predict_one(sample_text, chunk_id="c1")
    p_onnx = onnx_tagger.predict_one(sample_text, chunk_id="c1")
    p_int8 = int8_tagger.predict_one(sample_text, chunk_id="c1")

    pt_probs = {s.label_id: s.probability for s in p_pt.scores}
    onnx_probs = {s.label_id: s.probability for s in p_onnx.scores}
    for lid in pt_probs:
        assert abs(pt_probs[lid] - onnx_probs[lid]) <= 1e-3

    assert len(p_int8.scores) == 3
    assert int8_tagger.backend == "onnx-int8"


def test_fastapi_exposes_backend_field(tmp_path: Path) -> None:
    art_dir = _build_mini_artifact(tmp_path / "art_api", arch="bigru_attn")
    export_artifact_to_onnx(art_dir, quantize_int8=True, opset=17, verify=True)

    app = create_app(artifact_dir=art_dir, device="cpu", backend="onnx-int8")
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["backend"] == "onnx-int8"

        r_info = client.get("/v1/model-info")
        assert r_info.status_code == 200
        assert r_info.json()["backend"] == "onnx-int8"
