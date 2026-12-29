"""Kiểm thử v1.1.0: Temperature Scaling, Bounded Thresholds, Mapper & Active Learning."""

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from tagger_infer.artifact import save_artifact
from tagger_infer.models.registry import build_model
from tagger_infer.predictor import ChunkTagger
from tagger_infer.schemas import ArtifactMetadata, LabelSpec, Taxonomy
from tagger_infer.tokenizer import TokenizerConfig, WordVocab
from tagger_train.active_learning import select_uncertain_chunks
from tagger_train.calibration import fit_temperature_scaling, save_calibration, sigmoid_np
from tagger_train.data.mapper import LabelMapper
from tagger_train.metrics import tune_thresholds
from tagger_train.onnx_export import export_artifact_to_onnx


def test_temperature_scaling_reduces_overconfidence_and_ece() -> None:
    rng = np.random.default_rng(7)
    base_logits = rng.normal(loc=-1.0, scale=1.5, size=(400, 4))
    true_probs = sigmoid_np(base_logits)
    y_true = (rng.uniform(size=true_probs.shape) < true_probs).astype(np.float64)

    # Mô phỏng mô hình quá tự tin (nhân logits 4x)
    overconf_logits = base_logits * 4.0
    report = fit_temperature_scaling(overconf_logits, y_true)
    assert report.temperature > 2.0
    assert report.nll_after < report.nll_before
    assert report.ece_after < report.ece_before
    assert report.brier_after < report.brier_before


def test_tune_thresholds_respects_bounds() -> None:
    y_true = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 0]], dtype=np.float64)
    y_prob = np.array(
        [[0.95, 0.1], [0.92, 0.2], [0.90, 0.15], [0.1, 0.99], [0.2, 0.98], [0.05, 0.05]],
        dtype=np.float64,
    )
    tuned = tune_thresholds(
        y_true,
        y_prob,
        ("quy_dinh_nghia_vu", "che_tai_xu_phat"),
        min_threshold=0.25,
        max_threshold=0.68,
    )
    for val in tuned.values():
        assert 0.25 <= val <= 0.68


def test_mapper_strips_exclusion_clause_for_sanctions() -> None:
    taxonomy = Taxonomy.from_yaml(Path("configs/taxonomy.yaml"))
    mapper = LabelMapper(taxonomy)
    labels = mapper.map_chunk(
        title="Luật Hòa giải ở cơ sở",
        section_path="Điều 3. Phạm vi hòa giải ở cơ sở",
        text=(
            "Việc hòa giải được tiến hành đối với mâu thuẫn, trừ các trường hợp "
            "vi phạm pháp luật bị truy cứu trách nhiệm hình sự hoặc bị xử phạt."
        ),
        always_domains=("phap_luat_hanh_chinh",),
    )
    assert "phap_luat_hanh_chinh" in labels
    assert "che_tai_xu_phat" not in labels


def _create_mini_rag_db(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE documents (id TEXT PRIMARY KEY, title TEXT)")
        conn.execute(
            "CREATE TABLE chunks ("
            "id TEXT PRIMARY KEY, document_id TEXT, ordinal INTEGER, "
            "section_path TEXT, text TEXT)"
        )
        conn.executemany(
            "INSERT INTO documents VALUES (?, ?)",
            [("doc_gold", "Luật Gold"), ("doc_new", "Nghị định Mới")],
        )
        conn.executemany(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
            [
                ("c_g1", "doc_gold", 0, "Điều 1", "Nội dung thuộc tài liệu Gold."),
                ("c_g2", "doc_gold", 1, "Điều 2", "Chunk khác cùng tài liệu Gold phải bị loại."),
                ("c_n1", "doc_new", 0, "Điều 1", "Quy định xử phạt hành chính mới."),
                ("c_n2", "doc_new", 1, "Điều 2", "Nội dung văn bản quy phạm pháp luật tiếng Việt."),
            ],
        )
        conn.commit()


def test_calibration_inference_and_active_learning_no_leak(tmp_path: Path) -> None:
    art_dir = tmp_path / "art_cal"
    taxonomy = Taxonomy(
        version="1.1.0-test",
        labels=(
            LabelSpec(id="phap_luat_hanh_chinh", group="domain", name_vi="Pháp luật"),
            LabelSpec(id="che_tai_xu_phat", group="function", name_vi="Chế tài"),
        ),
    )
    vocab = WordVocab.build(
        ["quy định xử phạt hành chính mới"],
        TokenizerConfig(kind="word", min_freq=1, max_seq_len=32),
    )
    cfg: dict[str, Any] = {
        "arch": "bigru_attn",
        "vocab_size": vocab.size,
        "num_labels": taxonomy.num_labels,
        "embed_dim": 16,
        "hidden_dim": 16,
        "num_layers": 1,
        "num_heads": 2,
        "embed_dropout": 0.0,
        "rnn_dropout": 0.0,
        "fc_dropout": 0.0,
        "pad_id": 0,
    }
    model = build_model(cfg)
    model.eval()
    metadata = ArtifactMetadata(
        model_version="1.1.0-test",
        arch="bigru_attn",
        trained_at="2026-12-29T00:00:00+00:00",
        git_sha="v11test",
    )
    save_artifact(
        art_dir,
        model=model,
        model_config=cfg,
        vocab=vocab,
        taxonomy=taxonomy,
        thresholds={"phap_luat_hanh_chinh": 0.5, "che_tai_xu_phat": 0.5},
        metadata=metadata,
    )
    export_artifact_to_onnx(art_dir, quantize_int8=True, opset=17, verify=True)

    # Lưu calibration.json với T = 2.5 và kiểm tra khớp giữa torch & onnx
    cal = fit_temperature_scaling(
        np.array([[3.0, -3.0], [-2.5, 2.5]], dtype=np.float64),
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
    )
    save_calibration(art_dir, cal)

    pt_tagger = ChunkTagger.from_artifact(art_dir, device="cpu", backend="torch")
    onnx_tagger = ChunkTagger.from_artifact(art_dir, device="cpu", backend="onnx")
    assert pt_tagger.temperature == round(cal.temperature, 4)
    assert onnx_tagger.temperature == round(cal.temperature, 4)

    p_pt = {s.label_id: s.probability for s in pt_tagger.predict_one("quy định xử phạt").scores}
    p_ox = {s.label_id: s.probability for s in onnx_tagger.predict_one("quy định xử phạt").scores}
    for lid in p_pt:
        assert abs(p_pt[lid] - p_ox[lid]) <= 1e-3

    # Kiểm thử Active Learning CLI loại trừ TOÀN BỘ document_id của Gold (cả c_g1 và c_g2)
    db_path = tmp_path / "rag.db"
    _create_mini_rag_db(db_path)
    exclude_path = tmp_path / "gold.jsonl"
    exclude_path.write_text(
        json.dumps({"chunk_id": "c_g1", "text": "gold"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    out_path = tmp_path / "candidates.jsonl"
    summary = select_uncertain_chunks(
        art_dir,
        db_path,
        out_path,
        exclude_jsonl=exclude_path,
        n_samples=10,
        focus_labels=("che_tai_xu_phat",),
        device="cpu",
        backend="onnx-int8",
    )
    assert summary["excluded_gold_documents"] == 1
    assert summary["eligible_chunks"] == 2
    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    returned_docs = {r["document_id"] for r in rows}
    assert "doc_gold" not in returned_docs
    assert returned_docs == {"doc_new"}
    assert rows[0]["uncertainty_score"] >= rows[1]["uncertainty_score"]
