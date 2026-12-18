"""Kiểm thử E2E vòng lặp huấn luyện PyTorch, xuất artifact và đánh giá trên SQLite rag.db."""

import json
import sqlite3
from pathlib import Path

from tagger_infer.predictor import ChunkTagger
from tagger_infer.tokenizer import TokenizerConfig
from tagger_train.config import (
    DataSectionConfig,
    ModelSectionConfig,
    PipelineConfig,
    SourceSpec,
    TrainSectionConfig,
)
from tagger_train.rag_eval import evaluate_on_rag_db, export_rag_sample_for_labeling
from tagger_train.trainer import run_training


def _create_mock_rag_db(db_path: Path) -> Path:
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE documents (
              id TEXT PRIMARY KEY,
              title TEXT NOT NULL
            );
            CREATE TABLE chunks (
              id TEXT PRIMARY KEY,
              document_id TEXT NOT NULL,
              ordinal INTEGER NOT NULL,
              text TEXT NOT NULL,
              section_path TEXT NOT NULL
            );
            """
        )
        conn.execute(
            "INSERT INTO documents (id, title) VALUES (?, ?)",
            ("doc1", "Luật An ninh mạng số 24/2018/QH14"),
        )
        conn.execute(
            """
            INSERT INTO chunks (id, document_id, ordinal, text, section_path)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                "chk_rag_1",
                "doc1",
                0,
                "Giải thích từ ngữ về an ninh mạng và bảo vệ dữ liệu cá nhân trên không gian mạng.",
                "Chương I > Điều 2",
            ),
        )
        conn.execute(
            """
            INSERT INTO chunks (id, document_id, ordinal, text, section_path)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                "chk_rag_2",
                "doc1",
                1,
                "Xử lý vi phạm an ninh mạng: Phạt tiền từ 50 triệu đồng đối với hành vi tấn công.",
                "Chương VI > Điều 42",
            ),
        )
    return db_path


def test_full_training_and_rag_db_evaluation_e2e(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    fixture_jsonl = repo_root / "data" / "fixtures" / "smoke_chunks.jsonl"
    taxonomy_yaml = repo_root / "configs" / "taxonomy.yaml"

    cfg = PipelineConfig(
        version="0.1.0-e2e",
        taxonomy_path=taxonomy_yaml,
        processed_dir=tmp_path / "processed",
        data=DataSectionConfig(
            max_chunk_chars=1200,
            min_chunk_chars=20,
            train_ratio=0.7,
            val_ratio=0.15,
            seed=42,
            sources=(SourceSpec(kind="local_jsonl", path=str(fixture_jsonl)),),
        ),
        tokenizer=TokenizerConfig(max_vocab_size=2000, min_freq=1, max_seq_len=96),
        model=ModelSectionConfig(
            arch="textcnn",
            embed_dim=32,
            num_filters=16,
            kernel_sizes=(2, 3, 4),
            embed_dropout=0.1,
            fc_dropout=0.1,
        ),
        train=TrainSectionConfig(
            epochs=3,
            batch_size=8,
            lr=0.005,
            early_stopping_patience=3,
            seed=42,
        ),
    )

    art_dir = tmp_path / "artifacts" / "v0.1.0-e2e"
    train_report = run_training(cfg, output_dir=art_dir, device_name="cpu")
    assert "macro_f1" in train_report["test_metrics"]
    assert (art_dir / "model.pt").is_file()
    assert (art_dir / "thresholds.json").is_file()

    # Nạp lại bằng package inference độc lập
    tagger = ChunkTagger.from_artifact(art_dir, device="cpu")
    pred = tagger.predict_one("Phạt tiền từ 20 triệu đồng do vi phạm an ninh mạng.")
    assert pred.model_version == "0.1.0-e2e"

    # Đánh giá trên SQLite rag.db kèm tập gold mẫu
    mock_db = _create_mock_rag_db(tmp_path / "mock_rag.db")
    sampled_path = tmp_path / "sample.jsonl"
    exported = export_rag_sample_for_labeling(mock_db, sampled_path, n_samples=2)
    assert exported == 2

    gold_path = tmp_path / "gold.jsonl"
    gold_path.write_text(
        json.dumps(
            {
                "chunk_id": "chk_rag_1",
                "labels": ["cong_nghe_an_ninh_mang", "dinh_nghia_giai_thich"],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    eval_report_path = tmp_path / "rag_eval.json"
    rag_report = evaluate_on_rag_db(
        art_dir,
        mock_db,
        output_report=eval_report_path,
        gold_jsonl=gold_path,
        device="cpu",
    )
    assert rag_report["total_chunks_evaluated"] == 2
    assert rag_report["gold_evaluation"]["evaluated_gold_chunks"] == 1
