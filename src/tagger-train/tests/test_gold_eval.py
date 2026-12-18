"""Kiểm thử tính toàn vẹn của bộ Gold eval/rag_gold_v1.jsonl và evaluate_on_gold_jsonl."""

import json
from collections import Counter
from pathlib import Path

from tagger_infer.artifact import save_artifact
from tagger_infer.models.textcnn import TextCNNClassifier, TextCNNConfig
from tagger_infer.schemas import ArtifactMetadata, Taxonomy
from tagger_infer.tokenizer import TokenizerConfig, WordVocab
from tagger_train.rag_eval import evaluate_on_gold_jsonl


def test_rag_gold_v1_integrity_and_label_coverage() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    taxonomy = Taxonomy.from_yaml(repo_root / "configs" / "taxonomy.yaml")
    gold_path = repo_root / "eval" / "rag_gold_v1.jsonl"
    assert gold_path.is_file()

    valid_ids = set(taxonomy.label_ids)
    seen_chunk_ids: set[str] = set()
    label_counts: Counter[str] = Counter()
    kind_counts: Counter[str] = Counter()

    lines = [line for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) >= 120

    for line in lines:
        row = json.loads(line)
        cid = str(row["chunk_id"])
        assert cid and cid not in seen_chunk_ids
        seen_chunk_ids.add(cid)

        assert len(str(row["text"]).strip()) >= 80
        labels = [str(x) for x in row["labels"]]
        assert labels, f"Chunk {cid} không có nhãn Gold"
        assert set(labels).issubset(valid_ids), f"Chunk {cid} có nhãn ngoài taxonomy: {labels}"
        label_counts.update(labels)
        kind_counts[str(row["kind"])] += 1

    # Đảm bảo bao phủ cả PDF pháp luật lẫn HTML Wikipedia và mỗi nhãn có >= 10 mẫu dương
    assert kind_counts["pdf_text"] >= 80
    assert kind_counts["html"] >= 35
    for lid in taxonomy.label_ids:
        assert label_counts[lid] >= 10, (
            f"Nhãn {lid} quá ít mẫu dương trong Gold: {label_counts[lid]}"
        )


def test_evaluate_on_gold_jsonl_reports_overall_and_kind_breakdown(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    taxonomy = Taxonomy.from_yaml(repo_root / "configs" / "taxonomy.yaml")
    gold_path = repo_root / "eval" / "rag_gold_v1.jsonl"

    vocab = WordVocab.build(
        ["luật an ninh mạng quy định xử lý vi phạm", "vắc xin phòng bệnh y tế"],
        TokenizerConfig(max_vocab_size=200, min_freq=1, max_seq_len=64),
    )
    cfg = TextCNNConfig(
        vocab_size=vocab.size,
        num_labels=taxonomy.num_labels,
        embed_dim=16,
        num_filters=8,
    )
    art_dir = tmp_path / "art"
    save_artifact(
        art_dir,
        model=TextCNNClassifier(cfg),
        model_config=cfg.to_dict(),
        vocab=vocab,
        taxonomy=taxonomy,
        thresholds=dict.fromkeys(taxonomy.label_ids, 0.5),
        metadata=ArtifactMetadata(
            model_version="0.1.0-test",
            arch="textcnn",
            trained_at="2026-12-18T00:00:00Z",
        ),
    )

    out_report = tmp_path / "gold_report.json"
    report = evaluate_on_gold_jsonl(art_dir, gold_path, output_report=out_report, device="cpu")
    assert report["total_gold_chunks"] >= 120
    assert "pdf_text" in report["by_document_kind"]
    assert "html" in report["by_document_kind"]
    assert out_report.is_file()
