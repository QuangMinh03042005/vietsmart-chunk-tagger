"""Kiểm thử FastAPI endpoints và CLI của package suy luận tagger-infer."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tagger_infer.api.app import create_app
from tagger_infer.artifact import save_artifact
from tagger_infer.cli import main as cli_main
from tagger_infer.models.textcnn import TextCNNClassifier, TextCNNConfig
from tagger_infer.schemas import ArtifactMetadata, LabelSpec, Taxonomy
from tagger_infer.tokenizer import TokenizerConfig, WordVocab


def _create_sample_artifact(art_dir: Path) -> Path:
    taxonomy = Taxonomy(
        version="0.1.0-api",
        labels=(
            LabelSpec(id="phap_luat_hanh_chinh", group="domain", name_vi="Pháp luật"),
            LabelSpec(id="thu_tuc_ho_so", group="function", name_vi="Thủ tục"),
        ),
    )
    vocab = WordVocab.build(
        ["hồ sơ thủ tục hành chính", "pháp luật quy định"],
        TokenizerConfig(max_vocab_size=50, min_freq=1, max_seq_len=32),
    )
    cfg = TextCNNConfig(
        vocab_size=vocab.size,
        num_labels=taxonomy.num_labels,
        embed_dim=16,
        num_filters=8,
    )
    model = TextCNNClassifier(cfg)
    save_artifact(
        art_dir,
        model=model,
        model_config=cfg.to_dict(),
        vocab=vocab,
        taxonomy=taxonomy,
        thresholds={"phap_luat_hanh_chinh": 0.0, "thu_tuc_ho_so": 1.0},
        metadata=ArtifactMetadata(
            model_version="0.1.0-api",
            arch="textcnn",
            trained_at="2026-12-18T00:00:00Z",
        ),
    )
    return art_dir


def test_fastapi_endpoints_work_end_to_end(tmp_path: Path) -> None:
    art_dir = _create_sample_artifact(tmp_path / "artifact")
    app = create_app(artifact_dir=art_dir, device="cpu")

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["model_loaded"] is True

        r_info = client.get("/v1/model-info")
        assert r_info.status_code == 200
        assert r_info.json()["num_labels"] == 2

        r_tag = client.post(
            "/v1/tag",
            json={
                "chunk_id": "chk_01",
                "title": "Nghị định hành chính",
                "section_path": "Điều 5",
                "text": "Hồ sơ thủ tục nộp tại Ủy ban nhân dân.",
            },
        )
        assert r_tag.status_code == 200
        body = r_tag.json()
        assert body["chunk_id"] == "chk_01"
        assert "phap_luat_hanh_chinh" in body["tags"]

        r_batch = client.post(
            "/v1/tag/batch",
            json={
                "chunks": [
                    {"chunk_id": "b1", "text": "Thủ tục hành chính"},
                    {"chunk_id": "b2", "text": "Quy định pháp luật"},
                ]
            },
        )
        assert r_batch.status_code == 200
        assert r_batch.json()["count"] == 2


def test_cli_single_and_batch_jsonl(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    art_dir = _create_sample_artifact(tmp_path / "artifact_cli")
    rc_single = cli_main(
        ["--artifact", str(art_dir), "--device", "cpu", "--text", "Hồ sơ thủ tục hành chính"]
    )
    assert rc_single == 0
    out_single = json.loads(capsys.readouterr().out)
    assert out_single["chunk_id"] == "cli_single"

    in_jsonl = tmp_path / "in.jsonl"
    out_jsonl = tmp_path / "out.jsonl"
    in_jsonl.write_text(
        json.dumps({"chunk_id": "j1", "text": "Thủ tục nộp hồ sơ"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    rc_batch = cli_main(
        [
            "--artifact",
            str(art_dir),
            "--device",
            "cpu",
            "--input-jsonl",
            str(in_jsonl),
            "--output-jsonl",
            str(out_jsonl),
        ]
    )
    assert rc_batch == 0
    lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["chunk_id"] == "j1"
