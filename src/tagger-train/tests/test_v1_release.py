"""Kiểm thử phát hành v1.0.0: /v1/taxonomy, TaggerHttpClient và Model Release Bundle (.tar.gz)."""

import hashlib
import json
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tagger_infer.api.app import create_app
from tagger_infer.artifact import save_artifact
from tagger_infer.client import TaggerHttpClient
from tagger_infer.models.registry import build_model
from tagger_infer.predictor import ChunkTagger
from tagger_infer.schemas import ArtifactMetadata, LabelSpec, Taxonomy
from tagger_infer.tokenizer import TokenizerConfig, WordVocab
from tagger_train.onnx_export import export_artifact_to_onnx
from tagger_train.release import package_release_bundle


def _build_release_test_artifact(art_dir: Path) -> Path:
    taxonomy = Taxonomy(
        version="1.0.0-test",
        description="Taxonomy kiểm thử v1.0.0",
        labels=(
            LabelSpec(id="phap_luat_hanh_chinh", group="domain", name_vi="Pháp luật"),
            LabelSpec(id="dinh_nghia_giai_thich", group="function", name_vi="Định nghĩa"),
        ),
    )
    vocab = WordVocab.build(
        ["luật hành chính quy định giải thích từ ngữ"],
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
        model_version="1.0.0-test",
        arch="bigru_attn",
        trained_at="2026-12-22T00:00:00+00:00",
        git_sha="v1test",
        val_metrics={"macro_f1": 0.8},
        test_metrics={"macro_f1": 0.8},
    )
    save_artifact(
        art_dir,
        model=model,
        model_config=cfg,
        vocab=vocab,
        taxonomy=taxonomy,
        thresholds=dict.fromkeys(taxonomy.label_ids, 0.5),
        metadata=metadata,
    )
    export_artifact_to_onnx(art_dir, quantize_int8=True, opset=17, verify=True)
    # Giả lập file training thừa để kiểm tra release bundler có loại bỏ đúng hay không
    (art_dir / "teacher_logits.npz").write_bytes(b"dummy")
    (art_dir / "teacher_report.json").write_text("{}", encoding="utf-8")
    return art_dir


def test_taxonomy_endpoint_and_release_bundle(tmp_path: Path) -> None:
    art_dir = _build_release_test_artifact(tmp_path / "v1_art")

    app = create_app(artifact_dir=art_dir, device="cpu", backend="onnx-int8")
    with TestClient(app) as client:
        r_tax = client.get("/v1/taxonomy")
        assert r_tax.status_code == 200
        body = r_tax.json()
        assert body["version"] == "1.0.0-test"
        assert body["num_labels"] == 2
        assert [item["id"] for item in body["labels"]] == [
            "phap_luat_hanh_chinh",
            "dinh_nghia_giai_thich",
        ]

    archive_path = tmp_path / "dist" / "bundle.tar.gz"
    report = package_release_bundle(art_dir, archive_path)
    assert archive_path.is_file()
    assert "teacher_logits.npz" not in report["included_files"]
    assert "teacher_report.json" not in report["included_files"]
    assert "SHA256SUMS.txt" in report["included_files"]

    extract_dir = tmp_path / "extracted"
    with tarfile.open(archive_path, mode="r:gz") as tar:
        tar.extractall(extract_dir, filter="data")

    unpacked = extract_dir / "v1_art"
    assert not (unpacked / "teacher_logits.npz").exists()

    # Kiểm chứng từng dòng SHA256SUMS.txt khớp chính xác
    for line in (unpacked / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected_hash, rel_name = line.split("  ", maxsplit=1)
        actual_hash = hashlib.sha256((unpacked / rel_name).read_bytes()).hexdigest()
        assert actual_hash == expected_hash

    tagger = ChunkTagger.from_artifact(unpacked, device="cpu", backend="auto")
    assert tagger.backend == "onnx-int8"
    pred = tagger.predict_one("luật hành chính quy định", chunk_id="r1")
    assert pred.model_version == "1.0.0-test"


def test_http_client_calls_and_error_handling() -> None:
    calls: list[tuple[str, str]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            calls.append(("GET", self.path))
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "backend": "onnx"})
            elif self.path == "/v1/taxonomy":
                self._send_json(200, {"num_labels": 14})
            else:
                self._send_json(404, {"detail": "not found"})

        def do_POST(self) -> None:
            calls.append(("POST", self.path))
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/v1/tag":
                self._send_json(200, {"chunk_id": body["chunk_id"], "tags": ["a"]})
            elif self.path == "/v1/tag/batch":
                self._send_json(200, {"count": len(body["chunks"]), "results": []})
            else:
                self._send_json(400, {"detail": "bad request"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = TaggerHttpClient(f"http://127.0.0.1:{port}", timeout=5.0, max_retries=1)
        assert client.health()["status"] == "ok"
        assert client.taxonomy()["num_labels"] == 14
        assert client.tag_one("nội dung", chunk_id="c1")["chunk_id"] == "c1"
        assert client.tag_batch([{"text": "a"}, {"text": "b"}])["count"] == 2
        with pytest.raises(RuntimeError, match="HTTP 404"):
            client.model_info()
    finally:
        server.shutdown()
        server.server_close()
