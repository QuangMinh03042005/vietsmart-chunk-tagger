# vietsmart-chunk-tagger

[![CI](https://github.com/QuangMinh03042005/vietsmart-chunk-tagger/actions/workflows/ci.yml/badge.svg)][ci]
[![Release](https://img.shields.io/github/v/release/QuangMinh03042005/vietsmart-chunk-tagger?label=release)][release]
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-INT8%20CPU-005CED)](https://onnxruntime.ai/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)][license]

Hệ thống Deep Learning **PyTorch** gán nhãn đa nhãn (14 nhãn: 8 `domain` + 6 `function`) cho chunk văn bản tiếng Việt của [`vietsmart-rag`](https://github.com/QuangMinh03042005/vietsmart-rag) — thiết kế **tách rời hoàn toàn** giữa Training (`tagger-train`) và Production Inference (`tagger-infer`: SDK, CLI, FastAPI, Docker, ONNX Runtime).

> **Điểm nổi bật kỹ thuật (`v1.1.0`):**
> - **All-Time Champion `v1.1.0` (`11.04 MB` INT8)**: `BiGRU-Attention` (3.4M tham số) + Balanced Bernoulli KL KD từ `XLM-RoBERTa-base` (278M) + Temperature Scaling (`ECE`: `0.0983 → 0.0238`, **giảm 4.1×**!) + Bounded Thresholds — đạt **`Macro-F1 = 0.7756`**, **`Micro-F1 = 0.8189`**, **`mAP = 0.8240`**, **`Hamming Loss = 0.0694`** trên Gold Benchmark độc lập (0 rò rỉ dữ liệu).
> - **Suy luận CPU tốc độ cao, 0 thư viện Hugging Face**: `ONNX INT8` (`11.04 MB`, parity `1.2e-6`, ΔF1 = `0.0000`) đạt **`11.43 ms/chunk`** (`batch=1`, tăng tốc **`3.60×`**) và **`5.64 ms/chunk`** (`batch=64`, **`177.3 chunks/sec`**).
> - **Đánh giá thực tế read-only trên 5.234 chunks thật** của `vietsmart-rag/data/rag-core/rag.db`: độ phủ **99.14%** (`zero_tag_rate = 0.0086`, trung bình `2.41` nhãn/chunk).
> - **Kỹ thuật chuẩn Production**: `uv` workspace tách package, `basedpyright` **0 lỗi**, `ruff` sạch, **36 tests offline**, Docker multi-stage non-root, CI tự động kiểm tra image sạch 0 thư viện training, Active Learning CLI (`select-uncertain`).

---

## 1. Kết Quả Thực Đo (Gold Benchmark `eval/rag_gold_v1.jsonl` — 142 chunks)

| Phiên bản | Kiến trúc / Cải tiến chính | Kích thước | Macro-F1 | Micro-F1 | mAP | `pdf_text` μF1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `v0.1.0` | `WordVocab` + `TextCNN` + `BCE` | ~12 MB | `0.5980` | `0.6456` | `0.6636` | `0.7179` |
| `v0.2.0` | `SubwordBPE` + `BiGRU-Attn` + `ASL` (3 nguồn HF) | 13.2 MB | `0.7570` | `0.7323` | `0.8087` | `0.7253` |
| `v0.3.0` | `Mini Transformer` (2-layer Pre-LN) + `always_domains` | ~10 MB | `0.7041` | `0.7923` | `0.7998` | `0.8076` |
| `v0.3.1` | Controlled Ablation: `BiGRU-Attn` + data sạch `v0.3` | 11.0 MB | `0.7672` | **`0.8134`** | `0.8147` | `0.8251` |
| `v0.5.0` | KD `XLM-R` → `BiGRU-Attn` (`T²·BCE`, lệch thang đo) | 11.0 MB | `0.7602` | `0.8011` | `0.8175` | `0.8112` |
| `v0.5.1` *(Teacher)* | `FacebookAI/xlm-roberta-base` (278M params) | ~1,100 MB | `0.7732` | `0.8214` | `0.8158` | — |
| `v0.5.1` *(Student)* | KD `XLM-R` → `BiGRU-Attn` (Balanced Bernoulli KL) | 11.0 MB | `0.7753` | `0.8101` | `0.8193` | `0.8268` |
| `v1.1.0` *(Teacher)* | `FacebookAI/xlm-roberta-base` (278M, data v1.1) | ~1,100 MB | `0.7898` | `0.8353` | `0.8336` | — |
| **`v1.1.0` *(Champion)*** | **KD + Temp Scaling (`ECE 0.024`) + Threshold Cap** | **11.0 MB** | **`0.7756`** | **`0.8189`** | **`0.8240`** | **`0.8317`** |

![Tiến hóa chất lượng Model](docs/figures/version_progression.svg)

![Benchmark CPU Inference](docs/figures/cpu_benchmark.svg)

> Xem phân tích ablation, debug toán học KD `v0.5.0 → v0.5.1` và **Error Analysis mẫu thật** tại [docs/experiments.md](docs/experiments.md).

---

## 2. Chạy Thử Trong 30 Giây (Quickstart)

### Cách A — Tải Model Release Bundle & Chạy Docker API

```powershell
# 1. Tải & giải nén Champion v1.1.0 từ GitHub Release v1.1.0 (hoặc copy vào artifacts/v1.1.0)
curl -L -o vietsmart-chunk-tagger-v1.1.0.tar.gz `
  https://github.com/QuangMinh03042005/vietsmart-chunk-tagger/releases/download/v1.1.0/vietsmart-chunk-tagger-v1.1.0.tar.gz
mkdir artifacts && tar -xzf vietsmart-chunk-tagger-v1.1.0.tar.gz -C artifacts

# 2. Khởi chạy FastAPI Microservice bằng Docker (cổng 8002, backend=onnx)
Copy-Item .env.example .env
docker compose up -d --build
```

### Cách B — Chạy Local bằng `uv`

```powershell
uv sync --all-packages --all-extras --group dev
$env:TAGGER_ARTIFACT_DIR="artifacts/v0.5.1"
$env:TAGGER_BACKEND="onnx"   # onnx (bs=1) | onnx-int8 (11MB) | torch (bs=64)
uv run tagger-api            # Swagger UI: http://127.0.0.1:8002/docs
```

### Ví dụ Gọi API `/v1/tag` & Kết Quả Thực Tế

```bash
curl -s -X POST http://127.0.0.1:8002/v1/tag \
  -H "Content-Type: application/json" \
  -d '{
    "chunk_id": "demo_001",
    "title": "Nghị định xử phạt vi phạm hành chính",
    "section_path": "Điều 15",
    "text": "Phạt tiền từ 10.000.000 đồng đến 20.000.000 đồng đối với hành vi vi phạm quy định về an ninh mạng.",
    "top_k": 4
  }'
```

```json
{
  "chunk_id": "demo_001",
  "tags": ["che_tai_xu_phat", "phap_luat_hanh_chinh"],
  "model_version": "0.5.1",
  "scores": [
    {"label_id": "che_tai_xu_phat", "probability": 0.9892, "threshold": 0.56, "active": true},
    {"label_id": "phap_luat_hanh_chinh", "probability": 0.9850, "threshold": 0.65, "active": true},
    {"label_id": "thu_tuc_ho_so", "probability": 0.2453, "threshold": 0.56, "active": false},
    {"label_id": "bang_bieu_so_lieu", "probability": 0.2358, "threshold": 0.38, "active": false}
  ]
}
```

Hướng dẫn đầy đủ 2 chế độ tiêu thụ (HTTP Microservice với `TaggerHttpClient` thuần stdlib vs nhúng Python SDK) xem tại [docs/integration.md](docs/integration.md).

---

## 3. Kiến Trúc Hệ Thống E2E (`v1.0.0`)

```mermaid
flowchart LR
  subgraph DATA ["1. Data Pipeline (tagger-train)"]
    HF["3 nguồn HF công khai<br/>(UTS_VLC · Wikipedia VI · News)"] --> MAP["LabelMapper<br/>(14 nhãn, always_domains)"]
    MAP --> SPLIT["Group Split theo document_id<br/>+ Table Aug (chỉ tập train)"]
  end

  subgraph KD ["2. Knowledge Distillation (Colab T4 GPU)"]
    SPLIT --> TCHR["Stage 1: XLM-RoBERTa-base<br/>(Teacher 278M, AMP FP16)"]
    TCHR --> LOGITS[("teacher_logits.npz<br/>(~700 KB)")]
    LOGITS --> STU["Stage 2: BiGRU-Attn (3.4M)<br/>Balanced Bernoulli KL + ASL"]
    STU --> EXP["export-onnx + INT8 Quant<br/>(parity max_diff = 1.7e-6)"]
  end

  subgraph PROD ["3. Decoupled Production (tagger-infer, 0 HF deps)"]
    EXP --> ART[("artifacts/v0.5.1/<br/>11.0 MB INT8 · .tar.gz")]
    ART --> API["Docker / FastAPI (:8002)<br/>/health · /v1/taxonomy · /v1/tag"]
    ART --> SDK["Python SDK<br/>ChunkTagger | TaggerHttpClient"]
  end

  subgraph EVAL ["4. Đánh giá độc lập (Read-only)"]
    GOLD["eval/rag_gold_v1.jsonl<br/>(142 chunks chuẩn)"] --> RAGEVAL["compare-gold / benchmark"]
    RAGDB[("vietsmart-rag rag.db<br/>(5.234 chunks, ?mode=ro)")] --> RAGEVAL
    ART --> RAGEVAL
  end
```

---

## 4. Cấu Trúc Repository (`uv` Workspace)

```text
vietsmart-chunk-tagger/
├── Dockerfile                 # Multi-stage CPU-only (chỉ cài tagger-infer[onnx], non-root)
├── docker-compose.yml         # Chạy tagger-api cổng 8002, mount ./artifacts:ro
├── .env.example               # Mẫu biến môi trường runtime
├── configs/
│   ├── taxonomy.yaml          # 14 nhãn cố định (8 domain + 6 function)
│   ├── v0.5.1.yaml            # Champion: Balanced Bernoulli KL Distillation
│   └── v0.1.yaml .. v0.5.yaml # Lịch sử cấu hình tái lập từng phiên bản
├── docs/
│   ├── experiments.md         # Ablation, debug toán học KD & Error Analysis thật
│   ├── model_architecture.md  # Sơ đồ chi tiết tensor qua từng thế hệ model
│   ├── integration.md         # Hướng dẫn gọi HTTP API / nhúng SDK & Release Bundle
│   └── figures/               # Biểu đồ SVG thực đo (version_progression, cpu_benchmark)
├── eval/
│   └── rag_gold_v1.jsonl      # Bộ Gold Benchmark 142 chunks kiểm duyệt tay
├── notebooks/
│   └── colab_train.ipynb      # Launcher mỏng chạy GPU T4 trên Google Colab
└── src/
    ├── tagger-infer/          # Package Inference nhẹ (SDK, CLI, FastAPI, ONNX, HTTP client)
    └── tagger-train/          # Package Data, Trainer, KD Teacher, ONNX Export & Release Bundler
```

---

## 5. Huấn Luyện Lại, Đóng Gói & Kiểm Chứng

```powershell
# Huấn luyện Knowledge Distillation trọn gói (trên GPU T4 / Colab)
uv run tagger-train distill --config configs/v0.5.1.yaml --output-dir artifacts/v0.5.1 --gold eval/rag_gold_v1.jsonl

# Đóng gói Model Release Bundle (.tar.gz + SHA256SUMS.txt)
uv run tagger-train package-release --artifact artifacts/v0.5.1 --out dist/vietsmart-chunk-tagger-v1.0.0.tar.gz

# Chấm điểm & so sánh nhiều phiên bản trên Gold Eval / rag.db (read-only)
uv run tagger-train compare-gold --artifacts artifacts/v0.3.1 artifacts/v0.5.0 artifacts/v0.5.1 --gold eval/rag_gold_v1.jsonl
uv run tagger-train benchmark --artifact artifacts/v0.5.1 --gold eval/rag_gold_v1.jsonl

# Quality Gate bắt buộc
uv run ruff format --check src && uv run ruff check src
uv run basedpyright src
uv run pytest -q
```

---

## 6. Tài Liệu Chi Tiết

- [docs/experiments.md](docs/experiments.md) — Ablation, debug toán học Knowledge Distillation & Error Analysis.
- [docs/model_architecture.md](docs/model_architecture.md) — Kiến trúc tensor chi tiết (`TextCNN`, `BiGRU-Attn`, `Transformer`, `KD`).
- [docs/integration.md](docs/integration.md) — Hướng dẫn tích hợp tách rời qua Docker HTTP API & Python SDK.
- [CHANGELOG.md](CHANGELOG.md) — Lịch sử thay đổi theo chuẩn Semantic Versioning.

[ci]: https://github.com/QuangMinh03042005/vietsmart-chunk-tagger/actions/workflows/ci.yml
[release]: https://github.com/QuangMinh03042005/vietsmart-chunk-tagger/releases/tag/v1.1.0
[license]: LICENSE