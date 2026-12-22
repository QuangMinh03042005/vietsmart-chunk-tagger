# vietsmart-chunk-tagger

[![CI](https://github.com/QuangMinh03042005/vietsmart-chunk-tagger/actions/workflows/ci.yml/badge.svg)][ci]
[![License: MIT](https://img.shields.io/badge/license-MIT-green)][license]

Hệ thống Deep Learning xây dựng bằng **PyTorch từ đầu** để **gán nhãn đa nhãn (multi-label tagging)** cho các chunk văn bản tiếng Việt của hệ thống [`vietsmart-rag`](https://github.com/QuangMinh03042005/vietsmart-rag).

Dự án được thiết kế theo quy trình ML Engineering tách bạch hoàn toàn giữa **Training** (chạy trên Google Colab GPU, dữ liệu từ Internet) và **Production Inference** (SDK, CLI, FastAPI microservice nhẹ, không kéo theo thư viện huấn luyện).

---

## 1. Kiến trúc hệ thống E2E

```mermaid
flowchart LR
  subgraph DATA ["1. Data Pipeline (tagger-train)"]
    HF["Hugging Face Datasets<br/>(Legal + News VI)"] --> MAP["LabelMapper<br/>(taxonomy.yaml - 14 nhãn)"]
    MAP --> SPLIT["Group Split theo document_id<br/>train / val / test JSONL"]
  end

  subgraph TRAIN ["2. Colab GPU Training (tagger-train)"]
    SPLIT --> LOOP["PyTorch Trainer<br/>AMP · AdamW · Cosine LR · pos_weight"]
    LOOP --> TUNE["Per-label Threshold Tuning<br/>(tối ưu F1 trên tập val)"]
    TUNE --> ART[("Artifact Bundle<br/>artifacts/v0.1.0/")]
  end

  subgraph INFER ["3. Real Inference (tagger-infer)"]
    ART --> SDK["Python SDK<br/>(ChunkTagger)"]
    SDK --> API["FastAPI Microservice<br/>/health · /v1/tag · /v1/tag/batch"]
    SDK --> CLI["CLI<br/>(tagger-infer)"]
  end

  subgraph EVAL ["4. Đánh giá trên vietsmart-rag"]
    RAGDB[("vietsmart-rag<br/>rag.db")] --> RAGEVAL["tagger-train eval-rag"]
    ART --> RAGEVAL
    RAGEVAL --> REP["Báo cáo phân bố nhãn<br/>& Gold F1 / mAP"]
  end
```

---

## 2. Sơ đồ chi tiết kiến trúc Model `v0.3.0` (Vanilla Mini `TransformerClassifier`)

Chi tiết cả 3 thế hệ kiến trúc (`v0.1.0` `TextCNN`, `v0.2.0` `BiGRU-Attention`, `v0.3.0` `Transformer`) xem thêm tại [docs/model_architecture.md](docs/model_architecture.md).

```mermaid
flowchart TD
  IN["Chunk Input: title + ' | ' + section_path + '\n' + text"] --> BPE["SubwordBPETokenizer (dùng lại của v0.2)<br/>input_ids [B, L] & valid_mask [B, L]"]
  BPE --> EMB["LayerNorm(TokEmb + PosEmb) + Dropout(0.15)<br/>[B, L, 128]"]
  EMB --> ENC["2 × Pre-LN Transformer Encoder Block<br/>4-Head Self-Attention + GELU FFN (128 → 256 → 128)<br/>H: [B, L, 128] (bất biến với &lt;pad&gt;)"]
  ENC --> POOL["MaskedMaxPool [B, 128] ⊕ MaskedMeanPool [B, 128]<br/>Concat → [B, 256]"]
  POOL --> HEAD["LayerNorm(256) → Dropout(0.25) → Linear(256 → 14)<br/>Raw Logits z: [B, 14]"]
  HEAD -->|"Training (v0.3)"| LOSS["AsymmetricLoss (γ_pos=1, γ_neg=2, clip=0.05)"]
  HEAD -->|"Inference"| PRED["Sigmoid p = σ(z) ≥ τ_c (thresholds.json)"]
```

---

## 3. Cấu trúc Repository (`uv` Workspace)

```text
vietsmart-chunk-tagger/
├── configs/
│   ├── taxonomy.yaml          # 14 nhãn cố định (8 domain + 6 function)
│   ├── v0.5.yaml              # Knowledge Distillation: XLM-R Teacher -> BiGRU-Attn Student
│   ├── v0.3.1.yaml            # Controlled Ablation: BiGRU-Attn (v0.2) + Data sạch (v0.3)
│   ├── v0.3.yaml              # Cấu hình v0.3 (BPE + Vanilla Mini Transformer + sửa LabelMapper)
│   ├── v0.2.yaml              # Cấu hình v0.2 (BPE + BiGRU-Attention + ASL + 3 nguồn HF)
│   ├── v0.1.yaml              # Cấu hình v0.1 (WordVocab + TextCNN + BCE)
│   ├── smoke_v0.3.yaml        # Cấu hình chạy thử E2E offline v0.3 trên CPU
│   ├── smoke_v0.2.yaml        # Cấu hình chạy thử E2E offline v0.2 trên CPU
│   └── smoke.yaml             # Cấu hình chạy thử E2E offline v0.1 trên CPU
├── data/fixtures/             # Dữ liệu mẫu tiếng Việt phục vụ CI & smoke test offline
├── docs/
│   └── model_architecture.md  # Phân tích chi tiết kiến trúc model & luồng tensor
├── eval/
│   └── rag_gold_v1.jsonl      # Bộ Gold Benchmark 142 chunks kiểm duyệt từ rag.db
├── notebooks/
│   └── colab_train.ipynb      # Launcher mỏng chạy huấn luyện trên Google Colab GPU
└── src/
    ├── tagger-infer/          # Package Inference độc lập (torch, fastapi, pydantic, pyyaml)
    └── tagger-train/          # Package Data Pipeline, PyTorch Trainer & rag.db Evaluator
```

### Hợp đồng đóng gói Artifact (`artifacts/<version>/`)

Mỗi phiên bản model sau khi train trên Colab xuất ra một thư mục tự chứa (self-contained):
- `model.pt`: Trọng số PyTorch thuần (`state_dict`, nạp an toàn bằng `weights_only=True`).
- `model_config.json`: Tên kiến trúc (`textcnn`) và siêu tham số khởi tạo mạng.
- `vocab.json`: Từ điển và cấu hình `TokenizerConfig`.
- `taxonomy.json`: Danh sách nhãn theo đúng thứ tự cột logit.
- `thresholds.json`: Ngưỡng quyết định $\tau_c$ tối ưu F1 riêng cho từng nhãn.
- `metadata.json`: `model_version`, `git_sha`, thời gian train, thống kê tập dữ liệu và điểm `val`/`test`.

---

## 4. Cài đặt & Quickstart (Local)

Yêu cầu: **Python 3.12**, **`uv` ≥ 0.6**.

```powershell
# Bản đầy đủ (bao gồm optional extra ONNX Runtime cho CPU production)
uv sync --all-packages --all-extras --group dev
```

### 4.1. Chạy thử E2E trên CPU Local (Smoke Pipeline)

```powershell
uv run tagger-train train --config configs/smoke.yaml --output-dir artifacts/smoke-v0.1.0
```

### 4.2. Chạy Inference độc lập (CLI & FastAPI Microservice)

```powershell
# Suy luận nhanh từ CLI
uv run tagger-infer `
  --artifact artifacts/smoke-v0.1.0 `
  --title "Luật An ninh mạng" `
  --section "Điều 8" `
  --text "Nghiêm cấm các hành vi tấn công hệ thống thông tin và dữ liệu cá nhân."

# Khởi chạy FastAPI service (mặc định http://127.0.0.1:8002, Swagger tại /docs)
$env:TAGGER_ARTIFACT_DIR="artifacts/v0.3.1"
$env:TAGGER_BACKEND="onnx" # auto | torch | onnx | onnx-int8
uv run tagger-api
```

### 4.2b. Xuất ONNX Runtime & Benchmark CPU (`v0.4.0`)

```powershell
# Xuất model.onnx (FP32) + model.int8.onnx (Dynamic INT8) kèm kiểm chứng parity
uv run tagger-train export-onnx --artifact artifacts/v0.3.1

# Benchmark thực tế PyTorch FP32 vs ONNX FP32 vs ONNX INT8 trên tập Gold Eval
uv run tagger-train benchmark --artifact artifacts/v0.3.1 --gold eval/rag_gold_v1.jsonl --output-report reports/benchmark_v0_3_1.json
```

> Khuyến nghị thực đo trên `artifacts/v0.3.1` (CPU): dùng **`--backend onnx`** cho realtime API (`batch=1`, nhanh hơn **4.0×**: `51.75 ms → 12.94 ms/chunk`, sai số logit `2.4e-6`), dùng **`--backend torch`** cho bulk indexing (`batch=64`, `147.4 chunks/sec`).

### 4.3. Đánh giá trên bộ Gold Benchmark & `rag.db` của `vietsmart-rag`

```powershell
# Chấm điểm trên bộ Gold Eval chuẩn (142 chunks đã kiểm duyệt từ rag.db, chạy được cả trên Colab)
uv run tagger-train eval-gold --artifact artifacts/v0.2.0 --gold eval/rag_gold_v1.jsonl

# So sánh trực diện nhiều phiên bản model trên cùng bộ Gold Eval
uv run tagger-train compare-gold --artifacts artifacts/v0.1.0 artifacts/v0.2.0 --gold eval/rag_gold_v1.jsonl

# Đánh giá toàn bộ 5.234 chunks của rag.db kèm điểm Gold Eval
uv run tagger-train eval-rag `
  --artifact artifacts/v0.1.0 `
  --rag-db ../vietsmart-rag/data/rag-core/rag.db `
  --gold eval/rag_gold_v1.jsonl `
  --output-report reports/rag_eval_v0.1.0.json
```

Để xuất 120 chunk mẫu từ `rag.db` ra file JSONL phục vụ chấm nhãn tay (tạo tập Gold Eval):

```powershell
uv run tagger-train export-rag-sample `
  --rag-db ../vietsmart-rag/data/rag-core/rag.db `
  --out data/processed/rag_gold_template.jsonl `
  --n-samples 120
```

---

## 5. Quy trình Huấn luyện & Chưng cất Tri thức trên Google Colab (`v0.5.0`)

1. Push code lên GitHub (hoặc tag phiên bản `v0.5.0`).
2. Mở `notebooks/colab_train.ipynb` trên Google Colab (chọn Runtime **T4 GPU**).
3. Chạy 5 cell với `configs/v0.5.yaml`:
   - `tagger-train prepare-data`: tải 3 nguồn Hugging Face công khai (`UTS_VLC` + `wikimedia/wikipedia` `20231101.vi` + `NamSyntax/vietnamese-news-classification`).
   - `tagger-train distill`: fine-tune Teacher `FacebookAI/xlm-roberta-base` → trích xuất soft logits `teacher_logits.npz` → chưng cất xuống Student `BiGRUAttentionClassifier` (`α=0.6, T=2.0`) → xuất tự động `model.onnx` & `model.int8.onnx` vào Google Drive (`artifacts/v0.5.0/`).
4. Tải thư mục `artifacts/v0.5.0/` về máy local để so sánh bằng `tagger-train compare-gold`, đo `tagger-train benchmark` hoặc chạy `tagger-api`.

---

## 6. Kiểm tra chất lượng mã nguồn

```powershell
uv run ruff format --check src
uv run ruff check src
uv run basedpyright src
uv run pytest -q
```

---

## 7. Lộ trình Phiên bản (Roadmap)

- **`v0.1.0`** *(hoàn thành — Gold Macro-F1 `0.598`, Micro-F1 `0.646`)*: Baseline E2E, `WordVocab` + `TextCNNClassifier`, FastAPI/CLI/SDK.
- **`v0.2.0`** *(hoàn thành — Gold Macro-F1 `0.757`, Micro-F1 `0.732`)*: `SubwordBPETokenizer`, `BiGRUAttentionClassifier`, `AsymmetricLoss`, 3 nguồn HF công khai, bộ Gold `eval/rag_gold_v1.jsonl` + `compare-gold`.
- **`v0.3.0`** *(hoàn thành — Gold Macro-F1 `0.704`, Micro-F1 `0.792`)*: Vanilla Mini `TransformerClassifier` 2 tầng + sửa lỗi `always_domains` (`phap_luat_hanh_chinh` đạt `0.976`).
- **`v0.3.1`** *(hoàn thành — Champion: Gold Macro-F1 `0.7665`, Micro-F1 `0.8123`)*: Controlled Ablation kết hợp `BiGRUAttentionClassifier` (`v0.2.0`) với dữ liệu sạch (`v0.3.0`).
- **`v0.4.0`** *(hoàn thành — Production CPU)*: Xuất **ONNX Runtime** (`model.onnx` FP32 + `model.int8.onnx` INT8), đa backend suy luận trong `tagger-infer` (`auto | torch | onnx | onnx-int8`) và CPU benchmark.
- **`v0.5.0`** *(hoàn thành — Knowledge Distillation)*: Fine-tune Teacher `FacebookAI/xlm-roberta-base` (278M) → chưng cất xuống Student `BiGRUAttentionClassifier` (3.4M, 11.0 MB INT8).
- **`v0.5.1`** *(Champion Model)*: Cân bằng Bernoulli KL Divergence (`α=0.25, T=1.5`) — Student **vượt chính Teacher** (`Gold Macro-F1 0.7753`, `mAP 0.8193`, `pdf_text Micro-F1 0.8268`, `onnx-int8` **`11.59 ms` `bs=1` / `5.56 ms` `bs=64`**).
- **`v1.0.0`** *(hiện tại — Production Release)*: Docker microservice nhẹ (`tagger-infer[onnx]` + PyTorch CPU), API `/v1/taxonomy`, `TaggerHttpClient` thuần stdlib, Model Release Bundle (`.tar.gz` + `SHA256SUMS.txt`), độ phủ **99.77%** trên 5.234 chunks của `rag.db` (`zero_tag_rate = 0.0023`). Xem [docs/integration.md](docs/integration.md).

[ci]: https://github.com/QuangMinh03042005/vietsmart-chunk-tagger/actions/workflows/ci.yml
[license]: LICENSE
