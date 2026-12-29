# Changelog

Mọi thay đổi đáng chú ý của dự án `vietsmart-chunk-tagger` được ghi nhận tại đây theo chuẩn Semantic Versioning.

## [1.1.0] - 2026-12-29

### Thêm mới & Cải tiến (Data-Centric AI & Calibration)
- **Post-hoc Temperature Scaling (`tagger_train/calibration.py`)**: tự động tối ưu nhiệt độ hiệu chuẩn $T_{\text{cal}}$ trên raw logits `val` bằng grid thô + golden-section search, đo `ECE`, `Brier Score`, `NLL` trước/sau và lưu `calibration.json` (tuỳ chọn, tương thích ngược 100% với mọi artifact `v0.1.0`–`v1.0.0`).
- **Tích hợp Calibration nhẹ vào `tagger-infer`**: hỗ trợ đọc `calibration.json` (mặc định `T = 1.0`, 0 dependency mới) cho cả `torch`, `onnx` và `onnx-int8`.
- **Bounded Threshold Tuning (`metrics.py`)**: giới hạn biên `[min_threshold=0.25, max_threshold=0.68]` khi dò ngưỡng F1 trên tập `val` bạc để triệt tiêu *threshold shift* (như `quy_dinh_nghia_vu` bị đẩy lên `0.83` ở `v0.5.1`).
- **Sửa lỗi dữ liệu (`mapper.py`, `configs/v1.1.yaml`)**: mở rộng lọc mệnh đề ngoại trừ/tiêu chuẩn cho `che_tai_xu_phat` và bỏ `default_domain: "xa_hoi_tong_hop"` trên Wikipedia để giảm FP ở khối `html`.
- **Active Learning CLI (`tagger_train/active_learning.py`, `tagger-train select-uncertain`)**: đọc read-only (`?mode=ro`) `rag.db`, **loại trừ 100% `document_id` của tập Gold**, chấm điểm Boundary Uncertainty + Entropy (ưu tiên `focus_labels`) và xuất danh sách mẫu bất định cho Human-in-the-loop.

### Tài liệu & CI (Portfolio Polish)
- Viết lại `README.md` chuẩn đọc nhanh cho nhà tuyển dụng AI Engineer: đưa bảng kết quả 6 phiên bản, 2 biểu đồ SVG thực đo (`docs/figures/version_progression.svg`, `docs/figures/cpu_benchmark.svg`), mẫu JSON `/v1/tag` thật và hướng dẫn tải nhanh từ GitHub Release `v1.0.0` lên đầu trang.
- Bổ sung `docs/experiments.md` tổng hợp Controlled Ablation (`v0.2.0` vs `v0.3.0` vs `v0.3.1`), ca debug toán học lệch thang đo KD (`v0.5.0 → v0.5.1`), Error Analysis mẫu thật trên `eval/rag_gold_v1.jsonl` và engineering trade-offs.
- Thêm job `docker-check` vào `.github/workflows/ci.yml` để tự động build `Dockerfile` và xác nhận image chỉ chứa `tagger-infer[onnx]` (0 thư viện training).

## [1.0.0] - 2026-12-22

### Phát hành Production (Champion: `artifacts/v0.5.1` — `BiGRU-Attn` + Balanced KL Distillation)
- **Tách rời hoàn toàn để tích hợp đa chế độ (HTTP API & Release Bundle)**:
  - Bổ sung endpoint `GET /v1/taxonomy`, cấu hình `TAGGER_CORS_ORIGINS` và startup logging trong `tagger-infer` FastAPI (`version="1.0.0"`, artifact mặc định `artifacts/v0.5.1`).
  - Bổ sung `TaggerHttpClient` thuần stdlib (`src/tagger-infer/tagger_infer/client.py`, 0 dependency ngoài, có retry/backoff) xuất trực tiếp ở `tagger_infer`.
  - Bổ sung `tagger_train/release.py` và lệnh CLI `tagger-train package-release` đóng gói `.tar.gz` sạch (loại bỏ cache training nặng) kèm `SHA256SUMS.txt` sẵn sàng đăng GitHub Releases.
- **Đóng gói Docker Production**:
  - Thêm `Dockerfile` đa tầng (chỉ cài `tagger-infer[onnx]` + PyTorch CPU-only, user non-root `appuser`, `HEALTHCHECK` cổng `8002`), `docker-compose.yml` (mount `./artifacts:/app/artifacts:ro`), `.dockerignore` và `.env.example`.
- **Tài liệu & CI**:
  - Thêm `docs/integration.md` hướng dẫn 2 chế độ tiêu thụ tách rời (HTTP API Docker & nhúng SDK + Model Release Bundle).
  - Cập nhật `.github/workflows/ci.yml` chạy với `--all-extras` để kiểm thử đầy đủ cả backend ONNX.

## [0.5.1] - 2026-12-21

### Thay đổi & Cải tiến
- Chuyển `MultiLabelDistillationLoss` sang **Bernoulli KL Divergence thuần** (`BCE(z_s/T, p_t) - H(p_t)`) với cờ `scale_by_temp_sq: false` để loại bỏ sàn entropy hằng và tránh lệch thang đo ~50:1 với `AsymmetricLoss`.
- Bổ sung `configs/v0.5.1.yaml` với tỷ lệ chưng cất cân bằng (`alpha = 0.25`, `temperature = 1.5`, `early_stopping_patience = 5`).
- Tự động sao lưu `teacher_logits.npz` (~700 KB) vào thư mục artifact và thêm cờ `--teacher-logits` cho lệnh `tagger-train distill` để tái sử dụng nhanh cache Teacher mà không cần fine-tune lại XLM-R.

## [0.5.0] - 2026-12-21

### Thêm mới
- **2-Stage Teacher–Student Multi-Label Knowledge Distillation**:
  - Stage 1 (`tagger_train/teacher.py`, CLI `tagger-train train-teacher`): Fine-tune Pretrained Encoder (`FacebookAI/xlm-roberta-base` + Masked Mean Pooling + `AsymmetricLoss`, hỗ trợ AMP FP16 và gradient accumulation), chấm điểm đối sánh chỉ đọc của Teacher trên `eval/rag_gold_v1.jsonl`, xuất soft logits `teacher_logits.npz` (~700 KB) căn chỉnh 1-1 theo `chunk_id` và tự động giải phóng VRAM trước Stage 2.
  - Stage 2 (`MultiLabelDistillationLoss` trong `losses.py`, CLI `tagger-train distill`): Chưng cất tri thức mềm phân phối Bernoulli có chia nhiệt độ (`(1 - α)·ASL + α·T²·BCE(z_s/T, σ(z_t/T))` với `α = 0.6, T = 2.0`) xuống Student `BiGRUAttentionClassifier` và tự động xuất `model.onnx` + `model.int8.onnx`.
  - Giữ **0 thư viện Hugging Face trong `tagger-infer`**: Student artifact giữ nguyên dung lượng ~`11.0 MB` (INT8) và tốc độ suy luận CPU ~`12.9 ms/chunk` (`batch=1`).
- Bổ sung cấu hình `configs/v0.5.yaml` (sửa `default_domain: "xa_hoi_tong_hop"` cho nguồn `wikimedia/wikipedia` để khắc phục thiếu nhãn miền ở các bài bách khoa phổ thông), `configs/smoke_v0.5.yaml` và bộ kiểm thử offline 100% `src/tagger-train/tests/test_distillation.py`.
- Cập nhật `notebooks/colab_train.ipynb`, `README.md` và `docs/model_architecture.md` cho quy trình chưng cất `v0.5.0`.

## [0.4.0] - 2026-12-21

### Thêm mới
- Hỗ trợ đa backend suy luận trong `tagger-infer` (`backend = "auto" | "torch" | "onnx" | "onnx-int8"`): bổ sung `OnnxModelRunner` (`onnx_backend.py`) chạy `ONNX Runtime` trên `CPUExecutionProvider` (không nạp `model.pt` vào RAM khi dùng ONNX), tích hợp cờ `--backend` / `--threads` vào CLI `tagger-infer` và `TAGGER_BACKEND` / `TAGGER_ORT_THREADS` vào FastAPI (`/health` và `/v1/model-info` trả thêm trường `backend`).
- Thêm optional extra `[onnx]` (`onnxruntime>=1.18.0`, `numpy>=1.26.0`) cho `tagger-infer` để giữ bản cài mặc định gọn nhẹ.
- Bổ sung module `tagger_train/onnx_export.py` cùng 2 lệnh CLI `tagger-train export-onnx` (xuất `model.onnx` FP32 opset 17 + kiểm chứng parity + lượng tử hóa động `model.int8.onnx`) và `tagger-train benchmark` (đo latency CPU `batch=1/16/64`, dung lượng và Gold F1).
- Bổ sung kiểm thử `src/tagger-train/tests/test_onnx_export_and_infer.py` bao phủ cả 3 kiến trúc (`textcnn`, `bigru_attn`, `transformer`) và FastAPI endpoint.

### Kết quả Benchmark trên `artifacts/v0.3.1` (`BiGRUAttentionClassifier`, CPU)
- Parity PyTorch FP32 vs ONNX FP32 đạt `max_abs_diff = 2.4e-6` (trùng khớp 100% `Macro-F1 = 0.7665`, `Micro-F1 = 0.8123`).
- `ONNX INT8` nén `13.235 MB` → `11.038 MB` (`1.20x`) và giữ nguyên chất lượng (`Macro-F1 = 0.7672`, `Micro-F1 = 0.8134`).
- `ONNX FP32` tăng tốc **4.0×** ở `batch=1` (realtime API: `51.75 ms` → `12.94 ms/chunk`); PyTorch FP32 nhanh nhất ở `batch=64` (bulk indexing: `6.78 ms/chunk`).

## [0.3.1] - 2026-12-20

### Thêm mới
- Bổ sung cấu hình thực nghiệm kiểm soát biến `configs/v0.3.1.yaml` (Controlled Ablation): giữ nguyên 100% tập dữ liệu `data/processed/v0.3` và `SubwordBPETokenizer` của `v0.3.0`, khôi phục đúng 100% kiến trúc và siêu tham số `BiGRUAttentionClassifier` của `v0.2.0`.
- Bổ sung bài kiểm thử tự động `src/tagger-train/tests/test_v031_ablation_config.py` khóa chặt điều kiện kiểm soát biến giữa `v0.2.yaml`, `v0.3.yaml` và `v0.3.1.yaml`.
- Cập nhật `notebooks/colab_train.ipynb` để mặc định chạy `configs/v0.3.1.yaml` và so sánh cả 4 mốc `v0.1.0`, `v0.2.0`, `v0.3.0`, `v0.3.1` trên `eval/rag_gold_v1.jsonl`.

## [0.3.0] - 2026-12-20

### Thêm mới
- Xây dựng kiến trúc Vanilla Mini **`TransformerClassifier`** (`arch: "transformer"`) tối giản ~150 dòng thuần PyTorch: `Token + Positional Embedding` → 2 tầng Pre-LN Encoder (4-head Self-Attention có mask `<pad>` + GELU FFN) → `MaskedMaxPool ⊕ MaskedMeanPool` → `Linear`.
- Dùng lại nguyên vẹn `SubwordBPETokenizer` của `v0.2.0` (0 thư viện mới, tương thích ngược 100% với `artifacts/v0.1.0` và `artifacts/v0.2.0`).
- Bổ sung `always_domains` vào `SourceSpec` và cấu hình `always_domains: ["phap_luat_hanh_chinh"]` cho nguồn `UTS_VLC` trong `configs/v0.3.yaml`.

### Sửa lỗi
- Khắc phục lỗi `default_domain` khiến các luật chuyên ngành (*Luật Đầu tư, Luật Giá, Luật Đấu thầu*) bị bỏ sót nhãn `phap_luat_hanh_chinh` khi huấn luyện (nguyên nhân chính gây 54 FN ở `v0.2.0`).
- Bật `re.MULTILINE` cho nhận diện câu định nghĩa bách khoa Wikipedia nằm dưới bảng infobox, lọc mệnh đề điều kiện phủ định nhân thân cho `che_tai_xu_phat`, và siết từ khóa `quy_dinh_nghia_vu` trong `configs/taxonomy.yaml`.

## [0.2.0] - 2026-12-18

### Thêm mới
- `SubwordBPETokenizer` thuần Python, kiến trúc `BiGRUAttentionClassifier` (`arch: "bigru_attn"`), hàm mất mát `AsymmetricLoss` (`loss: "asl"`), lịch học Warmup + Cosine.
- Mở rộng 3 nguồn Hugging Face công khai (`UTS_VLC`, `wikimedia/wikipedia` `20231101.vi`, `NamSyntax/vietnamese-news-classification`), tăng cường bảng Markdown trên tập train, bộ Gold Benchmark `eval/rag_gold_v1.jsonl` và lệnh `eval-gold` / `compare-gold`.

## [0.1.0] - 2026-12-18

### Thêm mới
- Khởi tạo `uv` workspace 2 package tách biệt (`tagger-infer` và `tagger-train`), taxonomy 14 nhãn, `TextCNNClassifier` + `WordVocab`, SDK/CLI/FastAPI và đánh giá read-only trên `rag.db`.
