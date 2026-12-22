# Hướng Dẫn Tích Hợp & Tiêu Thụ (`v1.0.0`)

`vietsmart-chunk-tagger` được thiết kế **tách rời hoàn toàn (decoupled)** khỏi `vietsmart-rag` để bạn có thể tích hợp theo **2 chế độ** tuỳ hạ tầng — mà không kéo theo thư viện huấn luyện (`transformers`, `datasets`, `scikit-learn`).

---

## Cách 1 — Gọi qua HTTP Microservice (Docker / FastAPI) *(Khuyến nghị)*

Phù hợp khi chạy song song cùng `vietsmart-rag` qua REST API hoặc Docker Compose network.

### 1.1. Khởi chạy server

```powershell
# Cách A: Docker Compose (mặc định http://127.0.0.1:8002, backend=onnx)
Copy-Item .env.example .env
docker compose up -d --build

# Cách B: Chạy trực tiếp bằng uv trên máy local
$env:TAGGER_ARTIFACT_DIR="artifacts/v0.5.1"
$env:TAGGER_BACKEND="onnx"   # onnx (bs=1 realtime) | torch (bs=64 bulk) | onnx-int8 (11MB)
uv run tagger-api
```

### 1.2. Danh sách Endpoints

| Method | Path | Mô tả |
| :--- | :--- | :--- |
| `GET` | `/health` | Trạng thái nạp model, `model_version`, `device`, `backend` |
| `GET` | `/v1/taxonomy` | Toàn bộ danh mục 14 nhãn (`domain` / `function`, `name_vi`, `description`) |
| `GET` | `/v1/model-info` | Kiến trúc, ngưỡng quyết định $\tau_c$ từng nhãn, `val_metrics`, `test_metrics` |
| `POST` | `/v1/tag` | Gán nhãn đa nhãn cho 1 chunk (`text`, `title`, `section_path`, `chunk_id`, `top_k`) |
| `POST` | `/v1/tag/batch` | Gán nhãn theo lô (tối đa 256 chunks / request) |

### 1.3. Ví dụ gọi bằng `curl`

```bash
curl -s http://127.0.0.1:8002/health
curl -s http://127.0.0.1:8002/v1/taxonomy
curl -s -X POST http://127.0.0.1:8002/v1/tag \
  -H "Content-Type: application/json" \
  -d '{
    "chunk_id": "demo_1",
    "title": "Luật Giá số 16/2023/QH15",
    "section_path": "Điều 4. Giải thích từ ngữ",
    "text": "Bình ổn giá là việc cơ quan nhà nước áp dụng giải pháp ổn định giá hàng hóa, dịch vụ."
  }'
```

### 1.4. Ví dụ gọi bằng `TaggerHttpClient` (thuần stdlib, 0 dependency ngoài)

```python
from tagger_infer.client import TaggerHttpClient

client = TaggerHttpClient("http://127.0.0.1:8002", timeout=10.0, max_retries=2)
res = client.tag_one(
    "Hồ sơ đề nghị cấp giấy phép bao gồm đơn đăng ký và bản sao hợp lệ.",
    title="Nghị định quy định thủ tục hành chính",
    section_path="Điều 12",
    chunk_id="c_012",
)
print(res["tags"])  # ['phap_luat_hanh_chinh', 'thu_tuc_ho_so']
```

---

## Cách 2 — Nhúng trực tiếp Python SDK + Model Release Bundle

Phù hợp khi muốn gọi nội bộ không qua HTTP:

```powershell
# 1. Cài đặt gói inference nhẹ (tuỳ chọn extra [onnx] cho CPU realtime)
pip install "git+https://github.com/QuangMinh03042005/vietsmart-chunk-tagger.git@v1.0.0#subdirectory=src/tagger-infer"
# Hoặc có ONNX Runtime:
pip install "tagger-infer[onnx]"

# 2. Đóng gói hoặc tải gói Release (.tar.gz + SHA256SUMS.txt)
uv run tagger-train package-release \
  --artifact artifacts/v0.5.1 \
  --out dist/vietsmart-chunk-tagger-v1.0.0.tar.gz

# 3. Giải nén và gọi trong Python
```

```python
from tagger_infer import ChunkTagger

tagger = ChunkTagger.from_artifact("artifacts/v0.5.1", device="cpu", backend="onnx")
pred = tagger.predict_one(
    "Phạt tiền từ 10.000.000 đồng đến 20.000.000 đồng đối với hành vi vi phạm.",
    title="Nghị định xử phạt vi phạm hành chính",
    chunk_id="c_099",
)
print(pred.tags, pred.latency_ms)
```

---

## Khuyến nghị chọn `TAGGER_BACKEND` trên CPU

| Kịch bản | Backend khuyến nghị | Lý do |
| :--- | :--- | :--- |
| API Realtime (`/v1/tag`, `batch_size=1`) | **`onnx`** | Nhanh nhất trên CPU (~`12.9 ms/chunk`, tăng tốc **~4×** so với PyTorch FP32) |
| Bulk Indexing (`/v1/tag/batch`, `batch_size=64`) | **`torch`** | Kernel `GRU` gốc của PyTorch tối ưu nhất ở batch lớn (`~6.8 ms/chunk`, `~147 chunks/sec`) |
| Môi trường RAM/disk tối thiểu | **`onnx-int8`** | Chỉ `11.04 MB`, giữ nguyên chất lượng `Macro-F1`/`mAP` |

---

## Biến môi trường

| Biến | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `TAGGER_ARTIFACT_DIR` | `artifacts/v0.5.1` | Đường dẫn thư mục model artifact |
| `TAGGER_BACKEND` | `onnx` (Docker) / `auto` | `auto \| torch \| onnx \| onnx-int8` |
| `TAGGER_DEVICE` | `cpu` (Docker) / `auto` | `auto \| cpu \| cuda` |
| `TAGGER_ORT_THREADS` | *(trống)* | Giới hạn số luồng CPU `intra_op` cho ONNX Runtime |
| `TAGGER_CORS_ORIGINS` | *(trống)* | Danh sách origin cho phép CORS, cách nhau bằng dấu phẩy |
| `TAGGER_HOST` / `TAGGER_PORT` | `127.0.0.1` / `8002` | Địa chỉ lắng nghe của FastAPI / uvicorn |
