# Changelog

Mọi thay đổi đáng chú ý của dự án `vietsmart-chunk-tagger` được ghi nhận tại đây theo chuẩn Semantic Versioning.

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
