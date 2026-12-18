# Changelog

Mọi thay đổi đáng chú ý của dự án `vietsmart-chunk-tagger` được ghi nhận tại đây theo chuẩn Semantic Versioning.

## [0.2.0] - 2026-12-18

### Thêm mới
- Bổ sung bộ tách từ con `SubwordBPETokenizer` thuần Python tự học từ đầu trong `tagger-infer` (ghim cố định `<pad>=0`, `<unk>=1`, `<num>=2`, `<table>=3`, giảm tỷ lệ OOV trên thuật ngữ bách khoa/công nghệ về sát 0% mà không thêm thư viện nặng).
- Xây dựng kiến trúc `BiGRUAttentionClassifier` (`arch: "bigru_attn"`): đóng gói chuỗi `pack_padded_sequence` qua 2 tầng Bidirectional GRU kết hợp **Masked Triple Pooling** (Multi-Head Additive Attention 4 heads ⊕ MaskedMaxPool ⊕ MaskedMeanPool) và Bottleneck GELU MLP Head.
- Cài đặt hàm mất mát `AsymmetricLoss` (`loss: "asl"`) an toàn `float32` cho CUDA AMP kèm bộ điều lịch học Linear Warmup + Cosine Annealing.
- Mở rộng data pipeline hỗ trợ `subset` (`wikimedia/wikipedia` `20231101.vi`), giải mã tự động cột `ClassLabel` (`NamSyntax/vietnamese-news-classification`), lấy mẫu cân bằng theo chuyên mục (`max_per_category`) và tăng cường mẫu bảng Markdown 1 cột / nhiều cột trên tập `train` (`table_aug_ratio`).
- Bổ sung bộ Gold Benchmark độc lập `eval/rag_gold_v1.jsonl` (142 chunks kiểm duyệt thủ công từ 65 tài liệu `rag.db`) cùng 2 lệnh CLI `tagger-train eval-gold` và `tagger-train compare-gold`.
- Đảm bảo tương thích ngược 100%: `tagger-infer` nạp song song cả artifact `v0.1.0` (`word` + `textcnn`) lẫn `v0.2.0` (`bpe` + `bigru_attn`).

## [0.1.0] - 2026-12-18

### Thêm mới
- Khởi tạo `uv` workspace 2 package tách biệt (`tagger-infer` và `tagger-train`), bộ taxonomy 14 nhãn (`configs/taxonomy.yaml`), kiến trúc `TextCNNClassifier` + `WordVocab` + `BCEWithLogitsLoss`, SDK/CLI/FastAPI và đánh giá read-only trên `rag.db`.
