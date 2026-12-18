# Changelog

Mọi thay đổi đáng chú ý của dự án `vietsmart-chunk-tagger` được ghi nhận tại đây theo chuẩn Semantic Versioning.

## [0.1.0] - 2026-12-18

### Thêm mới
- Khởi tạo `uv` workspace 2 package tách biệt: `tagger-infer` (inference độc lập) và `tagger-train` (data pipeline, PyTorch training, đánh giá `rag.db`).
- Định nghĩa bộ taxonomy đa nhãn v0.1 (`configs/taxonomy.yaml`) gồm 14 nhãn chia làm 2 nhóm `domain` (8 nhãn) và `function` (6 nhãn).
- Xây dựng từ đầu bằng PyTorch kiến trúc `TextCNNClassifier` đa kernel `(2, 3, 4, 5)` kết hợp `MaskedMaxPool` + `MaskedMeanPool`, `LayerNorm` và `WordVocab`.
- Thiết lập hợp đồng đóng gói **Versioned Artifact Bundle** (`model.pt`, `model_config.json`, `vocab.json`, `taxonomy.json`, `thresholds.json`, `metadata.json`).
- Cung cấp SDK `ChunkTagger`, CLI `tagger-infer` và FastAPI microservice `tagger-api` (`/health`, `/v1/model-info`, `/v1/tag`, `/v1/tag/batch`).
- Cung cấp CLI `tagger-train` (`prepare-data`, `train`, `eval-rag`, `export-rag-sample`) hỗ trợ stream dataset Hugging Face, group split theo `document_id`, `BCEWithLogitsLoss(pos_weight)`, CUDA AMP, early stopping và dò ngưỡng F1 tối ưu từng nhãn.
- Bổ sung launcher Google Colab (`notebooks/colab_train.ipynb`), bộ unit/E2E test offline và workflow GitHub Actions CI.
