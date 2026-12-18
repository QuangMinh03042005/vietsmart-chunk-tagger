# Gold Evaluation Set — `rag_gold_v1.jsonl`

Bộ dữ liệu đánh giá chuẩn (**Gold Benchmark v1**) trích xuất trực tiếp từ cơ sở dữ liệu thực tế `rag.db` của hệ thống `vietsmart-rag` và được đọc kiểm duyệt nhãn thủ công từng chunk.

## Thống kê tổng quan
- **Số lượng mẫu**: `142` chunks sạch (đã loại bỏ navbox, banner bảo trì và danh mục tài liệu tham khảo cuối trang Wikipedia).
- **Độ phủ tài liệu**: `65 / 94` tài liệu của `rag.db`, gồm:
  - `pdf_text` (Luật, Nghị định, Thông tư, Văn bản hợp nhất, QĐ-UBND): **97 chunks** (`68.3%`)
  - `html` (Wikipedia tiếng Việt đa lĩnh vực): **45 chunks** (`31.7%`)
- **Độ phủ nhãn**: Đủ 14/14 nhãn trong `configs/taxonomy.yaml` (mỗi nhãn có tối thiểu 11 mẫu dương).

## Cách sử dụng
> **Nguyên tắc chống rò rỉ dữ liệu (Zero Leakage)**: Tuyệt đối **không** đưa `eval/rag_gold_v1.jsonl` vào tập huấn luyện (`train`) hoặc tinh chỉnh ngưỡng (`val`). File này chỉ dùng làm thước đo độc lập cố định xuyên suốt các phiên bản `v0.1.0` → `v1.0.0`.

```powershell
# Chấm điểm trực tiếp trên Gold JSONL (chạy được cả ở Local lẫn Google Colab)
uv run tagger-train eval-gold --artifact artifacts/v0.1.0 --gold eval/rag_gold_v1.jsonl

# Đánh giá toàn bộ 5.234 chunks của rag.db kèm điểm Gold Eval
uv run tagger-train eval-rag `
  --artifact artifacts/v0.1.0 `
  --rag-db ../vietsmart-rag/data/rag-core/rag.db `
  --gold eval/rag_gold_v1.jsonl `
  --output-report reports/rag_eval_v0.1.0.json
```
