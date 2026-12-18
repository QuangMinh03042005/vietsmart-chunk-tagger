# AGENTS.md — vietsmart-chunk-tagger

Hệ thống Deep Learning PyTorch gán nhãn đa nhãn cho chunk văn bản tiếng Việt của `vietsmart-rag`.

## Kiến trúc & Ràng buộc

- Dùng **`uv` workspace** gồm 2 package tách biệt trong `src/`:
  - `src/tagger-infer`: Chỉ phục vụ suy luận thực tế (SDK, CLI, FastAPI) và sở hữu định nghĩa `nn.Module`, `WordVocab`, `text.py`, `artifact.py` để **loại bỏ hoàn toàn train–serve skew**. Cấm thêm các thư viện nặng của training (`datasets`, `scikit-learn`, `tqdm`, `matplotlib`) vào `tagger-infer`.
  - `src/tagger-train`: Thu thập dữ liệu, ánh xạ nhãn, chia tập theo `document_id`, vòng lặp huấn luyện PyTorch, tối ưu ngưỡng và đánh giá read-only trên `rag.db`.
- Không viết logic model/training rời rạc trong Jupyter Notebook; `notebooks/colab_train.ipynb` chỉ là wrapper gọi CLI `tagger-train` và `tagger-infer`.

## Quy ước Mã nguồn

- Python 3.12, đầy đủ type hint (kể cả `-> None`), dùng cú pháp `list[str]`, `dict[str, float]`, `str | None` (không dùng `List`, `Dict`, `Optional`, `Union`).
- Đối tượng miền dùng `@dataclass(frozen=True, slots=True)`; biên HTTP FastAPI dùng Pydantic v2.
- Định danh tiếng Anh (`snake_case` cho hàm/biến, `PascalCase` cho lớp, `UPPER_SNAKE` cho hằng); docstring, thông báo lỗi và tài liệu bằng tiếng Việt ngắn gọn, rõ nghĩa.
- Không đọc/ghi đè trực tiếp vào `rag.db` của `vietsmart-rag`; mọi kết nối SQLite tới `rag.db` bắt buộc mở ở chế độ chỉ đọc (`?mode=ro`).

## Kiểm chứng Bắt buộc Trước Khi Commit

```powershell
uv run ruff format src && uv run ruff check --fix src
uv run basedpyright src
uv run pytest -q
```

## Phát hành & Phiên bản

- Tuân thủ Semantic Versioning (`v0.1.0`, `v0.2.0`, ...) và Conventional Commits (`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`).
- Cập nhật `CHANGELOG.md` mỗi khi thay đổi kiến trúc model, taxonomy hoặc định dạng artifact.
