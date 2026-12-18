# Kiến trúc Model Chi tiết — `vietsmart-chunk-tagger` (v0.1.0)

Tài liệu này mô tả chi tiết luồng biến đổi tensor, cơ chế **Masked Dual Pooling**, hàm mất mát có trọng số và cơ chế tinh chỉnh ngưỡng riêng cho từng nhãn của kiến trúc **`TextCNNClassifier`** (xây dựng hoàn toàn từ đầu bằng PyTorch trong `src/tagger-infer/tagger_infer/models/textcnn.py`).

---

## 1. Sơ đồ luồng Tensor chi tiết (`TextCNNClassifier`)

```mermaid
flowchart TD
  subgraph S1 ["1. Chuẩn hóa & Mã hóa đầu vào (tagger_infer/text.py & tokenizer.py)"]
    IN["Chunk đầu vào<br/>title + ' | ' + section_path + '\n' + text"] --> NORM["normalize_text()<br/>• Unicode NFC + lowercase<br/>• Bảng Markdown '|---|' → &lt;table&gt;<br/>• Chữ số → &lt;num&gt;"]
    NORM --> VOC["WordVocab.encode_batch_padded()<br/>• input_ids: LongTensor [B, L] (L ≤ 256)<br/>• valid_mask = (input_ids != 0): BoolTensor [B, L]"]
  end

  subgraph S2 ["2. Tầng Nhúng Từ Học Từ Đầu (Embedding Layer)"]
    VOC --> EMB["nn.Embedding(V, D=128, padding_idx=0)<br/>Tensor: [B, L, 128]"]
    EMB --> DROP1["Dropout(p=0.15) × valid_mask<br/>Triệt tiêu hoàn toàn vector tại vị trí &lt;pad&gt;"]
    DROP1 --> TRANS["Transpose(1, 2)<br/>Tensor: [B, 128, L]"]
  end

  subgraph S3 ["3. Tầng Tích Chập Đa Tỷ Lệ (4 nhánh N-gram song song)"]
    TRANS --> K2["nn.Conv1d(128 → 128, kernel=2) + ReLU<br/>Bắt từ ghép 2 âm tiết (VD: 'đất đai', 'tín dụng')<br/>Tensor: [B, 128, L-1]"]
    TRANS --> K3["nn.Conv1d(128 → 128, kernel=3) + ReLU<br/>Bắt cụm 3 từ (VD: 'an ninh mạng', 'phạt tiền từ')<br/>Tensor: [B, 128, L-2]"]
    TRANS --> K4["nn.Conv1d(128 → 128, kernel=4) + ReLU<br/>Bắt cụm 4 từ (VD: 'giải thích từ ngữ', 'hồ sơ đề nghị')<br/>Tensor: [B, 128, L-3]"]
    TRANS --> K5["nn.Conv1d(128 → 128, kernel=5) + ReLU<br/>Bắt ngữ cảnh 5 từ (VD: 'có hiệu lực kể từ')<br/>Tensor: [B, 128, L-4]"]
  end

  subgraph S4 ["4. Masked Dual Pooling (Loại bỏ nhiễu padding)"]
    K2 --> P2["MaskedMaxPool [B, 128] ⊕ MaskedMeanPool [B, 128]<br/>→ [B, 256]"]
    K3 --> P3["MaskedMaxPool [B, 128] ⊕ MaskedMeanPool [B, 128]<br/>→ [B, 256]"]
    K4 --> P4["MaskedMaxPool [B, 128] ⊕ MaskedMeanPool [B, 128]<br/>→ [B, 256]"]
    K5 --> P5["MaskedMaxPool [B, 128] ⊕ MaskedMeanPool [B, 128]<br/>→ [B, 256]"]
    P2 & P3 & P4 & P5 --> CONCAT["torch.cat(..., dim=1)<br/>Biểu diễn toàn cục của chunk: [B, 1024]"]
  end

  subgraph S5 ["5. Đầu Phân Loại Đa Nhãn (Multi-Label Head)"]
    CONCAT --> LN["nn.LayerNorm(1024) → nn.Dropout(p=0.30)<br/>Ổn định phân phối đặc trưng trước lớp tuyến tính"]
    LN --> LIN["nn.Linear(1024 → C=14)<br/>Raw Logits z: [B, 14]"]
  end

  subgraph S6 ["6. Nhánh Huấn Luyện vs Nhánh Suy Luận"]
    LIN -->|"Training (tagger-train)"| BCE["BCEWithLogitsLoss(z, y, pos_weight)<br/>• pos_weight_c = clip(N_neg / N_pos, 1, 12)<br/>• AdamW + CosineAnnealingLR + GradClip(1.0)"]
    LIN -->|"Inference (tagger-infer)"| INF["p = torch.sigmoid(z) ∈ (0, 1)^14<br/>Kích hoạt nhãn c khi p_c ≥ τ_c<br/>(τ_c đọc từ thresholds.json)"]
  end
```

---

## 2. Giải thích các thiết kế cốt lõi trong v0.1.0

1. **Vì sao kết hợp `MaxPool` và `MeanPool` có mặt nạ (`Masked Dual Pooling`)?**
   - **`MaskedMaxPool`** phát hiện sự xuất hiện của các cụm từ khóa quyết định (ví dụ `"phạt tiền từ"` → `che_tai_xu_phat`, `"giải thích từ ngữ"` → `dinh_nghia_giai_thich`) dù cụm đó chỉ xuất hiện 1 lần trong chunk dài 1.200 ký tự.
   - **`MaskedMeanPool`** nắm bắt mật độ chủ đề xuyên suốt cả đoạn (ví dụ chủ đề `y_te_suc_khoe` hoặc `tai_chinh_ngan_hang`), đồng thời chia đúng cho số vị trí thực tế (không bị làm loãng bởi các token `<pad>` ở cuối câu ngắn).

2. **Vì sao dùng `BCEWithLogitsLoss` kèm `pos_weight` và ngưỡng riêng `τ_c`?**
   - Một chunk trong `vietsmart-rag` thường đồng thời mang **1–2 nhãn `domain`** (ví dụ `phap_luat_hanh_chinh` + `cong_nghe_an_ninh_mang`) và **1 nhãn `function`** (ví dụ `quy_dinh_nghia_vu`). Vì các nhãn không loại trừ lẫn nhau, Softmax không phù hợp; 14 đầu ra Sigmoid độc lập là mô hình hóa chuẩn xác.
   - Tần suất các nhãn hiếm (như `bang_bieu_so_lieu`, `hieu_luc_thi_hanh`) thấp hơn nhiều so với `phap_luat_hanh_chinh`. Kết hợp `pos_weight` khi train và bước **`tune_thresholds`** dò ngưỡng tối ưu F1 riêng cho từng nhãn trên tập `val` giúp cân bằng Precision–Recall vượt trội so với ngưỡng cứng `0.5`.

---

## 3. Lộ trình tiến hóa kiến trúc qua các Version

```mermaid
flowchart LR
  V01["v0.1.0 (Hiện tại)<br/>WordVocab + TextCNN<br/>BCE + Threshold Tuning"] --> V02["v0.2.0<br/>Subword BPE + BiGRU-Attention<br/>Asymmetric Loss + Gold rag.db"]
  V02 --> V03["v0.3.0<br/>Mini Transformer từ đầu<br/>Active Learning + ONNX Runtime"]
  V03 --> V10["v1.0.0<br/>Fine-tune PhoBERT / XLM-R<br/>Docker + Tích hợp vietsmart-rag"]
```
