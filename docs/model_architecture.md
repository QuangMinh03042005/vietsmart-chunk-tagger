# Kiến trúc Model Chi tiết — `vietsmart-chunk-tagger` (`v0.1.0` & `v0.2.0`)

Tài liệu này mô tả chi tiết luồng biến đổi tensor, bộ tách từ con BPE, cơ chế **Masked Pooling** và hàm mất mát của hai thế hệ kiến trúc tự xây dựng bằng PyTorch trong `src/tagger-infer/tagger_infer/models/`.

---

## 1. Kiến trúc `v0.2.0`: `BiGRUAttentionClassifier` + `SubwordBPETokenizer` + `AsymmetricLoss`

### 1.1. Sơ đồ luồng Tensor chi tiết (`BiGRUAttentionClassifier`)

```mermaid
flowchart TD
  subgraph S1 ["1. Subword BPE Tokenization (tagger_infer/bpe.py)"]
    IN["Chunk đầu vào<br/>title + ' | ' + section_path + '\n' + text"] --> NORM["normalize_text()<br/>• Unicode NFC + lowercase<br/>• Bảng Markdown '|---|' (1 hoặc nhiều cột) → &lt;table&gt;<br/>• Chữ số → &lt;num&gt;"]
    NORM --> BPE["SubwordBPETokenizer.encode_batch_padded()<br/>• Ghim cố định: &lt;pad&gt;=0, &lt;unk&gt;=1, &lt;num&gt;=2, &lt;table&gt;=3<br/>• Tách từ hiếm/thuật ngữ thành subword (OOV ≈ 0%)<br/>• input_ids: [B, L] (L ≤ 320) & lengths: [B]"]
  end

  subgraph S2 ["2. Embedding & Packed 2-Layer Bidirectional GRU"]
    BPE --> EMB["nn.Embedding(V≈12000, D=160, padding_idx=0)<br/>+ Dropout(0.15) × valid_mask → [B, L, 160]"]
    EMB --> PACK["pack_padded_sequence(lengths, enforce_sorted=False)<br/>Loại bỏ hoàn toàn bước thời gian &lt;pad&gt; khỏi phép đệ quy"]
    PACK --> GRU["2-Layer Bidirectional GRU<br/>hidden_size=160 mỗi chiều (rnn_dropout=0.20)"]
    GRU --> UNPACK["pad_packed_sequence() → H<br/>Ngữ cảnh hai chiều: [B, L_max, 320]"]
  end

  subgraph S3 ["3. Masked Triple Pooling (Multi-Head Attention ⊕ Max ⊕ Mean)"]
    UNPACK --> ATTN["Multi-Head Additive Attention (K=4 heads)<br/>scores = V · tanh(W · H) ∈ [B, 4, L_max]<br/>α = softmax(scores.masked_fill(~mask, -1e4))<br/>Linear(4×320 → 320) → [B, 320]"]
    UNPACK --> MAXP["MaskedMaxPool(H, mask)<br/>Bắt tín hiệu cụm từ quyết định → [B, 320]"]
    UNPACK --> MEANP["MaskedMeanPool(H, mask)<br/>Bắt mật độ chủ đề toàn đoạn → [B, 320]"]
    ATTN & MAXP & MEANP --> CAT["Concat 3 nguồn đặc trưng → [B, 960]"]
  end

  subgraph S4 ["4. Bottleneck MLP Multi-Label Head"]
    CAT --> MLP["LayerNorm(960) → Dropout(0.30) → Linear(960 → 320) → GELU<br/>→ Dropout(0.20) → Linear(320 → 14)<br/>Raw Logits z: [B, 14]"]
  end

  subgraph S5 ["5. Asymmetric Loss (Train) vs Calibrated Thresholds (Inference)"]
    MLP -->|"Training (v0.2)"| ASL["AsymmetricLoss (γ_pos=1, γ_neg=2, clip=0.05)<br/>• Tắt hoàn toàn mẫu âm dễ (p &lt; 0.05)<br/>• Giữ phân phối xác suất sắc nét cho bộ 14 nhãn"]
    MLP -->|"Inference (tagger-infer)"| SIG["p_c = σ(z_c) ≥ τ_c (thresholds.json)"]
  end
```

### 1.2. Công thức Asymmetric Loss (`ASL`)

Với xác suất $p = \sigma(z)$ và xác suất dịch ngưỡng cho mẫu âm $p_m = \max(p - m, 0)$ ($m = 0.05$, $\gamma_+ = 1$, $\gamma_- = 2$):

$$\mathcal{L}_{\text{ASL}}(p, y) = -y (1 - p)^{\gamma_+} \log(p) - (1 - y) \, p_m^{\gamma_-} \log(1 - p_m)$$

---

## 2. Kiến trúc `v0.1.0` (Baseline Tương thích Ngược): `TextCNNClassifier` + `WordVocab`

```mermaid
flowchart TD
  IN["Chunk Input"] --> VOC["normalize_text() + WordVocab.encode()<br/>input_ids [B, L] & valid_mask [B, L]"]
  VOC --> EMB["nn.Embedding(V, 128, padding_idx=0) + Dropout(0.15)<br/>Transpose → [B, 128, L]"]
  EMB --> C["4 nhánh song song Conv1d(128→128, k ∈ {2,3,4,5}) + ReLU"]
  C --> P["MaskedMaxPool [B,128] ⊕ MaskedMeanPool [B,128] mỗi nhánh<br/>Concat → [B, 1024]"]
  P --> HEAD["LayerNorm(1024) → Dropout(0.30) → Linear(1024 → 14)"]
```

---

## 3. Lộ trình tiến hóa kiến trúc qua các Version

```mermaid
flowchart LR
  V01["v0.1.0 (Hoàn thành)<br/>WordVocab + TextCNN<br/>BCE + Threshold Tuning"] --> V02["v0.2.0 (Hiện tại)<br/>Subword BPE + BiGRU-Attention<br/>Asymmetric Loss + Multi-Source HF"]
  V02 --> V03["v0.3.0<br/>Mini Transformer từ đầu<br/>Active Learning + ONNX Runtime"]
  V03 --> V10["v1.0.0<br/>Fine-tune PhoBERT / XLM-R<br/>Docker + Tích hợp vietsmart-rag"]
```
