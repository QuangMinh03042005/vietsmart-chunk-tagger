# Kiến trúc Model Chi tiết — `vietsmart-chunk-tagger` (`v0.1.0` → `v0.5.0`)

Tài liệu này mô tả chi tiết luồng biến đổi tensor của các thế hệ kiến trúc trong `src/tagger-infer/tagger_infer/models/` cùng quy trình **Teacher–Student Knowledge Distillation (`v0.5.0`)** và **ONNX Runtime CPU (`v0.4.0`)**.

---

## 0. Kiến trúc `v0.5.0` (Mới nhất): 2-Stage Multi-Label Knowledge Distillation

Giữ nguyên 100% Student **`BiGRUAttentionClassifier` (~3.4M params, 0 thư viện Hugging Face trong `tagger-infer`)**, nhưng nâng cấp chất lượng ngữ nghĩa bằng cách chưng cất soft logits từ Teacher **`FacebookAI/xlm-roberta-base` (~278M params)** fine-tune trên Google Colab T4:

```mermaid
flowchart TD
  TXT["Chunk Input: title + ' | ' + section_path + '\n' + text"] --> TOK_T["Stage 1 (Colab GPU): AutoTokenizer XLM-R (L ≤ 384)"]
  TXT --> TOK_S["Stage 2 & Production: SubwordBPETokenizer (V=12000, L ≤ 320)"]

  TOK_T --> TCHR["XLM-RoBERTa-base (12 layers, d=768)<br/>→ Masked Mean Pool → LayerNorm → Linear(768 → 14)"]
  TCHR --> CACHE[("Offline Cache: teacher_logits.npz<br/>z_t ∈ ℝ^[B, 14] (giải phóng 100% VRAM Teacher)")]

  TOK_S --> STU["BiGRUAttentionClassifier (~3.4M params)<br/>2-Layer BiGRU + (4-Head Attn ⊕ Max ⊕ Mean) → GELU MLP → z_s ∈ ℝ^[B, 14]"]

  CACHE --> KD["MultiLabelDistillationLoss (α=0.6, T=2.0)<br/>L = (1-α)·ASL(z_s, y) + α·T²·BCEWithLogits(z_s/T, σ(z_t/T))"]
  STU -->|"Training"| KD
  STU -->|"Export v0.4+"| ONNX["model.onnx (FP32, 12.9ms bs=1) & model.int8.onnx (11.0MB)"]
```

---

## 1. Kiến trúc `v0.3.0`: Vanilla Mini `TransformerClassifier`

Giữ nguyên `SubwordBPETokenizer` của `v0.2.0` (0 thư viện ngoài, 0 token đặc biệt mới), thay đệ quy `BiGRU` tuần tự bằng **2 tầng Pre-LN Transformer Encoder** song song kết hợp **Masked Dual Pooling** (`Max ⊕ Mean → Linear`).

```mermaid
flowchart TD
  subgraph S1 ["1. Subword BPE Tokenizer (dùng lại của v0.2)"]
    IN["Chunk Input<br/>title + ' | ' + section_path + '\n' + text"] --> BPE["SubwordBPETokenizer (V=12000, L ≤ 320)<br/>input_ids: [B, L] & valid_mask: [B, L]"]
  end

  subgraph S2 ["2. Token + Positional Embedding (D = 128)"]
    BPE --> TOK["Token Embedding<br/>nn.Embedding(V, 128, padding_idx=0)"]
    BPE --> POS["Positional Embedding<br/>nn.Embedding(512, 128)"]
    TOK & POS --> EMB["LayerNorm(Tok + Pos) → Dropout(0.15) × valid_mask<br/>Tensor: [B, L, 128]"]
  end

  subgraph S3 ["3. 2 Tầng Pre-LN Transformer Encoder Chuẩn"]
    EMB --> ENC["Lặp 2 tầng giống hệt nhau:<br/>1) Multi-Head Self-Attention (4 heads × 32 dim)<br/>   scores = (Q · K^T) / √32 (che &lt;pad&gt; bằng -1e4)<br/>   X = X + Dropout(W_o · Softmax(scores) · V)<br/>2) Feed-Forward Network (128 → 256 → 128, GELU)<br/>   X = (X + Dropout(FFN(LayerNorm(X)))) × valid_mask<br/>Output H: [B, L, 128]"]
  end

  subgraph S4 ["4. Masked Dual Pooling & Linear Head (giống v0.1)"]
    ENC --> MAXP["MaskedMaxPool(H)<br/>[B, 128]"]
    ENC --> MEANP["MaskedMeanPool(H)<br/>[B, 128]"]
    MAXP & MEANP --> HEAD["Concat [B, 256] → LayerNorm(256) → Dropout(0.25) → Linear(256 → 14)<br/>Raw Logits z: [B, 14]"]
  end

  subgraph S5 ["5. Đầu ra"]
    HEAD -->|"Training"| ASL["AsymmetricLoss (γ_pos=1, γ_neg=2, clip=0.05)"]
    HEAD -->|"Inference"| SIG["Sigmoid p_c = σ(z_c) ≥ τ_c (thresholds.json)"]
  end
```

---

## 2. Kiến trúc `v0.2.0`: `BiGRUAttentionClassifier`

```mermaid
flowchart TD
  IN["Chunk Input"] --> BPE["SubwordBPETokenizer · [B, L]"]
  BPE --> EMB["nn.Embedding(12000, 160, pad=0) + Dropout(0.15)"]
  EMB --> GRU["pack_padded_sequence → 2-Layer BiGRU (160×2) → H [B, L, 320]"]
  GRU --> POOL["4-Head Attention [B,320] ⊕ MaxPool [B,320] ⊕ MeanPool [B,320]"]
  POOL --> HEAD["LayerNorm(960) → Linear(960→320) + GELU → Linear(320→14)"]
```

---

## 3. Kiến trúc `v0.1.0`: `TextCNNClassifier`

```mermaid
flowchart TD
  IN["Chunk Input"] --> VOC["normalize_text() + WordVocab.encode()<br/>input_ids [B, L] & valid_mask [B, L]"]
  VOC --> EMB["nn.Embedding(V, 128, pad=0) + Dropout(0.15) → [B, 128, L]"]
  EMB --> C["4 nhánh song song Conv1d(128→128, k ∈ {2,3,4,5}) + ReLU"]
  C --> P["MaskedMaxPool [B,128] ⊕ MaskedMeanPool [B,128] mỗi nhánh → [B, 1024]"]
  P --> HEAD["LayerNorm(1024) → Dropout(0.30) → Linear(1024 → 14)"]
```

---

## 4. Lộ trình tiến hóa kiến trúc qua các Version

```mermaid
flowchart LR
  V01["v0.1.0<br/>WordVocab + TextCNN<br/>Gold Macro 0.598 · Micro 0.646"] --> V02["v0.2.0<br/>BPE + BiGRU-Attn (data v0.2)<br/>Gold Macro 0.757 · Micro 0.732"]
  V02 --> V03["v0.3.0<br/>BPE + Mini Transformer (data v0.3)<br/>Gold Macro 0.704 · Micro 0.792"]
  V03 --> V031["v0.3.1 (Ablation)<br/>BPE + BiGRU-Attn (data v0.3)<br/>Gold Macro 0.767 · Micro 0.812"]
  V031 --> V04["v0.4.0<br/>ONNX Runtime & INT8<br/>12.9ms CPU (4.0× bs=1)"]
  V04 --> V05["v0.5.0 (Hiện tại)<br/>Knowledge Distillation<br/>XLM-R Teacher → BiGRU Student"]
  V05 --> V10["v1.0.0<br/>Docker Microservice &<br/>Tích hợp vietsmart-rag"]
```
