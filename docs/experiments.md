# Báo Cáo Thực Nghiệm & Phân Tích Lỗi (`v0.1.0` → `v1.0.0`)

Tài liệu này tổng hợp toàn bộ hành trình cải tiến có kiểm soát của **`vietsmart-chunk-tagger`** trên bộ chuẩn độc lập **`eval/rag_gold_v1.jsonl`** (142 chunk tiếng Việt được kiểm duyệt tay từ 65/94 tài liệu thật của `vietsmart-rag`: 97 `pdf_text` + 45 `html` Wikipedia, **0 rò rỉ dữ liệu huấn luyện**).

---

## 1. Bảng Đối Chiếu Toàn Bộ Các Thế Hệ Model

| Phiên bản | Kiến trúc & Điểm thay đổi chính | Kích thước | Macro-F1 | Micro-F1 | mAP | Subset Acc | Hamming | `pdf_text` μF1 | `html` μF1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.1.0` | `WordVocab` + `TextCNN` + `BCE` (1 nguồn HF) | ~12 MB | `0.5980` | `0.6456` | `0.6636` | `0.1549` | `0.1242` | `0.7179` | `0.3504` |
| `v0.2.0` | `SubwordBPE` + `BiGRU-Attn` + `ASL` (3 nguồn HF + table aug) | 13.2 MB | `0.7570` | `0.7323` | `0.8087` | `0.2606` | `0.0931` | `0.7253` | `0.7612` |
| `v0.3.0` | `Mini Transformer` (2-layer Pre-LN) + sửa `always_domains` | ~10 MB | `0.7041` | `0.7923` | `0.7998` | `0.3099` | `0.0765` | `0.8076` | `0.7333` |
| `v0.3.1` | **Ablation**: `BiGRU-Attn` (`v0.2`) + data sạch (`v0.3`) | 11.0 MB | `0.7672` | **`0.8134`** | `0.8147` | `0.3521` | `0.0699` | `0.8251` | **`0.7626`** |
| `v0.5.0` | KD `XLM-R` → `BiGRU-Attn` (`T²·BCE`, `α=0.6, T=2.0`) | 11.0 MB | `0.7602` | `0.8011` | `0.8175` | `0.3310` | `0.0755` | `0.8112` | `0.7586` |
| `v0.5.1` *(Teacher)* | `FacebookAI/xlm-roberta-base` (278M params, AMP FP16) | ~1,100 MB | `0.7732` | `0.8214` | `0.8158` | **`0.3803`** | **`0.0689`** | — | — |
| `v0.5.1` *(Student)* | KD `XLM-R` → `BiGRU-Attn` (Balanced KL, `α=0.25, T=1.5`) | 11.0 MB | `0.7753` | `0.8101` | `0.8193` | `0.3451` | `0.0719` | `0.8268` | `0.7376` |
| `v1.1.0` *(Teacher)* | `FacebookAI/xlm-roberta-base` (278M, data v1.1) | ~1,100 MB | `0.7898` | `0.8353` | `0.8336` | `0.3944` | `0.0629` | — | — |
| **`v1.1.0` *(Champion)*** | **KD + Temp Scaling (`T=0.50`, `ECE 0.024`) + Threshold Cap** | **11.0 MB** | **`0.7756`** | **`0.8189`** | **`0.8240`** | `0.3451` | **`0.0694`** | **`0.8317`** | **`0.7639`** |

![Model Progression](figures/version_progression.svg)

> [!TIP]
> **Kết quả sau khi triển khai `v1.1.0` xử lý cả 3 lỗi gốc ở mục 4:** `ECE` giảm **4.1×** (`0.0983 → 0.0238`), `Brier` giảm **40%** (`0.0262 → 0.0158`), `xa_hoi_tong_hop` tăng `0.4865 → 0.5185` (kéo `html` μF1 `+0.0263`), `che_tai_xu_phat` tăng `0.5833 → 0.6087`, `quy_dinh_nghia_vu` tăng `0.6154 → 0.6364` (ngưỡng hạ gọn từ `0.83 → 0.4471`).

---

## 2. Controlled Ablation: Tách Bạch Dữ Liệu vs Kiến Trúc (`v0.2.0` → `v0.3.1`)

Ở `v0.3.0`, khi đồng thời đổi kiến trúc (`BiGRU-Attn` → `Mini Transformer`) và sửa lỗi `LabelMapper` (`always_domains: ["phap_luat_hanh_chinh"]`), `Micro-F1` tăng mạnh (`0.7323 → 0.7923`) nhưng `Macro-F1` lại tụt (`0.7570 → 0.7041`). Thay vì đoán mò, `v0.3.1` khóa chặt phép thử **kiểm soát biến** (giữ 100% dữ liệu `v0.3`, khôi phục 100% kiến trúc `v0.2`, kiểm chứng bằng unit test `test_v031_ablation_config.py`):

- **Tác động của Dữ liệu (`v0.2.0` → `v0.3.1`, cùng `BiGRU-Attn`)**:
  - `phap_luat_hanh_chinh` F1 nhảy vọt **`0.6405 → 0.9810`** (`+0.3405`, xóa bỏ 54 FN ở các luật chuyên ngành).
  - `Micro-F1` tăng `+0.0811` (`0.7323 → 0.8134`), `Subset Accuracy` tăng `+0.0915` (`0.2606 → 0.3521`).
- **Tác động của Kiến trúc (`v0.3.0` vs `v0.3.1`, cùng dữ liệu `v0.3`)**:
  - `BiGRU-Attn` thắng `Mini Transformer` **`+0.0631 Macro-F1`** (`0.7672` vs `0.7041`) và **`+0.0211 Micro-F1`**.
  - **Lý giải kỹ thuật**: Với ~16k chunk huấn luyện từ đầu (không pretrain), **inductive bias tuần tự + gated recurrence** của BiGRU kết hợp `pack_padded_sequence` học cấu trúc cụm từ pháp lý tiếng Việt hiệu quả hơn Self-Attention không có pretraining.

---

## 3. Debug Toán Học Knowledge Distillation (`v0.5.0` → `v0.5.1`)

Ở lần chạy `v0.5.0`, hàm mất mát chưng cất ban đầu là:
$$\mathcal{L}_{v0.5.0} = (1 - \alpha)\,\mathcal{L}_{\text{ASL}} + \alpha\,T^2\,\text{BCEWithLogits}(z_s / T, \sigma(z_t / T))$$

Quan sát `training_report.json` phát hiện **lệch thang đo ~50:1**:
- `ASL` (`val_loss`) chỉ ở bậc `0.018–0.045` nhờ focal weight $(1 - p_t)^\gamma$ nén mẫu âm dễ.
- `T² · BCE` (`T=2.0`, `α=0.6`) có **sàn entropy hằng** $H(p_t) \approx 0.55$ và bị nhân `T² = 4.0`, khiến `train_loss ≈ 1.33` (**~98% gradient đến từ Teacher**).
- Hệ quả: các nhãn mà Student vốn mạnh hơn Teacher nhờ token `<table>` và `ASL` bị kéo tụt (`bang_bieu_so_lieu`: `0.974 → 0.895`, `che_tai_xu_phat`: `0.609 → 0.522`).

**Cách sửa ở `v0.5.1`**: Chuyển sang **Bernoulli KL Divergence thuần** (trừ trực tiếp $H(p_t)$ để loss về đúng `0.0` khi $z_s = z_t$), bỏ nhân `T²`, và đặt `α = 0.25, T = 1.5`:
$$\mathcal{L}_{v0.5.1} = 0.75\,\mathcal{L}_{\text{ASL}}(z_s, y) + 0.25\,\left[\text{BCEWithLogits}(z_s / T, p_t) - H(p_t)\right]$$

**Kết quả thực đo**:
- `train_loss` giảm mượt `0.0627 → 0.0052` (thay vì kẹt ở sàn `1.33`).
- `Macro-F1` bật **`+0.0151`** (`0.7602 → 0.7753`), **vượt chính Teacher `XLM-R-base` (`0.7732`)**.
- Student giữ đồng thời **điểm mạnh ngữ nghĩa của Teacher** (`tai_chinh_ngan_hang`: `0.638 → 0.815`, `hieu_luc_thi_hanh`: `0.743 → 0.839`, `giao_duc_dao_tao`: `0.933 → 0.968`) và **điểm mạnh cấu trúc của Student** (`y_te_suc_khoe`: `1.000`, `bang_bieu_so_lieu`: `0.947`, `che_tai_xu_phat`: `0.583`).

---

## 4. Error Analysis Thực Tế trên `eval/rag_gold_v1.jsonl` (Champion `v0.5.1`)

Chạy phân tích lỗi trực tiếp trên `artifacts/v0.5.1` (`onnx-int8`) cho 3 nhãn có F1 thấp nhất:

| Nhãn | Gold F1 | FP | FN | Threshold ($\tau_c$) | Nguyên nhân gốc chính |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `xa_hoi_tong_hop` | `0.4865` | 15 | 4 | `0.53` | Bias nguồn dữ liệu (Wikipedia default domain) |
| `che_tai_xu_phat` | `0.5833` | 6 | 4 | `0.56` | Nhầm mệnh đề điều kiện/loại trừ với quy định phạt |
| `quy_dinh_nghia_vu` | `0.6154` | 9 | 16 | `0.83` | **Threshold shift** từ tập val bạc sang văn bản thật |

### Các ca lỗi tiêu biểu
1. **FP — `che_tai_xu_phat` (`prob = 0.9538`, ngưỡng `0.56`)**:
   - *Tài liệu*: `Luật số 16-2026-QH16 luật Hòa giải ở cơ sở` — *Điều 8. Tiêu chuẩn của hòa giải viên* (nhãn chuẩn: `phap_luat_hanh_chinh`, `quy_dinh_nghia_vu`).
   - *Phân tích*: Dù `LabelMapper` đã lọc một số mẫu phủ định (`không đang bị xử phạt`), model vẫn nhạy quá mức với sự xuất hiện của các cụm từ liên quan đến chế tài trong **bối cảnh tiêu chuẩn/ngoại lệ** (*Điều 3, Điều 8*).
2. **FN — `quy_dinh_nghia_vu` (`prob = 0.0872` & `0.1006`, ngưỡng `0.83`)**:
   - *Tài liệu*: `Luật An ninh mạng` (*Điều 10*) và `Luật Quy hoạch đô thị` (*Điều 1*).
   - *Phân tích*: Trên tập `val` bạc, `quy_dinh_nghia_vu` đạt F1 `0.995`, đẩy ngưỡng tối ưu lên tới **`0.83`**. Khi gặp văn bản thật diễn đạt nghĩa vụ ngầm định (*"Thủ tướng Chính phủ ban hành..."*, *"UBND cấp tỉnh tổ chức lập..."* thay vì từ khóa *"có trách nhiệm"*), xác suất rớt dưới `0.83` gây 16 FN.
3. **FP — `xa_hoi_tong_hop` (`prob = 0.9967`, ngưỡng `0.53`)**:
   - *Tài liệu*: `Quốc hội Việt Nam` (`html` Wikipedia, bảng danh sách Ủy ban Quốc hội).
   - *Phân tích*: Cấu hình `default_domain: "xa_hoi_tong_hop"` cho Wikipedia giúp tăng phủ nhưng khiến model học thiên lệch rằng phong cách bách khoa/HTML đồng nghĩa với `xa_hoi_tong_hop`.

### Hướng cải thiện tiếp theo (nếu làm `v1.1.0`)
- **Active Learning / Human-in-the-loop**: Chọn 300–500 chunk bất định nhất từ `rag.db` (gần ngưỡng `τ_c`) để gán nhãn tay bổ sung thay vì tiếp tục tinh chỉnh luật từ khóa.
- **Calibration / Threshold Cap**: Giới hạn trần ngưỡng (`max_threshold = 0.70`) cho các nhãn bị *silver-overconfident* như `quy_dinh_nghia_vu`.

---

## 5. Engineering Trade-offs & Production Decisions

| Quyết định | Lựa chọn | Đánh đổi / Lý do |
| :--- | :--- | :--- |
| Phục vụ model nào? | `BiGRU-Attn` Student (`11.0 MB` INT8) thay vì `XLM-R` (`1.1 GB`) | Giảm **100×** kích thước, chạy CPU `11.4–11.6 ms/chunk`, **0 thư viện Hugging Face** khi serve, lại cao hơn Teacher `+0.0021 Macro-F1`. |
| Kiến trúc repo | `uv` workspace tách `tagger-infer` / `tagger-train` | Triệt tiêu hoàn toàn train–serve skew (dùng chung `nn.Module`, tokenizer, `artifact.py`) và giữ Docker image production tối giản. |
| Chiến lược đánh giá | `rag.db` chỉ đọc (`?mode=ro`) + tách 100% nguồn train | Chấp nhận điểm Gold thấp hơn điểm test bạc (`0.775` vs `0.826`) để đảm bảo con số phản ánh trung thực khả năng tổng quát hóa ngoài đời. |
| Backend CPU | `onnx` / `onnx-int8` mặc định | Tăng tốc **`3.6×`** ở `batch=1` (`41.6 → 11.4 ms`) và đạt `179.9 chunks/sec` ở `batch=64` với sai số logit chỉ `1.7e-6`. |
