# III. PROPOSED METHOD

## A. Overview

Phương pháp đề xuất xây dựng một mô hình nhận diện cảm xúc học tập từ video dựa trên kiến trúc **Dual-Stream CLIP** kết hợp **Prompt Learning**. Mô hình nhận đầu vào là một đoạn video chứa hình ảnh sinh viên trong lớp học, xử lý đồng thời hai luồng thông tin: **(1) Face Stream** — trích xuất biểu cảm khuôn mặt vi mô, và **(2) Body/Context Stream** — phân tích tư thế cơ thể và hành vi. Hai luồng đặc trưng được hợp nhất và so sánh với các biểu diễn ngữ nghĩa (text features) từ Prompt Learner để phân loại cảm xúc.

Hình 1 minh họa kiến trúc tổng quan của phương pháp đề xuất, bao gồm **Visual Branch** (phía trên) và **Text Branch** (phía dưới).

![Hình 1: Kiến trúc tổng quan mô hình RAPT-CLIP-RAER](/Users/macbook/.gemini/antigravity/brain/d79b205a-8680-4382-8491-e6df17e1ffa4/model.png)

Mô hình xử lý video đầu vào qua hai nhánh song song dựa trên CLIP ViT-B/16 [1]. Ở **Visual Branch**, mỗi frame trong video được crop thành hai vùng — khuôn mặt (face) và cơ thể (body) — rồi đưa qua CLIP Image Encoder để tạo ra các patch tokens. Riêng nhánh face, một **Expression-Aware Adapter (EAA)** [3] được thêm vào sau encoder để adapt đặc trưng pretrained cho nhận diện biểu cảm vi mô mà không phá hủy knowledge gốc. Chuỗi frame features từ mỗi nhánh được đưa qua **Temporal Transformer** [5] với **Attention Pooling** để mô hình hóa thông tin thời gian và tự động tập trung vào các frame chứa cảm xúc rõ ràng nhất. Hai đặc trưng temporal từ face và body sau đó được nối (concat) và chiếu qua một lớp fully-connected để tạo ra biểu diễn đa phương thức hợp nhất (fused visual feature).

Ở **Text Branch**, thay vì sử dụng text prompts cố định, mô hình sử dụng **Prompt Learner** [6] với các learnable context vectors được tối ưu cùng với quá trình huấn luyện. Mỗi lớp cảm xúc có nhiều prompts khác nhau (prompt ensembling) để tăng tính robust. Song song đó, các **hand-crafted semantic descriptors** mô tả chi tiết biểu hiện hành vi của từng cảm xúc cũng được encode thành text features, phục vụ cho **MI Loss** [9] — một hàm mất mát contrastive giúp align learnable prompts với semantic knowledge và ngăn overfitting.

Biểu diễn visual cuối cùng được so sánh với text features qua **cosine similarity** [1] để tạo logits phân loại. Bằng cách kết hợp đồng thời thông tin biểu cảm khuôn mặt, tư thế cơ thể, ngữ cảnh thời gian, và mô tả ngữ nghĩa chi tiết, mô hình nắm bắt hiệu quả sự phong phú về ngữ nghĩa của cảm xúc trong môi trường lớp học, từ đó cải thiện đáng kể hiệu suất nhận diện trong các tình huống phức tạp.

---

## B. Input Processing

Đầu vào của mô hình là một đoạn video V gồm F frames ghi lại hình ảnh sinh viên trong lớp học. Quá trình tiền xử lý gồm các bước:

**Bước 1 — Temporal Sampling:** Video V được chia thành T = 16 segments có độ dài bằng nhau. Từ mỗi segment, 1 frame được chọn ngẫu nhiên (random sampling khi train, center sampling khi test), tạo ra chuỗi T frames đại diện:

```
V = {I₁, I₂, ..., I_F}  →  sampling  →  {I'₁, I'₂, ..., I'_T}    (T = 16 frames)
```

**Bước 2 — Face & Body Cropping:** Với mỗi frame I'ₜ, sử dụng face bounding box (từ annotation) để crop:
- **Face crop** I_t^face: vùng khuôn mặt, chứa biểu cảm vi mô (nét mày, mắt, miệng)
- **Body crop** I_t^body: vùng cơ thể, chứa tư thế, hành vi (gục đầu, viết bài, ngáp, ...)

**Bước 3 — Resize & Normalization:** Cả hai crops được resize về kích thước chuẩn 224 × 224 pixels và chuẩn hóa theo CLIP:

```
I_t^face, I_t^body ∈ ℝ^(3 × 224 × 224)

Normalize: mean = [0.481, 0.458, 0.408], std = [0.269, 0.261, 0.276]
```

**Bước 4 — Data Augmentation (chỉ khi train):** ColorJitter, RandomGrayscale (p=0.2), RandomRotation (±4°), RandomHorizontalFlip (p=0.5).

Sau tiền xử lý, đầu vào cho mỗi sample là hai tensor 5 chiều:

```
image_face ∈ ℝ^(N × T × 3 × 224 × 224)
image_body ∈ ℝ^(N × T × 3 × 224 × 224)
```

trong đó N là batch size, T = 16 là số segments.

---

## C. CLIP Vision Transformer (ViT-B/16)

Mô hình sử dụng **CLIP ViT-B/16** [1] làm backbone cho trích xuất đặc trưng hình ảnh. CLIP (Contrastive Language-Image Pre-training) [1] được huấn luyện trên 400 triệu cặp ảnh-text, cung cấp khả năng biểu diễn hình ảnh phong phú và liên kết chặt chẽ giữa thị giác và ngôn ngữ. Kiến trúc ViT (Vision Transformer) [2] chia ảnh thành các patch tokens và xử lý qua Transformer encoder.

Cho một ảnh đầu vào I có kích thước H × W × 3 (với H = W = 224), ViT chia ảnh thành các patch có kích thước P × P = 16 × 16 pixels, tạo ra N = (H/P) × (W/P) = 14 × 14 = 196 patch tokens:

**Công thức (1) — Patch Embedding:**

```
z₀ = [x_cls ; x₁·E ; x₂·E ; ... ; x_N·E] + E_pos
```

trong đó:
- `xᵢ ∈ ℝ^(P²·3)` là patch thứ i được flatten thành vector 1 chiều
- `E ∈ ℝ^(P²·3 × d)` là patch projection matrix (d = 768)
- `x_cls` là [CLS] token — token đặc biệt đại diện cho toàn bộ ảnh
- `E_pos ∈ ℝ^((N+1) × d)` là learnable positional embedding

Qua L = 12 Transformer layers, mỗi layer gồm Multi-head Self-Attention (MSA) và Feed-Forward Network (FFN):

**Công thức (2) — Transformer Layer:**

```
z'_l = MSA(LN(z_{l-1})) + z_{l-1}        (residual connection sau MSA)
z_l  = FFN(LN(z'_l)) + z'_l               (residual connection sau FFN)
```

Đặc trưng đầu ra của ViT là [CLS] token qua projection:

**Công thức (3) — Visual Feature Output:**

```
v = Proj(LN(z_L^[CLS])) ∈ ℝ^512
```

---

## D. Dual-Stream Architecture

Mỗi frame Iₜ trong video được xử lý qua hai streams song song:

**Face Stream:** Crop vùng khuôn mặt dựa trên face bounding box:

**Công thức (4) — Face Feature Extraction:**

```
v_t^face = ViT(I_t^face) ∈ ℝ^512
```

**Body Stream:** Crop vùng cơ thể dựa trên body bounding box:

**Công thức (5) — Body Feature Extraction:**

```
v_t^body = ViT(I_t^body) ∈ ℝ^512
```

Hai streams chia sẻ cùng một CLIP ViT backbone (shared weights), giúp giảm số lượng tham số và tận dụng pretrained knowledge.

---

## E. Expression-Aware Adapter (EAA)

CLIP được huấn luyện trên dữ liệu general-purpose, chưa tối ưu cho nhận diện biểu cảm khuôn mặt. Lấy cảm hứng từ kỹ thuật adapter trong vision-language models [3], để adapt CLIP cho facial expression recognition mà không phá hủy pretrained knowledge, chúng tôi thêm một **Expression-Aware Adapter (EAA)** chỉ cho Face Stream.

EAA sử dụng kiến trúc **bottleneck** với residual connection [16]:

**Công thức (6) — EAA Adapter:**

```
EAA(v) = v + f_adapter(v)
```

trong đó f_adapter là một mạng fully-connected:

**Công thức (7) — Bottleneck Structure:**

```
h₁ = ReLU(v · W_down)              (down-projection: 512 → 128)
h₂ = Dropout(h₁, p=0.5)
h₃ = ReLU(h₂ · W_up)              (up-projection: 128 → 512)
f_adapter(v) = Dropout(h₃, p=0.5)
```

với:
- `W_down ∈ ℝ^(512 × 128)` — down-projection (reduction ratio = 4)
- `W_up ∈ ℝ^(128 × 512)` — up-projection
- Dropout rate = 0.5 sau mỗi ReLU

Adapter chỉ thêm 512 × 128 + 128 × 512 = 131,072 tham số (~0.15% so với ViT-B/16), giúp mô hình học được các biểu cảm vi mô mà không làm mất pretrained representations.

Sau EAA, đặc trưng face frame t trở thành:

**Công thức (8) — Adapted Face Feature:**

```
v̂_t^face = EAA(v_t^face) = v_t^face + f_adapter(v_t^face)
```

---

## F. Temporal Modeling with Attention Pooling

Cảm xúc trong video không đồng đều — các frame "đỉnh điểm" (peak emotion) mang nhiều thông tin hơn các frame trung tính. Lấy ý tưởng từ Temporal Shift Module [4] và Transformer [5], chúng tôi sử dụng **Temporal Transformer** kết hợp **Attention Pooling**.

Chuỗi đặc trưng temporal cho mỗi stream:

**Công thức (9) — Temporal Feature Sequence:**

```
X^face = [v̂₁^face, v̂₂^face, ..., v̂_T^face] ∈ ℝ^(T × 512)

X^body = [v₁^body, v₂^body, ..., v_T^body] ∈ ℝ^(T × 512)
```

Thêm learnable positional embedding để encode thứ tự thời gian:

**Công thức (10) — Positional Encoding:**

```
X̃ = X + P_pos
```

trong đó `P_pos ∈ ℝ^(T × 512)` là learnable positional embedding.

**Multi-Head Self-Attention (MSA):**

Temporal Transformer gồm L = 1 layer. Cho đầu vào X̃ ∈ ℝ^(T × d), tính Query, Key, Value:

**Công thức (11) — Q, K, V Projection:**

```
Q = X̃ · W^Q       (Query)
K = X̃ · W^K       (Key)
V = X̃ · W^V       (Value)
```

trong đó `W^Q, W^K, W^V ∈ ℝ^(d × d_k)`.

Với h = 8 heads và d_k = 64 (dim per head), mỗi head tính:

**Công thức (12) — Scaled Dot-Product Attention:**

```
Attention(Qᵢ, Kᵢ, Vᵢ) = Softmax(Qᵢ · Kᵢᵀ / √d_k) · Vᵢ
```

Giải thích:
- `Qᵢ · Kᵢᵀ` tính similarity giữa mọi cặp frames
- Chia cho `√d_k = √64 = 8` để ổn định gradient
- Softmax chuẩn hóa thành attention weights
- Nhân với Vᵢ để lấy weighted combination

**Công thức (13) — Multi-Head Concatenation:**

```
MSA(X̃) = Concat(head₁, head₂, ..., head₈) · W^O
```

trong đó `W^O ∈ ℝ^(h·d_k × d) = ℝ^(512 × 512)` là output projection.

**Công thức (14) — Feed-Forward Network:**

```
FFN(x) = Dropout(GELU(x · W₁ + b₁)) · W₂ + b₂
```

trong đó `W₁ ∈ ℝ^(512 × 1024)`, `W₂ ∈ ℝ^(1024 × 512)`.

GELU activation:

```
GELU(x) = 0.5 · x · (1 + tanh(√(2/π) · (x + 0.044715 · x³)))
```

Toàn bộ Transformer layer [5] với residual connections [16] và Pre-LayerNorm [18]:

**Công thức (15) — Full Transformer Layer:**

```
H' = MSA(LN(X̃)) + X̃           (self-attention + residual)
H  = FFN(LN(H')) + H'           (feed-forward + residual)
```

**Attention Pooling:**

Thay vì sử dụng mean pooling hoặc [CLS] token, chúng tôi sử dụng **Attention Pooling** để tự động học trọng số quan trọng cho từng frame. Cho output H = [h₁, h₂, ..., h_T] ∈ ℝ^(T × 512):

**Công thức (16) — Attention Score:**

```
eₜ = w₂ᵀ · tanh(W₁ · hₜ + b₁) + b₂
```

**Công thức (17) — Attention Weights (Softmax):**

```
αₜ = exp(eₜ) / Σⱼ₌₁ᵀ exp(eⱼ)
```

**Công thức (18) — Weighted Sum:**

```
f = Σₜ₌₁ᵀ αₜ · hₜ ∈ ℝ^512
```

Áp dụng cho cả hai streams:

```
f_face = AttnPool(TemporalTransformer(X^face)) ∈ ℝ^512
f_body = AttnPool(TemporalTransformer(X^body)) ∈ ℝ^512
```

---

## G. Feature Fusion

Hai luồng đặc trưng được hợp nhất bằng phép **concatenation** và chiếu xuống không gian 512 chiều:

**Công thức (20) — Concatenation:**

```
f_concat = [f_face ; f_body] ∈ ℝ^1024
```

**Công thức (21) — Projection:**

```
f_fused = W_proj · f_concat + b_proj ∈ ℝ^512
```

trong đó `W_proj ∈ ℝ^(512 × 1024)` là projection weight.

**Công thức (22) — L2 Normalization:**

```
f̂_fused = f_fused / ‖f_fused‖₂
```

---

## H. Prompt Learning & Text-driven Classification

**Prompt Learner — Learnable Context Vectors:**

Thay vì sử dụng text cố định như "A photo of [class name]", lấy cảm hứng từ CoOp [6] và kỹ thuật hierarchical prompt learning [7], chúng tôi sử dụng **Prompt Learner** với các learnable context vectors được tối ưu trong quá trình huấn luyện.

Cho C = 5 classes, mỗi class c có prompt format:

**Công thức (23) — Prompt Structure:**

```
p_c = [SOS] [ctx₁ᶜ] [ctx₂ᶜ] ... [ctx₈ᶜ] [class_c] [EOS]
```

trong đó:
- `ctxᵢᶜ ∈ ℝ^512` là **class-specific learnable context vector** thứ i cho class c
- M = 8 là số context tokens
- `[class_c]` là token embedding cố định của tên class (e.g., "Fatigue")

Context vectors là **class-specific** — mỗi class c có bộ context riêng {ctx₁ᶜ, ..., ctx₈ᶜ}, tổng cộng C × M = 5 × 8 = 40 learnable vectors.

**Text Encoder:**

Prompts p_c được đưa qua CLIP Text Encoder (Transformer 12 layers):

**Công thức (24) — Text Feature:**

```
t_c = TextEncoder(p_c) ∈ ℝ^512
```

**Prompt Ensembling:**

Để tăng tính robust, mỗi class c có K = 3 prompts khác nhau:

**Công thức (25) — Average Ensembling:**

```
t̄_c = (1/K) · Σₖ₌₁ᴷ t_c^(k)
```

**Cosine Similarity Classification:**

**Công thức (26) — Logit:**

```
logit_c = (f̂_fused · t̄_c) / (‖f̂_fused‖ · ‖t̄_c‖ · τ)
```

trong đó τ = 0.07 là temperature parameter.

**Công thức (27) — Prediction:**

```
ŷ = argmax_c (logit_c)
```

**Hand-crafted Semantic Descriptors:**

Ngoài learnable prompts, mô hình sử dụng các **hand-crafted semantic descriptors** — mô tả chi tiết bằng ngôn ngữ tự nhiên cho từng class cảm xúc. Ví dụ cho class **Fatigue**:
> "A student with droopy eyelids, head tilting down, showing signs of tiredness and sleepiness."

**Công thức (28) — Hand-crafted Text Feature:**

```
d_c = TextEncoder(descriptor_c) ∈ ℝ^512
```

---

## I. Loss Functions

**Công thức (29) — Tổng Loss:**

```
L = L_LDAM + λ_MI · L_MI + λ_DC · L_DC
```

trong đó λ_MI = λ_DC = 0.1.

**1) LDAM Loss — Label-Distribution-Aware Margin Loss:**

Dữ liệu RAER có phân phối không đều (class Neutrality chiếm đa số). LDAM Loss [8] giải quyết vấn đề class imbalance bằng cách thêm margin khác nhau cho mỗi class:

**Công thức (30) — LDAM Loss:**

```
L_LDAM = -log( exp(s · (z_y - Δ_y)) / Σⱼ₌₁ᶜ exp(s · zⱼ) )
```

trong đó:
- `zⱼ = logit_j` là logit cho class j
- `y` là ground truth label
- `s = 30` là scaling factor
- `Δ_y` là class-dependent margin

**Công thức (31) — Class-dependent Margin:**

```
Δⱼ = (1 / ⁴√nⱼ) · (Δ_max / max_k(1 / ⁴√nₖ))
```

với `nⱼ` là số mẫu của class j, `Δ_max = 0.8`.

**2) MI Loss — Mutual Information Alignment:**

MI Loss [9] align các **learnable text features** với **hand-crafted text features**, ngăn learnable prompts overfitting. Kỹ thuật này lấy cảm hứng từ contrastive learning trong CLIP [1].

**Công thức (32) — Similarity Matrix:**

```
Sᵢⱼ = (tᵢ · dⱼ) / τ_MI
```

**Công thức (33) — MI Loss (Bidirectional Cross-Entropy):**

```
L_MI = (1/2) · [CE(S_l→h, y_id) + CE(S_h→l, y_id)]
```

trong đó `y_id = [0, 1, 2, ..., C-1]` là identity labels.

**3) DC Loss — Decorrelation Loss:**

**Công thức (34) — DC Loss:**

```
L_DC = (1 / C·(C-1)) · Σᵢ≠ⱼ (tᵢ · tⱼ / (‖tᵢ‖ · ‖tⱼ‖))²
```

**4) Loss Scheduling — Ramp-up/Ramp-down:**

**Công thức (35) — Ramp-up:**

```
λ(e) = 0                                        nếu e < e_warmup
λ(e) = λ_max · (e - e_warmup) / (E - e_warmup)  nếu e ≥ e_warmup
```

**Công thức (36) — Ramp-down:**

```
λ(e) = 0                                        nếu e < e_warmup
λ(e) = λ_max · (E - e) / (E - e_warmup)         nếu e ≥ e_warmup
```

trong đó e là epoch hiện tại, e_warmup = 5, E = 20.

---

## J. Training Strategy

Sử dụng **AdamW** [17] optimizer với learning rate khác nhau cho từng nhóm tham số:

| Nhóm tham số | Learning Rate | Vai trò |
|--------------|---------------|---------|
| Image Encoder (ViT) | 1 × 10⁻⁶ | Fine-tune nhẹ, giữ pretrained knowledge |
| Prompt Learner | 3 × 10⁻⁴ | Học nhanh context vectors |
| Face Adapter (EAA) | 1 × 10⁻⁴ | Adapt nhanh cho facial expression |
| Phần còn lại | 2 × 10⁻⁵ | Temporal Transformer, Projection FC |

Weight decay = 0.005 cho regularization.

**Learning Rate Scheduler:** MultiStepLR — giảm LR theo factor γ = 0.1 tại epochs 10, 15, 20.

**WeightedRandomSampler:** Trọng số nghịch đảo tần suất `wᵢ = 1 / n_{yᵢ}` để tạo balanced mini-batches.

**Mixed Precision Training (AMP):** Forward pass FP16, backward pass FP32, Text Encoder force FP32.

**Gradient Clipping:** Clip gradient norm = 1.0 để ổn định training.

---

## K. Evaluation

**Công thức (40) — UAR (Unweighted Average Recall):**

```
UAR = (1/C) · Σ_{c=1}^{C} (TP_c / (TP_c + FN_c))
```

**Công thức (41) — WAR (Weighted Average Recall / Accuracy):**

```
WAR = Σ_{c=1}^{C} TP_c / Σ_{c=1}^{C} (TP_c + FN_c)
```

**Công thức (42) — Test-Time Augmentation (TTA):**

```
ŷ = argmax_c (1/N_aug) · Σ_{a=1}^{N_aug} logit_c(Aug_a(I))
```

---

## Tóm tắt các tham số chính

| Tham số | Giá trị |
|---------|---------|
| Backbone | CLIP ViT-B/16 (pretrained) |
| Image size | 224 × 224 |
| Patch size | 16 × 16 |
| Visual feature dim | 512 |
| Temporal segments | T = 16 |
| Temporal Transformer layers | L = 1 |
| Attention heads | h = 8, dim_head = 64 |
| FFN hidden dim | 1024 |
| Context tokens | M = 8, class-specific |
| Prompts per class | K = 3 (ensembling) |
| Adapter reduction | r = 4 (512 → 128 → 512) |
| Loss | LDAM + MI (λ=0.1) + DC (λ=0.1) |
| Optimizer | AdamW, weight_decay=0.005 |
| Main LR | 2×10⁻⁵ |
| Epochs | 20 |
| Batch size | 4 |
| MI/DC warmup | 5 epochs |
| Temperature τ | 0.07 |
| LDAM scale s | 30 |
| LDAM max margin | 0.8 |

---

## References

[1] A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision," in *Proc. ICML*, 2021.

[2] A. Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale," in *Proc. ICLR*, 2021.

[3] Z. Zheng et al., "Hierarchical Cross-modal Prompt Learning for Vision-Language Models," in *Proc. ICCV*, 2025.

[4] J. Lin et al., "TSM: Temporal Shift Module for Efficient Video Understanding," in *Proc. ICCV*, 2019.

[5] A. Vaswani et al., "Attention Is All You Need," in *Proc. NeurIPS*, 2017.

[6] K. Zhou et al., "Learning to Prompt for Vision-Language Models," *Int. J. Comput. Vis. (IJCV)*, vol. 130, pp. 2337–2348, 2022.

[7] K. Zhou et al., "Conditional Prompt Learning for Vision-Language Models," in *Proc. CVPR*, 2022.

[8] K. Cao et al., "Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss," in *Proc. NeurIPS*, 2019.

[9] Y. Zhang et al., "CLIP-CAER: Context-Aware Emotion Recognition with CLIP," 2024.

[10] N. Le et al., "Uncertainty-Aware Label Distribution Learning for Facial Expression Recognition," in *Proc. WACV*, 2023.

[11] J. Kossaifi et al., "EMOTIC: Emotions in Context Dataset," in *Proc. CVPR Workshop*, 2017.

[12] J. Lee et al., "Context-Aware Emotion Recognition Networks," in *Proc. ICCV*, 2019.

[13] MSC-Trans, "A Multi-Feature-Fusion Network with Encoding Structure for Student Engagement Detecting," 2025.

[14] CMOSE, "Student Engagement Dataset," in *Proc. CVPR Workshop*, 2024.

[15] A. Gupta et al., "DAiSEE: Towards User Engagement Recognition in the Wild," 2019.

[16] K. He et al., "Deep Residual Learning for Image Recognition," in *Proc. CVPR*, 2016.

[17] I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization," in *Proc. ICLR*, 2019.

[18] J. L. Ba et al., "Layer Normalization," *arXiv:1607.06450*, 2016.
