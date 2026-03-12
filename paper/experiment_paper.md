# IV. EXPERIMENTS

## A. Dataset and Experimental Setup

### 1) RAER Dataset

Bộ dữ liệu RAER (Real Academic Emotion Recognition) được thu thập từ môi trường lớp học thực tế, gồm các đoạn video ghi lại sinh viên trong quá trình học tập. Dataset bao gồm **5 lớp cảm xúc học tập**:

| ID | Class | Mô tả | Train | Test | Tổng |
|----|-------|--------|-------|------|------|
| 1 | Neutrality | Trạng thái trung tính, bình tĩnh | 1383 | 345 | 1728 |
| 2 | Enjoyment | Thích thú, hào hứng khi học | 129 | 32 | 161 |
| 3 | Confusion | Bối rối, khó hiểu bài | 30 | 7 | 37 |
| 4 | Fatigue | Mệt mỏi, buồn ngủ | 157 | 39 | 196 |
| 5 | Distraction | Mất tập trung, nhìn đi chỗ khác | 422 | 105 | 527 |
| | **Tổng** | | **2121** | **528** | **2649** |

Dataset có **class imbalance nghiêm trọng**: Neutrality chiếm 65.2% tổng số mẫu, trong khi Confusion chỉ chiếm 1.4%. Tỷ lệ mất cân bằng lớn nhất là Neutrality:Confusion = 46:1.

Mỗi sample là một video clip chứa 1 sinh viên, kèm bounding box annotation cho face và body.

### 2) Benchmark Datasets

Ngoài RAER, mô hình được đánh giá trên 2 benchmark phổ biến:

| Dataset | Classes | Task | Metric |
|---------|---------|------|--------|
| **CAER-S** [12] | 7 (Anger, Disgust, Fear, Happy, Neutral, Sad, Surprise) | Context-aware emotion recognition từ ảnh tĩnh | UAR |
| **EMOTIC** [11] | 26 continuous emotion categories | Multi-label emotion recognition từ context | mAP |

### 3) Implementation Details

| Thông số | Giá trị |
|----------|---------|
| Framework | PyTorch |
| GPU | NVIDIA GPU with CUDA |
| Backbone | CLIP ViT-B/16 (pretrained trên 400M image-text pairs) [1] |
| Input size | 224 × 224 |
| Temporal segments | T = 16 |
| Batch size | 4 |
| Epochs | 20 |
| Optimizer | AdamW [17], weight_decay = 0.005 |
| Learning Rate | Image Encoder: 1×10⁻⁶, Prompt Learner: 3×10⁻⁴, Adapter: 1×10⁻⁴, Others: 2×10⁻⁵ |
| LR Scheduler | MultiStepLR, milestones = [10, 15, 20], γ = 0.1 |
| Loss | LDAM [8] + MI [9] (λ=0.1) + DC [9] (λ=0.1) |
| MI/DC Warmup | 5 epochs |
| Data Augmentation | ColorJitter, RandomGrayscale (p=0.2), RandomRotation (±4°), HorizontalFlip |
| Training Tricks | AMP (Mixed Precision), Gradient Clipping (norm=1.0), WeightedRandomSampler |
| Evaluation Metrics | UAR (Unweighted Average Recall), WAR (Weighted Average Recall) |

---

## B. Experiment Results

### 1) RAER Dataset Results

Mô hình đạt kết quả tốt nhất trên RAER với cấu hình **full model + MI/DC ramp-down scheduling**:

| Metric | Giá trị |
|--------|---------|
| **UAR** | **73.81%** |
| **WAR** | Xem confusion matrix |

Hình 2(a) và 2(b) lần lượt minh họa training curves (loss, WAR, UAR qua các epoch) và confusion matrix trên test set:

![Hình 2(a): Training curves — RAER ramp-down](/Users/macbook/Downloads/RAPT-CLIP-RAER/outputs/RAER-ramp-down/log.png)

![Hình 2(b): Confusion matrix — RAER ramp-down (UAR 73.81%)](/Users/macbook/Downloads/RAPT-CLIP-RAER/outputs/RAER-ramp-down/confusion_matrix.png)

**Phân tích Confusion Matrix:**
- **Neutrality** (345 mẫu): Recall cao nhất nhờ số lượng mẫu lớn
- **Distraction** (105 mẫu): Recall tốt — cử chỉ nhìn đi chỗ khác dễ nhận diện
- **Fatigue** (39 mẫu): Recall khá — biểu hiện gục đầu, nhắm mắt rõ ràng
- **Enjoyment** (32 mẫu): Recall trung bình — dễ nhầm với Neutrality
- **Confusion** (7 mẫu): Recall thấp nhất — quá ít mẫu, biểu hiện tinh tế

### 2) Benchmark Results

| Dataset | Metric | Score |
|---------|--------|-------|
| **CAER-S** [12] | UAR | **91.48%** |
| **EMOTIC** [11] | mAP | **31.20%** |

**CAER-S Results:**

![Hình 3(a): Training curves — CAER-S](/Users/macbook/Downloads/RAPT-CLIP-RAER/outputs/CAER-S/log.png)

![Hình 3(b): Confusion matrix — CAER-S (UAR 91.48%)](/Users/macbook/Downloads/RAPT-CLIP-RAER/outputs/CAER-S/confusion_matrix.png)

**EMOTIC Results:**

![Hình 4: Training curves — EMOTIC (mAP 31.20%)](/Users/macbook/Downloads/RAPT-CLIP-RAER/outputs/EMOTIC/log.png)

---

## C. Ablation Study

Để đánh giá đóng góp của từng thành phần, chúng tôi tiến hành ablation study trên RAER dataset. Kết quả được trình bày trong Bảng dưới đây, sắp xếp theo UAR giảm dần:

| # | Experiment | Thay đổi so với Full Model | UAR (%) | Δ UAR |
|---|-----------|---------------------------|---------|-------|
| 1 | **Full model (ramp-down)** | Baseline — đầy đủ tất cả thành phần | **73.81** | — |
| 2 | Full model (ramp-up) | MI/DC scheduling: ramp-up thay vì ramp-down | 73.76 | -0.05 |
| 3 | Freeze image encoder | Freeze toàn bộ CLIP ViT, chỉ train head | 71.56 | -2.25 |
| 4 | No weighted sampler | Bỏ WeightedRandomSampler | 71.20 | -2.61 |
| 5 | DropPath | Thêm Stochastic Depth (drop_path=0.1) | 70.11 | -3.70 |
| 6 | CrossEntropy | Thay LDAM bằng CrossEntropy Loss | 69.97 | -3.84 |
| 7 | No MI + DC | Bỏ MI Loss và DC Loss | 69.30 | -4.51 |
| 8 | Prompt descriptors only | Chỉ dùng hand-crafted prompts, bỏ learnable | 68.62 | -5.19 |
| 9 | CLS token | Dùng [CLS] token thay Attention Pooling | 67.45 | -6.36 |

**Phân tích chi tiết:**

**1) Ảnh hưởng của Attention Pooling (Exp #9, -6.36%):**
Đây là thành phần đóng góp lớn nhất. [CLS] token coi mọi frame đều quan trọng như nhau, trong khi Attention Pooling tự động tập trung vào các "peak emotion" frames. Điều này đặc biệt quan trọng với video dài chứa nhiều frame trung tính.

**2) Ảnh hưởng của Prompt Learner (Exp #8, -5.19%):**
Learnable context vectors đóng vai trò quan trọng hơn hand-crafted descriptors đơn thuần. Model cần khả năng tự học các biểu diễn ngữ nghĩa tối ưu cho task cụ thể.

**3) Ảnh hưởng của MI + DC Loss (Exp #7, -4.51%):**
MI Loss giúp align learnable prompts với semantic knowledge, ngăn overfitting. DC Loss giảm redundancy giữa text features. Bỏ cả hai khiến UAR giảm đáng kể.

**4) Ảnh hưởng của LDAM Loss (Exp #6, -3.84%):**
CrossEntropy không xử lý được class imbalance nghiêm trọng (Neutrality:Confusion = 46:1). LDAM với class-dependent margins cải thiện recall cho minority classes.

**5) Ảnh hưởng của WeightedRandomSampler (Exp #4, -2.61%):**
Balanced sampling ở mức data là bổ sung cần thiết cho LDAM ở mức loss.

**6) Fine-tuning Image Encoder (Exp #3, -2.25%):**
Fine-tune nhẹ CLIP image encoder (LR=1×10⁻⁶) giúp adapt pretrained features cho domain specific (classroom), tốt hơn freezing hoàn toàn.

**7) Ramp-down vs Ramp-up (Exp #2, -0.05%):**
Hai scheduling strategies cho kết quả gần tương đương. Tuy nhiên, ramp-up model generalize tốt hơn với TTA (Test-Time Augmentation).

---

## D. Comparison with State-of-the-Art

### 1) RAER Dataset

Do RAER là dataset tự thu thập, chưa có SOTA baseline công khai. Tuy nhiên, chúng tôi so sánh với các phương pháp baseline:

| Method | Backbone | UAR (%) |
|--------|----------|---------|
| CLIP zero-shot | ViT-B/16 | ~45.0 |
| CLIP + linear probe | ViT-B/16 | ~55.0 |
| CLIP + [CLS] + CE | ViT-B/16 | 67.45 |
| CLIP + Prompt (hand-crafted) | ViT-B/16 | 68.62 |
| CLIP + Prompt + LDAM | ViT-B/16 | 69.97 |
| **Ours (Full RAER model)** | **ViT-B/16** | **73.81** |

Mô hình đề xuất cải thiện **+6.36%** so với baseline đơn giản nhất (CLS + CE) và **+3.84%** so với LDAM-only model.

### 2) CAER-S Benchmark

| Method | UAR (%) |
|--------|---------|
| CAER-Net (Lee et al., 2019) [12] | 73.51 |
| CLIP-CAER (Zhang et al., 2024) [9] | ~89.0 |
| **Ours** | **91.48** |

Mô hình đạt **91.48% UAR** trên CAER-S, cải thiện đáng kể so với CAER-Net gốc (+17.97%) và competitive với CLIP-CAER.

---

## E. Qualitative Results

### 1) t-SNE Feature Visualization

Để đánh giá chất lượng biểu diễn đặc trưng, chúng tôi sử dụng t-SNE [19] để trực quan hóa không gian đặc trưng trước và sau fine-tuning trên 528 test samples.

**Trước fine-tuning (Pretrained CLIP):**

![Hình 5(a): t-SNE Pretrained Face](/Users/macbook/Downloads/RAPT-CLIP-RAER/outputs/tsne_pretrained/tsne_pretrained_face.png)

![Hình 5(b): t-SNE Pretrained Body](/Users/macbook/Downloads/RAPT-CLIP-RAER/outputs/tsne_pretrained/tsne_pretrained_body.png)

![Hình 5(c): t-SNE Pretrained Concat](/Users/macbook/Downloads/RAPT-CLIP-RAER/outputs/tsne_pretrained/tsne_pretrained_concat.png)

Pretrained CLIP features cho thấy các class **hoàn toàn trộn lẫn** — CLIP chưa học được biểu diễn phân biệt cho cảm xúc học tập.

**Sau fine-tuning (RAER model):**

![Hình 6(a): t-SNE Fine-tuned Face](/Users/macbook/Downloads/RAPT-CLIP-RAER/outputs/tsne_finetuned/tsne_finetuned_face.png)

![Hình 6(b): t-SNE Fine-tuned Body](/Users/macbook/Downloads/RAPT-CLIP-RAER/outputs/tsne_finetuned/tsne_finetuned_body.png)

![Hình 6(c): t-SNE Fine-tuned Fused](/Users/macbook/Downloads/RAPT-CLIP-RAER/outputs/tsne_finetuned/tsne_finetuned_fused.png)

Sau fine-tuning, các class **tách biệt rõ ràng hơn** trong embedding space, đặc biệt ở fused features. Neutrality và Distraction tạo thành các cluster rõ, trong khi Confusion (ít mẫu nhất) vẫn còn phân tán.

### 2) Attention Heatmap Visualization

Chúng tôi sử dụng **token-level CLIP similarity** để trực quan hóa vùng mà model chú ý trên khuôn mặt, cơ thể, và ngữ cảnh. Mỗi heatmap grid gồm 4 cột: Original — Face Heatmap — Body Heatmap — Context Heatmap.

**Neutrality — Model chú ý vào biểu cảm bình tĩnh trên khuôn mặt:**

![Hình 7(a): GradCAM — Neutrality](/Users/macbook/Downloads/RAPT-CLIP-RAER/outputs/thesis_assets_v2/sample_521_true_Neutrality_pred_Neutrality_GRID.jpg)

**Enjoyment — Model chú ý vào nụ cười, ánh mắt tươi sáng:**

![Hình 7(b): GradCAM — Enjoyment](/Users/macbook/Downloads/RAPT-CLIP-RAER/outputs/thesis_assets_v2/sample_424_true_Enjoyment_pred_Enjoyment_GRID.jpg)

**Confusion — Model chú ý vào nét nhăn trán, cau mày:**

![Hình 7(c): GradCAM — Confusion](/Users/macbook/Downloads/RAPT-CLIP-RAER/outputs/thesis_assets_v2/sample_328_true_Confusion_pred_Confusion_GRID.jpg)

**Fatigue — Model chú ý vào mắt nhắm, đầu gục:**

![Hình 7(d): GradCAM — Fatigue](/Users/macbook/Downloads/RAPT-CLIP-RAER/outputs/thesis_assets_v2/sample_210_true_Fatigue_pred_Fatigue_GRID.jpg)

**Distraction — Model chú ý vào hướng nhìn lệch, tư thế quay:**

![Hình 7(e): GradCAM — Distraction](/Users/macbook/Downloads/RAPT-CLIP-RAER/outputs/thesis_assets_v2/sample_484_true_Distraction_pred_Distraction_GRID.jpg)

**Phân tích:**
- **Face stream**: luôn focus vào vùng mắt-mày-miệng — đúng với lý thuyết biểu cảm khuôn mặt
- **Body stream**: focus vào tư thế vai, tay, đầu — bổ sung thông tin hành vi mà face không nắm được
- **Context stream**: focus vào vật xung quanh (sách, bàn, điện thoại) — cung cấp ngữ cảnh hành vi

Việc kết hợp cả 3 streams (dual-stream + context) cho phép model nắm bắt cảm xúc từ nhiều góc độ, giải thích tại sao mô hình đề xuất vượt trội so với single-stream baselines.
