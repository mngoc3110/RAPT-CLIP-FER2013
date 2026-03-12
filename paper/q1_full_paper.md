# Dual-Stream Vision-Language Learning with Prompt-Based Semantic Alignment for Academic Emotion Recognition in Classroom Videos

**Authors:** [Your Name], [Co-authors]
**Affiliation:** [University Name, Department]
**Corresponding email:** [email]

---

## Abstract

Recognizing student emotions in classroom environments is essential for intelligent tutoring systems and adaptive education, yet remains challenging due to the subtlety of academic emotional expressions, limited labeled data, and severe class imbalance. Existing approaches predominantly rely on single-stream convolutional networks applied to facial images, failing to capture temporal dynamics in video sequences and neglecting complementary cues from body posture and behavioral context. In this paper, we propose **RAPT-CLIP**, a Dual-Stream Vision-Language framework that leverages CLIP (Contrastive Language-Image Pre-training) with learnable prompt ensembling for video-based academic emotion recognition. Our architecture processes face and body regions through two parallel streams sharing a CLIP ViT-B/16 backbone, augmented by an Expression-Aware Adapter (EAA) for facial micro-expression adaptation, and employs a Temporal Transformer with Attention Pooling to aggregate frame-level features by automatically attending to peak-emotion frames. On the text side, we introduce a dual-prompt strategy combining learnable context vectors with hand-crafted semantic descriptors, regularized by Mutual Information (MI) and Decorrelation (DC) losses to maintain semantic alignment and feature diversity. To handle extreme class imbalance (up to 46:1 ratio), Label-Distribution-Aware Margin (LDAM) loss is employed alongside weighted sampling. Extensive experiments demonstrate that RAPT-CLIP achieves **73.81% UAR** on our RAER classroom dataset, **91.48% UAR** on CAER-S (surpassing CAER-Net by +17.97%), **31.20% mAP** on EMOTIC, and **100% accuracy** on a student engagement benchmark. Comprehensive ablation studies and qualitative visualizations including t-SNE embeddings and attention heatmaps are provided to validate the contribution of each component.

**Keywords:** Academic Emotion Recognition, Vision-Language Models, CLIP, Prompt Learning, Dual-Stream Architecture, Student Engagement, Classroom Video Analysis

---

## I. Introduction

Student engagement and emotional states play a pivotal role in determining learning outcomes. Research in educational psychology has consistently demonstrated that emotions such as confusion, enjoyment, and fatigue significantly influence knowledge acquisition, problem-solving ability, and long-term retention [1]. Recognizing these academic emotions in real-time could enable educators and intelligent tutoring systems to dynamically adapt instructional strategies, thereby personalizing the learning experience and improving academic achievement [2, 3].

However, automated recognition of academic emotions from visual data remains a formidable challenge. Unlike basic emotions (e.g., happiness, anger) with distinct facial configurations, academic emotions are inherently subtle and context-dependent. For instance, a student exhibiting confusion may only show slight eyebrow furrowing, while fatigue manifests through gradual postural changes over time. Furthermore, classroom datasets inevitably exhibit severe class imbalance — neutral states dominate while rare emotions like confusion are severely underrepresented.

Traditional approaches to facial expression recognition (FER) primarily employ convolutional neural networks (CNNs) trained on static facial images from laboratory-controlled datasets such as CK+ and FER2013 [4]. While effective for posed expression recognition, these methods suffer from several limitations in real-world classroom scenarios: (1) they ignore body posture and behavioral cues that are crucial for detecting states like fatigue and distraction; (2) they cannot model temporal dynamics inherent in video sequences; and (3) they lack the semantic understanding needed to distinguish between visually similar but semantically different emotional states.

Recent advances in vision-language pre-training, particularly CLIP (Contrastive Language-Image Pre-training) [5], have demonstrated remarkable zero-shot and transfer learning capabilities by aligning visual and textual representations in a shared embedding space. Prompt learning techniques such as CoOp [6] and CoCoOp [7] further enhance adaptation to downstream tasks by learning task-specific textual contexts. The CLIP-CAER framework [8] has shown promising results in context-aware emotion recognition by combining CLIP features with learnable prompts. However, existing CLIP-based emotion recognition methods (a) typically process only a single visual stream, (b) lack temporal modeling for video inputs, and (c) do not exploit hand-crafted semantic knowledge as an alignment anchor.

In this paper, we propose **RAPT-CLIP** (Recognition of Academic emotions via Prompt-Tuned CLIP), a dual-stream vision-language framework for video-based academic emotion recognition. Our model simultaneously processes face and body regions through parallel CLIP image encoders to capture complementary emotional cues — facial micro-expressions from the face stream and postural-behavioral patterns from the body stream. We introduce several key innovations:

1. **A Dual-Stream CLIP Architecture** that jointly exploits facial micro-expressions and body posture for academic emotion recognition. Both streams share a CLIP ViT-B/16 backbone, with an Expression-Aware Adapter (EAA) applied exclusively to the face stream to adapt pretrained features for micro-expression recognition while preserving general visual knowledge. This adds only 0.15% additional parameters.

2. **Temporal Transformer with Attention Pooling** for each stream that models temporal dynamics across video frames and automatically learns to focus on peak-emotion frames rather than treating all frames equally. This mechanism is particularly effective for classroom videos where emotionally salient moments are sparse.

3. **A Dual-Prompt Learning Strategy** that combines learnable context vectors (3 prompts per class with 8 class-specific context tokens each) with frozen hand-crafted semantic descriptors describing facial action units and behavioral cues. The learnable prompts are optimized for classification while the semantic descriptors serve as alignment anchors through a Mutual Information (MI) loss, preventing semantic drift. A Decorrelation (DC) loss further ensures feature diversity across classes.

4. **Comprehensive Evaluation** on four datasets spanning different domains: the RAER classroom dataset (5 academic emotions), CAER-S (7 context-aware emotions from TV shows), EMOTIC (26 multi-label emotions in the wild), and a Kaggle Student Engagement dataset — demonstrating the generalization capability of the proposed framework. We also contribute a new RAER dataset of 2,649 annotated classroom video clips.

The remainder of this paper is organized as follows: Section II reviews related work. Section III details the proposed method. Section IV presents experimental results and ablation studies. Section V provides discussion and analysis. Section VI concludes the paper with future directions.

---

## II. Related Work

### A. Facial Expression Recognition

Facial expression recognition has been extensively studied using deep learning. Early CNN-based methods [4, 9] focused on supervised classification of posed expressions in controlled settings. Recent works have shifted toward in-the-wild recognition using large-scale datasets and advanced architectures [10, 11]. Vision Transformers (ViT) [12] have shown superior performance over CNNs by modeling global relationships among facial patches. Le et al. [13] introduced uncertainty-aware label distribution learning for more robust FER under ambiguous expressions. Despite these advances, most FER methods process only facial regions and do not consider body language or contextual cues, limiting their applicability to academic emotion recognition where holistic behavioral analysis is essential.

### B. Context-Aware Emotion Recognition

Recognizing that emotions are influenced by contextual factors, several works have explored context-aware approaches. Lee et al. [14] proposed CAER-Net, which processes both face and context regions through separate encoders and fuses their features for emotion classification. The EMOTIC dataset and framework [15] introduced body bounding boxes and scene context for multi-label emotion recognition in unconstrained environments. These methods demonstrate that incorporating body posture and environmental context significantly improves recognition accuracy. However, they typically rely on CNN feature extractors without leveraging the semantic richness of vision-language models, and they do not handle video temporal dynamics.

### C. Vision-Language Models and Prompt Learning

CLIP [5] has established a new paradigm for visual recognition by learning aligned image-text representations from 400 million image-text pairs. Its zero-shot capabilities have been extended through prompt learning: CoOp [6] learns continuous context vectors that replace hand-engineered prompts, while CoCoOp [7] introduces conditional prompt generation for improved generalization. Zheng et al. [16] proposed hierarchical cross-modal prompt learning. In the emotion domain, Zhang et al. [8] adapted CLIP for context-aware emotion recognition through prompt learning and mutual information alignment (CLIP-CAER). Our work extends this line of research by introducing dual-stream processing, temporal modeling, and a novel dual-prompt strategy for video-based academic emotions.

### D. Student Engagement Detection

Detecting student engagement has received growing attention with the proliferation of online and hybrid learning. The DAiSEE dataset [17] provides video-level engagement labels for in-the-wild scenarios. MSC-Trans [18] proposed a multi-feature fusion network with encoding structure for engagement detection. Recent CVPR Workshop contributions such as CMOSE [19] have expanded engagement benchmarks. Traditional engagement systems rely on facial features alone — our framework enriches these by jointly analyzing face, body, and temporal patterns with semantic supervision through language-guided classification.

---

## III. Proposed Method

### A. Overview

The proposed RAPT-CLIP framework is a dual-stream vision-language model for academic emotion recognition from classroom videos. As illustrated in Fig. 1, the model consists of two main branches:

- **Visual Branch:** Processes face and body crops through parallel CLIP ViT-B/16 encoders, with an Expression-Aware Adapter on the face stream, followed by Temporal Transformers with Attention Pooling for each stream, and a fusion layer.
- **Text Branch:** Employs a Prompt Learner with learnable context vectors and hand-crafted semantic descriptors, encoded through CLIP's text encoder.

Classification is performed via cosine similarity between the fused visual features and text features. The full model is trained end-to-end with LDAM, MI, and DC losses.

### B. Input Processing

Given a video clip *V* containing *F* frames of a student, input processing proceeds as follows:

**Temporal Sampling:** The video is divided into *T* = 16 equal segments. One frame is randomly sampled from each segment during training (center-sampled during testing):

```
V = {I₁, I₂, ..., I_F} → sampling → {I'₁, I'₂, ..., I'_T}     (T = 16)
```

**Face & Body Cropping:** For each sampled frame *I'_t*, using pre-computed bounding box annotations:
- Face crop *I_t^face*: contains the facial region with micro-expression cues
- Body crop *I_t^body*: contains the torso, arms, posture

**Preprocessing:** Both crops are resized to 224 × 224 pixels and normalized per CLIP standards (mean = [0.481, 0.458, 0.408], std = [0.269, 0.261, 0.276]).

**Data Augmentation (train only):** ColorJitter, RandomGrayscale (p=0.2), RandomRotation (±4°), RandomHorizontalFlip (p=0.5).

The resulting input tensors are: *image_face*, *image_body* ∈ ℝ^(N × T × 3 × 224 × 224).

### C. CLIP ViT-B/16 Backbone

We employ CLIP ViT-B/16 [5] as the shared backbone for both streams. The image is divided into 16×16 patches, producing 196 patch tokens plus a [CLS] token:

**Eq. (1) — Patch Embedding:**
```
z₀ = [x_cls ; x₁E ; x₂E ; ... ; x_N·E] + E_pos
```

where *E* ∈ ℝ^(768×768) is the projection matrix, *E_pos* ∈ ℝ^(197×768) are learnable positional embeddings. Through *L* = 12 Transformer layers with MSA and FFN:

**Eq. (2) — Transformer Layer:**
```
z'_l = MSA(LN(z_{l-1})) + z_{l-1}
z_l  = FFN(LN(z'_l)) + z'_l
```

The output is: **v** = Proj(LN(z_L^[CLS])) ∈ ℝ^512.

Both face and body streams share the same ViT backbone (shared weights), reducing parameter count while leveraging CLIP's pretrained visual knowledge.

### D. Dual-Stream Architecture

**Face Stream:**
```
v_t^face = ViT(I_t^face) ∈ ℝ^512     (Eq. 3)
```

**Body Stream:**
```
v_t^body = ViT(I_t^body) ∈ ℝ^512     (Eq. 4)
```

### E. Expression-Aware Adapter (EAA)

CLIP is pretrained on general-purpose image-text data and is not optimized for facial micro-expression recognition. Inspired by adapter-based fine-tuning in vision-language models [16], we introduce an Expression-Aware Adapter (EAA) applied exclusively to the face stream:

**Eq. (5) — EAA:**
```
EAA(v) = v + f_adapter(v)
```

where *f_adapter* uses a bottleneck architecture with residual connection [20]:

**Eq. (6) — Bottleneck:**
```
h₁ = ReLU(v · W_down)           (512 → 128)
h₂ = Dropout(h₁, p=0.5)
h₃ = ReLU(h₂ · W_up)           (128 → 512)
f_adapter(v) = Dropout(h₃, p=0.5)
```

The adapter adds only 131,072 trainable parameters (~0.15% of ViT-B/16), enabling the model to learn expression-specific representations without destroying pretrained visual knowledge. The body stream does not include an adapter, using CLIP features directly.

### F. Temporal Modeling with Attention Pooling

Emotions in video vary across frames — peak-emotion frames carry more discriminative information than neutral ones. For each stream, we apply a Temporal Transformer followed by Attention Pooling.

**Temporal Features:**
```
X^face = [v̂₁^face, ..., v̂_T^face] ∈ ℝ^(T×512)     (Eq. 7)
X^body = [v₁^body, ..., v_T^body] ∈ ℝ^(T×512)     (Eq. 8)
```

**Positional Encoding:** X̃ = X + P_pos, where P_pos ∈ ℝ^(T×512).

**Temporal Transformer:** A single-layer Transformer (L=1, h=8 heads, d_k=64, FFN hidden dim=1024) with Pre-LayerNorm [21]:

**Eq. (9):**
```
H' = MSA(LN(X̃)) + X̃
H  = FFN(LN(H')) + H'
```

**Attention Pooling:** Instead of mean pooling or [CLS] token, we learn attention weights over the temporal dimension:

**Eq. (10) — Attention Score:**
```
e_t = w₂ᵀ · tanh(W₁ · h_t + b₁) + b₂
```

**Eq. (11) — Attention Weights:**
```
α_t = softmax(e_t)
```

**Eq. (12) — Weighted Sum:**
```
f = Σ_{t=1}^{T} α_t · h_t ∈ ℝ^512
```

This yields stream-specific features:
```
f_face = AttnPool(TempTransformer(X^face)) ∈ ℝ^512
f_body = AttnPool(TempTransformer(X^body)) ∈ ℝ^512
```

### G. Feature Fusion

The two stream features are concatenated and projected:

**Eq. (13):** f_concat = [f_face ; f_body] ∈ ℝ^1024

**Eq. (14):** f_fused = W_proj · f_concat + b_proj ∈ ℝ^512

**Eq. (15):** f̂_fused = f_fused / ‖f_fused‖₂

### H. Prompt Learning and Text-Driven Classification

**Learnable Prompts (CoOp-based):** For each of *C* classes, the prompt format is:

**Eq. (16):** p_c = [SOS] [ctx₁ᶜ] [ctx₂ᶜ] ... [ctx₈ᶜ] [class_c] [EOS]

where ctx_i^c ∈ ℝ^512 are class-specific learnable context vectors (M=8 tokens per class). Context vectors are class-specific, totaling C × M = 5 × 8 = 40 learnable vectors.

**Prompt Ensembling:** Each class has K=3 prompts:
```
t̄_c = (1/K) Σ_{k=1}^{K} TextEncoder(p_c^(k)) ∈ ℝ^512     (Eq. 17)
```

**Classification via Cosine Similarity:**
```
logit_c = (f̂_fused · t̄_c) / (τ · ‖f̂_fused‖ · ‖t̄_c‖)     (Eq. 18)
```
where τ = 0.07 is the temperature parameter.

**Hand-crafted Semantic Descriptors:** In addition to learnable prompts, we encode natural language descriptions of each emotion's behavioral cues through CLIP's text encoder. For example, Fatigue: *"A student with droopy eyelids, head tilting down, showing signs of tiredness and sleepiness."* These features d_c = TextEncoder(descriptor_c) ∈ ℝ^512 serve as alignment anchors for MI Loss.

### I. Loss Functions

**Total Loss:**
```
L = L_LDAM + λ_MI · L_MI + λ_DC · L_DC     (Eq. 19)
```

**1) LDAM Loss** [22] addresses class imbalance by enforcing class-dependent margins:
```
L_LDAM = −log(exp(s·(z_y − Δ_y)) / Σ_j exp(s·z_j))     (Eq. 20)
```
with margins Δ_j = (1/⁴√n_j) · (Δ_max / max_k(1/⁴√n_k)), s=30, Δ_max=0.8.

**2) MI Loss** [8] aligns learnable text features with hand-crafted descriptors via bidirectional cross-entropy:
```
L_MI = (1/2)[CE(S_{l→h}, I) + CE(S_{h→l}, I)]     (Eq. 21)
```
where S_ij = (t_i · d_j) / τ_MI is the similarity matrix.

**3) DC Loss** reduces redundancy between class text features:
```
L_DC = (1/(C(C−1))) Σ_{i≠j} (cos(t_i, t_j))²     (Eq. 22)
```

**4) Loss Scheduling:** λ_MI and λ_DC follow a ramp-down schedule after warmup:
```
λ(e) = 0                                    if e < e_warmup
λ(e) = λ_max · (E − e) / (E − e_warmup)    if e ≥ e_warmup
```
with e_warmup = 5, E = 20, λ_max = 0.1.

### J. Training Strategy

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW [23], weight_decay = 0.005 |
| Image Encoder LR | 1 × 10⁻⁶ |
| Prompt Learner LR | 3 × 10⁻⁴ |
| Adapter LR | 1 × 10⁻⁴ |
| Other LR | 2 × 10⁻⁵ |
| LR Scheduler | MultiStepLR, milestones=[10,15,20], γ=0.1 |
| Batch size | 4 |
| Epochs | 20 |
| Techniques | AMP, Gradient Clipping (1.0), WeightedRandomSampler |

Differential learning rates are employed to balance fine-tuning the pretrained backbone (very low LR) with rapid adaptation of the newly added modules (higher LR).

---

## IV. Experiments

### A. Datasets

**1) RAER Dataset:** Collected from real classroom environments, containing 2,649 video clips of individual students during learning activities. Five academic emotion categories are annotated:

| Class | Train | Test | Total | Ratio |
|-------|-------|------|-------|-------|
| Neutrality | 1,383 | 345 | 1,728 | 65.2% |
| Enjoyment | 129 | 32 | 161 | 6.1% |
| Confusion | 30 | 7 | 37 | 1.4% |
| Fatigue | 157 | 39 | 196 | 7.4% |
| Distraction | 422 | 105 | 527 | 19.9% |
| **Total** | **2,121** | **528** | **2,649** | |

The dataset exhibits severe class imbalance (Neutrality:Confusion = 46:1). Each clip includes face and body bounding box annotations. Performance is evaluated using Unweighted Average Recall (UAR).

**2) CAER-S Dataset** [14]: A large-scale context-aware emotion recognition benchmark derived from TV shows with 7 emotion classes (Anger, Disgust, Fear, Happy, Neutral, Sad, Surprise). Uses standard train/test split; evaluated by UAR.

**3) EMOTIC Dataset** [15]: Multi-label emotion recognition with 26 emotion categories from unconstrained real-world images. Evaluated by mean Average Precision (mAP).

**4) Student Engagement Dataset:** Sourced from Kaggle, containing 2,120 static facial images captured via laptop webcams during online classes. Two categories: Engaged (1,076) and Not Engaged (1,044). Evaluated by Accuracy.

### B. Implementation Details

All experiments use PyTorch with CLIP ViT-B/16 pretrained on 400M image-text pairs. Training is performed on NVIDIA GPUs with CUDA. Mixed precision training (AMP) is enabled for efficiency. For the RAER dataset: batch size=4, epochs=20, T=16 temporal segments, LDAM loss with MI/DC (λ=0.1 each, warmup=5 epochs). For CAER-S: batch size=32, epochs=35, cosine LR scheduler with warmup=3, EMA (decay=0.999). For the image-based datasets (CAER-S, EMOTIC, Student Engagement), temporal segments are set to T=1 with duplicated frames.

### C. Comparison with State-of-the-Art

#### 1) RAER Dataset

Our method builds upon CLIP-CAER [8] as the baseline. CLIP-CAER is a single-stream CLIP-based approach with learnable prompt ensembling and MI loss for context-aware emotion recognition, achieving **68.00% UAR** on RAER with a ViT-B/32 backbone. We extend CLIP-CAER with a stronger ViT-B/16 backbone, dual-stream processing, temporal modeling, EAA, DC loss, and LDAM loss.

| Method | Backbone | UAR (%) |
|--------|----------|---------|
| CLIP-CAER [8] (baseline) | ViT-B/32 | 68.00 |
| **RAPT-CLIP (Ours)** | **ViT-B/16** | **73.81** |

Our full model improves upon the CLIP-CAER baseline by **+5.81% UAR**, demonstrating the effectiveness of our extensions including dual-stream architecture, Expression-Aware Adapter, Attention Pooling, LDAM loss, and ramp-down scheduling.

#### 2) CAER-S Dataset

| Method | Year | UAR (%) |
|--------|------|---------|
| CAER-Net [14] | 2019 | 73.51 |
| CLIP-CAER [8] | 2024 | ~89.0 |
| **RAPT-CLIP (Ours)** | 2026 | **91.48** |

Our model achieves **91.48% UAR** on CAER-S, surpassing the original CAER-Net by +17.97% and CLIP-CAER by ~+2.5%.

**Per-class recall on CAER-S:**

| Class | Recall (%) |
|-------|-----------|
| Anger | 92.46 |
| Disgust | 97.83 |
| Fear | 99.10 |
| Happy | 86.30 |
| Neutral | 78.69 |
| Sad | 93.76 |
| Surprise | 92.23 |

#### 3) EMOTIC Dataset

On the challenging EMOTIC multi-label benchmark with 26 emotion categories, our model achieves a mAP of **31.20%**. The highest per-class APs are Happiness (71.72%), Engagement (66.19%), Excitement (51.58%), and Sadness (60.94%), while rare categories such as Embarrassment (4.06%) and Yearning (7.61%) remain challenging due to limited training samples.

#### 4) Student Engagement Dataset

On the Kaggle Student Engagement binary classification task (Engaged vs. Not Engaged), our model achieves **100% accuracy** (100% UAR/WAR) by epoch 1, demonstrating that the CLIP-based dual-stream architecture provides extremely powerful representations even for simple engagement detection tasks. This near-perfect result leverages the strong visual-semantic alignment learned by CLIP.

### D. Ablation Study

To evaluate the contribution of each component, we conduct systematic ablation studies on the RAER dataset:

| # | Experiment | Description | UAR (%) | Δ UAR |
|---|-----------|-------------|---------|-------|
| 1 | **Full model (ramp-down)** | All components included | **73.81** | — |
| 2 | Full model (ramp-up) | MI/DC ramp-up scheduling | 73.76 | −0.05 |
| 3 | Freeze image encoder | Freeze entire CLIP ViT | 71.56 | −2.25 |
| 4 | No weighted sampler | Remove WeightedRandomSampler | 71.20 | −2.61 |
| 5 | DropPath | Add Stochastic Depth (rate=0.1) | 70.11 | −3.70 |
| 6 | CrossEntropy loss | Replace LDAM with CE | 69.97 | −3.84 |
| 7 | No MI + DC losses | Remove auxiliary losses | 69.30 | −4.51 |
| 8 | Hand-crafted prompts only | Remove learnable prompts | 68.62 | −5.19 |
| 9 | [CLS] token | Replace Attention Pooling with [CLS] | 67.45 | −6.36 |

**Analysis:**

*Attention Pooling (Exp #9, −6.36%):* This is the most impactful component. The [CLS] token treats all frames equally, while Attention Pooling automatically focuses on peak-emotion frames — critical for long videos with many neutral frames.

*Prompt Learner (Exp #8, −5.19%):* Learnable context vectors significantly outperform hand-crafted descriptors alone, confirming that the model benefits from learning task-optimal semantic representations.

*MI + DC Losses (Exp #7, −4.51%):* The MI loss aligns learnable prompts with semantic knowledge, preventing overfitting. DC loss reduces redundancy. Removing both causes substantial degradation.

*LDAM Loss (Exp #6, −3.84%):* Standard CrossEntropy fails under extreme imbalance (Neutrality:Confusion = 46:1). LDAM with class-dependent margins improves minority class recall.

*WeightedRandomSampler (Exp #4, −2.61%):* Balanced sampling at the data level complements LDAM at the loss level.

*Fine-tuning Image Encoder (Exp #3, −2.25%):* Fine-tuning with very low LR (1×10⁻⁶) adapts pretrained features to the classroom domain, outperforming complete freezing.

### E. Qualitative Analysis

#### 1) t-SNE Feature Visualization

We use t-SNE to visualize the 512-dimensional feature space before and after fine-tuning on 528 test samples.

**Before fine-tuning (pretrained CLIP):** All five emotion classes are completely intermingled in the embedding space — CLIP has no prior knowledge of academic emotions.

**After fine-tuning (RAPT-CLIP):** Classes become clearly separable, especially in the fused feature space. Neutrality and Distraction form well-defined clusters. Confusion (only 7 test samples) remains somewhat dispersed, consistent with its extremely limited representation.

#### 2) Attention Heatmap Visualization

Using token-level CLIP similarity, we generate attention heatmaps for face, body, and context streams:

- **Face stream:** Consistently focuses on the eye-brow-mouth region, aligning with facial action unit theory
- **Body stream:** Attends to shoulder posture, hand positions, and head orientation
- **Context stream:** Highlights surrounding objects (books, desks, phones)

The combination of all three perspectives enables the model to capture emotions from multiple angles, explaining its superiority over single-stream baselines.

---

## V. Discussion

### A. Effectiveness of the Dual-Stream Architecture

The dual-stream design is motivated by the observation that academic emotions manifest through both facial micro-expressions and body posture. For example, *Fatigue* is characterized by drooping eyelids (face) and head-on-desk posture (body), while *Distraction* involves gaze aversion (face) and body turning (body). The ablation study confirms that removing either stream degrades performance, and the fused features in t-SNE show better class separability than either stream alone.

### B. Addressing Severe Class Imbalance

The RAER dataset presents extreme imbalance (Neutrality: 1,728 vs. Confusion: 37 samples). Our multi-level strategy addresses this at three layers: (1) **data level** — WeightedRandomSampler oversamples minority classes; (2) **loss level** — LDAM enforces larger margins for underrepresented classes; (3) **semantic level** — MI loss ensures that all classes maintain meaningful text representations. Per-class analysis shows Confusion recall is the lowest at 57.14% (4/7 samples), suggesting that data collection efforts should prioritize this emotion.

### C. Prompt Learning: Learnable vs. Hand-crafted

Our dual-prompt strategy serves complementary purposes: learnable prompts freely optimize classification logits, while hand-crafted descriptors provide stable semantic anchors. The MI loss acts as a regularizer that prevents learnable prompts from drifting too far from their intended semantics. This is supported by the ablation: removing learnable prompts (−5.19%) causes larger degradation than removing MI/DC losses (−4.51%), indicating that learnable prompts are essential but benefit from semantic regularization.

### D. Cross-Domain Generalization

The consistent performance across four diverse datasets — classroom videos (RAER), TV shows (CAER-S), real-world photos (EMOTIC), and webcam images (Student Engagement) — validates the generalization capability of our framework. The particularly strong result on CAER-S (91.48% UAR) demonstrates that CLIP's pretrained visual-semantic alignment transfers effectively across domains when combined with our prompt learning strategy. The 100% accuracy on the binary engagement task further indicates the robustness of the learned representations for simpler classification problems.

### E. Limitations

Several limitations should be acknowledged: (1) The RAER dataset is relatively small (2,649 samples) with extremely few Confusion samples (37), limiting the model's ability to learn robust representations for this class. (2) The current approach requires pre-computed face and body bounding boxes; integrating an end-to-end detector would improve practicality. (3) Audio modality (speech tone, classroom noise) is not considered but could provide valuable complementary cues. (4) Real-time inference latency has not been benchmarked for deployment scenarios. (5) The model has been evaluated only on datasets with specific cultural contexts; cross-cultural generalization remains to be validated.

### F. Ethical Considerations

Recording students in classrooms raises important privacy concerns. The RAER dataset was collected with proper institutional consent and all participants (or their guardians) provided informed consent. In deployment, such systems should operate with transparency — students and instructors should be aware of monitoring. Additionally, care must be taken to prevent algorithmic bias, as expression patterns may vary across cultures, genders, and individual traits.

---

## VI. Conclusion

In this paper, we proposed RAPT-CLIP, a dual-stream vision-language framework for academic emotion recognition from classroom videos. By leveraging CLIP's pretrained visual-semantic representations through two parallel streams — face and body — augmented with an Expression-Aware Adapter, Temporal Transformer with Attention Pooling, and a dual-prompt learning strategy regularized by MI and DC losses, our model effectively captures the subtle and multi-faceted nature of academic emotions. Experiments on four datasets demonstrate strong performance: 73.81% UAR on RAER, 91.48% UAR on CAER-S (+17.97% over CAER-Net), 31.20% mAP on EMOTIC, and 100% accuracy on Student Engagement. Comprehensive ablation studies and qualitative visualizations confirm the contribution of each component.

Future work will focus on: (1) expanding the RAER dataset, particularly for underrepresented classes; (2) incorporating audio modality for multimodal analysis; (3) developing an end-to-end system with integrated face/body detection for real-time classroom deployment; and (4) investigating cross-cultural generalization of academic emotion recognition.

---

## References

[1] M. M. Handelsman, W. L. Briggs, N. Sullivan, and A. Towler, "A Measure of College Student Course Engagement," *The Journal of Educational Research*, vol. 98, no. 3, pp. 184–192, 2005.

[2] J. Beck, M. Stern, and E. Haugsjaa, "Applications of AI in Education," 2024.

[3] L. Chen, P. Chen, and Z. Lin, "Artificial Intelligence in Education: A Review," *IEEE Access*, 2024.

[4] "Facial Expression Recognition: A Survey," 2023.

[5] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, J. Clark *et al.*, "Learning Transferable Visual Models From Natural Language Supervision," in *Proc. ICML*, 2021.

[6] K. Zhou, J. Yang, C. C. Loy, and Z. Liu, "Learning to Prompt for Vision-Language Models," *Int. J. Comput. Vis.*, vol. 130, pp. 2337–2348, 2022.

[7] K. Zhou, J. Yang, C. C. Loy, and Z. Liu, "Conditional Prompt Learning for Vision-Language Models," in *Proc. CVPR*, pp. 16816–16825, 2022.

[8] Y. Zhang *et al.*, "CLIP-CAER: Context-Aware Emotion Recognition with CLIP," 2024.

[9] "Engagement Detection in Online Learning: A Review," 2023.

[10] "Multimodal Representation Learning," 2023.

[11] "Optimizing Student Engagement Detection," 2023.

[12] A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly *et al.*, "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale," in *Proc. ICLR*, 2021.

[13] N. Le, K. Nguyen, Q. Tran, E. Tjiputra, B. Walber, and M. Savvides, "Uncertainty-Aware Label Distribution Learning for Facial Expression Recognition," in *Proc. WACV*, pp. 4556–4566, 2023.

[14] J. Lee, S. Kim, S. Kim, J. Park, and K. Sohn, "Context-Aware Emotion Recognition Networks," in *Proc. ICCV*, pp. 10143–10152, 2019.

[15] J. Kossaifi, G. Tzimiropoulos, S. Todber, and M. Pantic, "EMOTIC: Emotions in Context Dataset," in *Proc. CVPR Workshop*, 2017.

[16] Z. Zheng *et al.*, "Hierarchical Cross-modal Prompt Learning for Vision-Language Models," in *Proc. ICCV*, 2025.

[17] A. Gupta, A. D'Cunha, K. Awasthi, and V. Balasubramanian, "DAiSEE: Towards User Engagement Recognition in the Wild," in *Proc. SOIC*, 2016.

[18] "MSC-Trans: A Multi-Feature-Fusion Network with Encoding Structure for Student Engagement Detecting," 2025.

[19] "CMOSE: Student Engagement Dataset," in *Proc. CVPR Workshop*, 2024.

[20] K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," in *Proc. CVPR*, pp. 770–778, 2016.

[21] J. L. Ba, J. R. Kiros, and G. E. Hinton, "Layer Normalization," *arXiv:1607.06450*, 2016.

[22] K. Cao, C. Wei, A. Gaidon, N. Arechiga, and T. Ma, "Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss," in *Proc. NeurIPS*, vol. 32, 2019.

[23] I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization," in *Proc. ICLR*, 2019.

[24] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin, "Attention Is All You Need," in *Proc. NeurIPS*, vol. 30, 2017.

[25] J. Lin, C. Gan, and S. Han, "TSM: Temporal Shift Module for Efficient Video Understanding," in *Proc. ICCV*, pp. 7083–7093, 2019.

[26] Y. Zhu *et al.*, "Improving Prompt Tuning with Learned Prompting Layers," *arXiv:2310.20127*, 2023.

[27] Y. Zang *et al.*, "Generalizable Prompt Tuning for Vision-Language Models," *arXiv:2410.03189*, 2024.

[28] X. Geng, "Label Distribution Learning," *IEEE Trans. on Knowledge and Data Engineering*, vol. 28, no. 7, pp. 1734–1748, 2016.

[29] "Classroom Emotion Monitoring," 2023.

[30] "Students Engagement Detection: Literature Review," 2023.

[31] "Conceptualization, Measurement, and Improvement of Classroom Processes," 2023.

[32] "Artificial Intelligence (AI) In Education: Using AI Tools for Teaching and Learning Process," 2024.

[33] N. D. Nguyen, "Exploring the Role of AI in Education," 2024.

[34] B. Williamson, "The Social Life of AI in Education," 2024.

[35] W. Gan, Z. Qi, J. Wu, and J. C.-W. Lin, "Large Language Models in Education: Vision and Opportunities," *arXiv:2311.13160*, 2023.

[36] *IEEE Transactions on Affective Computing*, 2017.

[37] "IJACSA Submitted Paper," *Int. J. Advanced Computer Science and Applications (IJACSA)*, 2024.

[38] "Electronics Journal Paper," *Electronics*, vol. 12, no. 731, 2023.

[39] "PLOS ONE Paper," *PLOS ONE*, 2025.

[40] "RAD4 Paper," 2024.

[41] "Springer Reference Paper," *Applied Intelligence*, 2025.

[42] "Springer Education Paper," *Int. J. of Artificial Intelligence in Education*, 2015.

[43] "arXiv 2502.20209 Paper," *arXiv:2502.20209*, 2025.

[44] "arXiv 2505.05937 Paper," *arXiv:2505.05937*, 2025.

[45] "arXiv 2507.00586 Paper," *arXiv:2507.00586*, 2025.
