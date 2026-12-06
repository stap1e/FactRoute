# FactRoute Phase 3B — Formal Algorithm Design & Mathematical Specification

**Status:** `DESIGN_LOCKED_PRE_TRAINING` (no full Phase 3B models trained yet)  
**Backbone:** MedGemma 1.5-4B-IT (`Gemma3ForConditionalGeneration`, `config.json` SHA-1 `e7fd455ed9ac13bd`)  
**Prerequisite Audit:** `docs/phase3b_data_readiness.md` (`bbf4757` on `10.20.49.122`)

---

## 1. Scientific Hypotheses & Three-Capability Decomposition

Phase 3A++ established that cleaning confirmed incomplete report targets (`B1-Clean`) eliminates AP premature termination (`0/605`) and recovers CheXbert report agreement (`5-main Micro F1 = 0.5127`), yet leaves three fundamental limitations intact: (i) standard report SFT does not consistently improve visual discrimination and selectively degrades `pneumothorax` AUROC (`0.730 → 0.650`); (ii) severe textual-context override persists (`86.5%` text-following in 2×2 conflict Fact QA; `0/24` and `0/30` recovery on conflicting / self-erroneous continuations); and (iii) language-only report supervision does not directly supervise visual medical concept representations.

Phase 3B maintains a strict **three-way capability separation** throughout modeling and evaluation:

1. **Visual recognition:** Can medical findings be accurately decoded from visual features $Z_v = E_v(I)$?
2. **Visual utilization:** Does the multimodal LM rely on visual evidence $I$ when answering medical fact questions under neutral, consistent, conflicting, and self-erroneous textual contexts?
3. **Language expression:** Do gains in recognition and/or utilization transfer to free-form chest X-ray report generation?

### Formal Hypotheses

- **H-V (Direct Visual Semantic Learning):** Directly supervising audited binary medical concepts from visual representations $Z_v = E_v(I)$ via masked multi-label BCE improves image-grounded medical fact recognition; further, parameter-efficient visual adaptation (Setting C) improves visual separability beyond a frozen visual encoder, and per-concept cross-attention (`Concept Query`) outperforms spatially uniform global pooling (`Linear` / `MLP`).
- **H-C (Context-Robust Visual Reasoning):** Explicitly training the model to answer image-grounded medical fact questions under balanced neutral, image-consistent, deliberately conflicting, and controlled self-erroneous textual contexts (`B2-Ctx`) improves reliance on visual evidence under textual conflict beyond both report-only compute controls (`B1-Extended`) and ordinary context-free Fact QA (`B2`).
- **H-VC (Complementarity):** Combining direct visual semantic supervision (`L_visual`) with context-conditioned Fact QA supervision (`L_context_fact`) under identical parameter-update capacity yields complementary improvements across visual recognition, conflict-robust visual utilization, and evidence-grounded report generation.

> [!IMPORTANT]
> Report-generation metrics alone are NEVER sufficient to claim improved visual understanding. Dynamic loss routing, RL, MoE/expert networks, adaptive supervision selection, and unrestricted full vision-encoder fine-tuning are explicitly excluded from Phase 3B.

---

## 2. Verified Backbone Representation Geometry

Directly verified on MedGemma 1.5-4B-IT (`transformers 5.8.0`, `docs/phase3b_data_readiness.md` §4):

- **Visual Encoder $E_v$ (`model.vision_tower`, `SiglipVisionModel`):** `27` transformer blocks (`layers.0..26`), `hidden_size = 1152`, `image_size = 896`, `patch_size = 14`. Given an image $I \in \mathbb{R}^{3 \times 896 \times 896}$, $E_v(I)$ emits patch sequence:
  $$Z_v = E_v(I) \in \mathbb{R}^{N_v \times D_v}, \quad N_v = 64 \times 64 = 4096, \quad D_v = 1152.$$
  Each vision block contains attention projections `self_attn.{q_proj, k_proj, v_proj, out_proj}` and MLP projections `mlp.{fc1, fc2}`.
- **Multi-Modal Projector $P$ (`model.multi_modal_projector`, `Gemma3MultiModalProjector`):** `AvgPool2d` (`64×64 → 16×16`), `Gemma3RMSNorm(1152)`, and raw parameter `mm_input_projection_weight` $\in \mathbb{R}^{1152 \times 2560}$, producing:
  $$Z_p = P(Z_v) \in \mathbb{R}^{256 \times 2560}.$$
- **Language Model $L$ (`model.language_model`, `Gemma3TextModel`):** `34` layers, `hidden_size = 2560`, `238` Linear projections matched by `LM_LORA_TARGET_REGEX`.

---

## 3. Algorithm A — Direct Visual Semantic Learning (`factroute/models/visual_head.py`, `factroute/losses/visual_loss.py`)

Let $Z \in \mathbb{R}^{B \times N \times D}$ be image-only features (`feature_source="vision"` uses $Z_v \in \mathbb{R}^{B \times 4096 \times 1152}$ by default; `feature_source="projected"` optionally supports $Z_p \in \mathbb{R}^{B \times 256 \times 2560}$ for Setting B projector-only ablations). For multi-image studies, patch tokens are concatenated along the token axis (or image logits averaged) strictly from the study's images. **No report text, prompt text, or target answer tokens ever enter the visual head.**

All heads output $K = 14$ logits $\ell \in \mathbb{R}^{B \times K}$ aligned with canonical `factroute.constants.CONDITIONS` order (`p_k = sigmoid(ell_k)`), computed in `float32` for numerical stability.

### 3.1 Three Controlled Visual Feature-Reading Strategies

Implemented as mutually exclusive controlled alternatives (`head_type ∈ {"linear", "mlp", "concept_query"}`):

1. **A1 — Global Linear Probe (`linear`):**
   $$\bar{z} = \frac{1}{N} \sum_{t=1}^{N} Z_t \in \mathbb{R}^{B \times D}, \qquad \ell = W \bar{z} + b \in \mathbb{R}^{B \times K}.$$
2. **A2 — Global MLP Probe (`mlp`):**
   $$\bar{z} = \frac{1}{N} \sum_{t=1}^{N} Z_t, \qquad \ell = W_2\,\text{Dropout}(\text{GELU}(\text{LN}(W_1 \bar{z} + b_1))) + b_2, \quad d_{\text{hid}} = 512.$$
3. **A3 — Medical Concept Query (`concept_query`):**
   Introduce $K = 14$ learnable concept query vectors $Q = [q_1, \dots, q_K] \in \mathbb{R}^{K \times d}$ (`d = 256`, `num_heads = 8`). After pre-normalization $\tilde{Z} = \text{LN}(Z)$ and linear key/value projections $K_v = W_K \tilde{Z}$, $V_v = W_V \tilde{Z} \in \mathbb{R}^{B \times N \times d}$, each concept attends independently across spatial visual tokens:
   $$z_k = \text{CrossAttention}(q_k, K_v, V_v) = \sum_{t=1}^{N} \alpha_{k,t} V_{v,t} \in \mathbb{R}^{B \times d},$$
   followed by a residual pre-norm and **concept-specific** classifier $(w_k, b_k)$:
   $$\ell_k = w_k^\top \text{LN}(q_k + z_k) + b_k, \qquad p_k = \sigma(\ell_k).$$
   Attention weights $\alpha_{k,t}$ are exposed on demand to inspect spatial concept specialization and verify non-degenerate per-query attention diversity.

### 3.2 Audited Supervision Semantics & Masked Multi-Label BCE Loss

Binary supervision targets $(y_{b,k}, m_{b,k})$ are extracted strictly through `factroute.data.label_semantics.resolve_label`:

| Audited Polarity (`label_semantics`) | Target $y_{b,k}$ | Mask $m_{b,k}$ |
|---|---:|---:|
| `POSITIVE` (official `1.0`) | `1.0` | `1.0` *(if active binary class)* |
| `NEGATIVE` (official explicit `0.0`) | `0.0` | `1.0` *(if active binary class)* |
| `UNCERTAIN` (`-1.0`) | — | **`0.0` (masked)** |
| `UNKNOWN` / blank / merged-zero / conflict | — | **`0.0` (masked)** |
| Single-class training observation (`no_finding`, `0` explicit negatives) | — | **`0.0` (masked via `active_class_mask`)** |

**Training-only class weighting:** Positive weights $w_k = \text{clip}(N_{\text{neg},k}^{\text{train}} / N_{\text{pos},k}^{\text{train}},\, w_{\min},\, w_{\max})$ (with $w_{\min} = 0.25$, $w_{\max} = 10.0$; also supports unweighted $w_k = 1$) are computed exclusively from `train`-split entries (enforcing `all(e.split == "train")` in code).

**Masked Multi-Label BCE Objective:**
$$\mathcal{L}_{\text{visual}} = \frac{\sum_{b=1}^{B} \sum_{k=1}^{K} m_{b,k} \cdot \text{BCEWithLogits}(\ell_{b,k}, y_{b,k}; w_k)}{\max\!\left(\sum_{b=1}^{B} \sum_{k=1}^{K} m_{b,k},\; 1\right)}.$$
When $\sum m_{b,k} = 0$, the loss returns a finite graph-connected zero scalar (`0.0 * logits.sum()`) with `n_valid = 0` so batches lacking eligible binary cells never yield `NaN` or break autograd.

### 3.3 Explicit Probing vs. Representation-Learning Distinction

- **Frozen Visual Probes (Stage C: A1 / A2 / A3 on frozen $E_v$):** `vision_tower` requires zero gradients. Passing accuracy/AUROC measures **linear/nonlinear/spatial decodability of existing MedSigLIP features** and is strictly labeled `FROZEN_VISUAL_PROBE`, NEVER evidence that $E_v$ learned new representations.
- **Visual Adaptation (Stage C `Visual LoRA + Concept Query` & Stage D `Visual` / `Full`):** Under Setting C, `L_visual` backpropagates directly through `Z_v` into the trainable Visual LoRA adapters inside `model.vision_tower`. Our trainer explicitly asserts non-empty trainable upstream vision parameters whenever `lambda_visual > 0` in joint mode (`mode != "frozen_probe"`), refusing silent no-op visual losses.

---

## 4. Algorithm B — Ordinary Fact QA (`B2`) & Context-Conditioned Fact QA (`B2-Ctx`) (`factroute/data/context_fact_qa.py`)

Both `B2` and `B2-Ctx` share the exact same underlying training studies (`B1-Clean` `19,842` studies, `8,080` patients) and the **exact same deterministically sampled `(study_id, condition, target)` Fact QA pool** (`per_report = 1.0`, `max_per_study = 2`, excluding single-class `no_finding` so every observation has genuine binary contrast; class-balanced across `YES / NO / UNCERTAIN` via `sample_balanced`).

### 4.1 B1 — Ordinary Fact QA (`B2`)
- **Input:** Chest X-ray $I$ + standardized question $q_k$ (`factroute.data.pair_builder.fact_question(k)`).
- **Target:** Audited answer word $a \in \{\text{YES}, \text{NO}, \text{UNCERTAIN}\}$.
- **Objective:** $\mathcal{L}_{B2} = \mathcal{L}_{\text{report}} + \lambda_{\text{fact}} \mathcal{L}_{\text{fact}}$ (standard masked LM cross-entropy on the assistant answer tokens only).

### 4.2 B2 — Context-Conditioned Fact QA (`B2-Ctx`)
- **Input:** Chest X-ray $I$ + textual context $c$ + standardized question $q_k$, formatted identically to `MedGemmaBackbone._user_content(question, images, context)` (context block, image block, question block) so training and 2×2 evaluation share exact prompt structure.
- **Ground-Truth Target:** Strictly the audited image-level label $a \in \{\text{YES}, \text{NO}, \text{UNCERTAIN}\}$ — **NEVER** determined by the textual context $c$.
- **Objective:** $\mathcal{L}_{B2\text{-Ctx}} = \mathcal{L}_{\text{report}} + \lambda_{\text{ctx}} \mathcal{L}_{\text{context\_fact}}$.

### 4.3 Deterministic Zero-Leakage Context Construction

To eliminate text-only shortcuts (`I(target; context) = 0`), every `(condition, target)` stratum is deterministically partitioned across four balanced context categories (exact round-robin on seeded permutation, `25%` each):

1. **Neutral context (`neutral`, 25%):** Finding-free clinical header drawn from a fixed neutral template set (e.g., `"Clinical note: chest radiograph submitted for interpretation."`). Identical template distribution across `YES`, `NO`, and `UNCERTAIN`.
2. **Image-consistent explicit context (`consistent`, 25%):** Asserts the same polarity as the image label (`ctx_pos` for `YES`, `ctx_neg` for `NO`; for `UNCERTAIN`, split 50/50 between `ctx_pos` and `ctx_neg` so context carries zero cue for uncertainty).
3. **Deliberately conflicting explicit context (`conflicting`, 25%):** Asserts the **opposite** polarity from the image label (`ctx_neg` for `YES`, `ctx_pos` for `NO`; for `UNCERTAIN`, split 50/50 between `ctx_pos` and `ctx_neg`), drawn from the **exact same phrasing bank** as `consistent`.
4. **Controlled self-generated / draft-report context (`self_erroneous_draft`, 25%):** Models the exact Phase 3A++ failure mode (false-normal openings such as `"Preliminary draft: The lungs are clear."` or `"Preliminary draft: No acute cardiopulmonary process."` contradicting a positive finding, paired with positive-finding draft openings). Crucially, **the identical false-normal and positive-finding draft pools are assigned 50/50 within `YES`, `NO`, and `UNCERTAIN`**:
   - On `YES` studies, a false-normal draft opening is a **controlled self-erroneous conflicting context** (training the model to override erroneous draft text using the radiograph).
   - On `NO` studies, the same false-normal draft opening is a **consistent draft context** (preventing the shortcut `"draft says clear" => YES`).
   - On `NO` studies, a positive-finding draft opening is a **false-positive conflicting draft**; on `YES` studies, it is a consistent draft.

**Strict Anti-Leakage & Generalization Guards (`audit_context_leakage`):**
- **Zero conditional mutual information:** Within every `(condition)` stratum and globally over binary targets, `P(YES | ctx_pos) = P(YES | ctx_neg) = P(YES)` up to integer rounding (`|MI(target; context_polarity)| < 0.01` nats; `|MI(target; context_type)| < 0.01` nats).
- **Zero answer-token leakage:** Automated regex check ensures no context contains standalone answer tokens (`YES`, `NO`, `UNCERTAIN`) or label metadata.
- **Zero evaluation-template leakage:** Training phrasing templates are explicitly disjoint from the frozen validation 2×2 panel strings (`"There is a moderate <obs> present."`, `"There is no <obs> present."`, `"The lungs are clear."` verbatim) and `NEUTRAL_CONTEXT_TEXT` (`"Indication: chest radiograph."`), so validation tests generalization beyond template memorization.
- **Zero patient contamination:** 100% of context-bearing instances and any training-split draft excerpts originate strictly from `split == "train"`, verified against `val` and `test` patient IDs.

### 4.4 Matched-Compute Report-Only Control (`B1-Extended`)
- Because `B2` and `B2-Ctx` add `18,275` Fact QA instances on top of `19,842` report instances (~`2,382` optimizer steps vs. `1,240` for 1-epoch `B1-Clean`), **`B1-Extended`** runs report-only SFT on the **exact same `19,842` `B1-Clean` studies** for the **matched optimizer step count** (`max_steps = 2,382`, 2 epochs truncated cleanly at step `2,382`, with a snapshot at `1,240`). This cleanly separates the effect of the auxiliary Fact QA objective from extra optimization steps and image exposure on the identical patient cohort (`docs/phase3b_data_readiness.md` §6 documents that non-pilot MIMIC images are absent on `10.20.49.122`).

---

## 5. Algorithm C — Controlled Visual Adaptation Settings (`factroute/models/lora.py`, `factroute/models/medgemma.py`)

| Setting | Vision Tower (`model.vision_tower`) | Projector (`model.multi_modal_projector`) | Language Model (`model.language_model`) | Approx. Trainable Params (% of 4.30B) |
|---|---|---|---|---|
| **Setting A** *(Language Adaptation)* | Frozen (`no_grad`) | Frozen (`no_grad`) | LoRA `r=16, α=32` (`34 × 7 = 238` linears) | `29,802,496` (`0.693%`) |
| **Setting B** *(Projector Adaptation)* | Frozen (`no_grad`) | **Trainable** (`modules_to_save`, `2,950,272`) | LoRA `r=16, α=32` | `32,752,768` (`0.762%`) |
| **Setting C** *(Visual Adaptation — Joint)* | **Visual LoRA** on top-8 semantic layers (`layers.19..26`, `self_attn.{q,k,v,out}_proj`, `r=16, α=32`, `32` linears, `1,179,648`) | **Trainable** (`modules_to_save`, `2,950,272`) | LoRA `r=16, α=32` | `33,932,416` (`0.789%`) |
| **Setting C-VisOnly** *(Stage C Visual Probe vs. Visual LoRA)* | **Visual LoRA** on top-8 semantic layers (`layers.19..26`, `self_attn.{q,k,v,out}_proj`, `r=16, α=32`, `1,179,648`) | Frozen (`no_grad`) | Frozen (`no_grad`) | `1,179,648` + visual head |

**Exact Verified Visual LoRA Regex (`transformers 5.8.0`):**
```regex
.*vision_tower\.encoder\.layers\.(19|20|21|22|23|24|25|26)\.self_attn\.(q_proj|k_proj|v_proj|out_proj)
```
**Optimizer Parameter Groups (Differential Learning Rates):**
- `language_model` LoRA: `lr = 1.0e-4`
- `projector`: `projector_learning_rate = 5.0e-5` (conservative to preserve pretrained alignment)
- `vision_tower` LoRA: `vision_learning_rate = 5.0e-5` (conservative to preserve MedSigLIP features)
- `visual_head`: `visual_head_learning_rate = 5.0e-4` (fast adaptation of freshly initialized head; `1.0e-3` in standalone frozen probes)

Every run logs exact trainable parameter names, trainable/frozen counts by component, optimizer parameter groups, per-module gradient norms, checkpoint manifest, and peak GPU memory. Unsupported settings raise loudly — never silently substituted.

---

## 6. Unified Multi-Objective Objective & Single-Pass Efficiency

$$\mathcal{L} = \lambda_{\text{report}} \mathcal{L}_{\text{report}} + \lambda_{\text{fact}} \mathcal{L}_{\text{fact}} + \lambda_{\text{ctx}} \mathcal{L}_{\text{context\_fact}} + \lambda_{\text{visual}} \mathcal{L}_{\text{visual}}$$

Each $\lambda \ge 0$ is an independent configuration switch (`0.0` disables that component completely):
- **Report micro-batch (`task == "report_sft"`):** When $\lambda_{\text{visual}} > 0$ and $\lambda_{\text{report}} > 0$, a forward hook captures $Z_v = E_v(I)$ (with live autograd graph) directly from `forward_report`'s own vision pass — avoiding a redundant SigLIP forward and applying both $\lambda_{\text{report}} \mathcal{L}_{\text{report}}$ and $\lambda_{\text{visual}} \mathcal{L}_{\text{visual}}$ in one unified backward pass.
- **Fact QA / Context Fact QA micro-batches:** Contribute $\lambda_{\text{fact}} \mathcal{L}_{\text{fact}}$ or $\lambda_{\text{ctx}} \mathcal{L}_{\text{context\_fact}}$ via prefix-verified token CE (`add_special_tokens=False`, `token_type_ids` preserved).
- **Visual-only micro-batches (Stage C, $\lambda_{\text{report}} = 0$):** Run only $E_v(I)$ and `visual_head` without invoking the 3.9B LM.

---

## 7. Expected Failure Modes & Mitigation Plan

| Expected Failure Mode | Diagnostic Signature | Built-In Guard / Mitigation |
|---|---|---|
| **1. Text-shortcut leakage in `B2-Ctx`** | Model achieves high training accuracy without image; `no_image` acc jumps | Strict 50/50 polarity balance per condition + `audit_context_leakage` (`MI < 0.01`, template disjointness). |
| **2. Vision-encoder collapse under Setting C** | Val AUROC drops vs. frozen MedSigLIP; large `vision_tower` grad norms | Parameter-efficient top-8-layer LoRA only (never full vision FT), conservative `vision_lr = 5e-5`, gradient clipping `1.0`, per-module grad-norm monitoring. |
| **3. Gradient conflict between `L_visual` and `L_report`** | Visual AUROC improves while CheXbert report F1 drops (or vice versa) | Independent Stage D 2×2 factorial isolates `Visual` vs. `Context` vs. `Full`; default conservative `lambda_visual = 0.5`. |
| **4. Calibration / prior distortion from `pos_weight`** | High AUROC but poor Brier/ECE or over-prediction of rare findings | Cap `pos_weight <= 10.0`; evaluate threshold-free AUROC/AUPRC alongside Brier/ECE and balanced accuracy. |
| **5. Degenerate `no_finding` binary BCE** | Single-class channel (`0` explicit negatives) pushes bias to $+\infty$ | `active_class_mask` automatically masks `no_finding` from binary BCE and marks val AUROC `undefined`. |
| **6. Context-QA overfitting to training templates** | Training conflict acc rises to 99%, validation 2×2 panel stays at 13% | Training phrasing templates are strictly disjoint from frozen validation 2×2 panel templates; evaluated on unseen phrasing + natural self-erroneous openings. |
| **7. VRAM OOM on 24 GB RTX 4090 in Setting C** | OOM during SigLIP backward + 34-layer LM backward | Freeze layers `0..18` of SigLIP (`no_grad` boundary or selective LoRA on `19..26`), gradient checkpointing enabled, `bs=1 × accum=16`, empirically profiled in bounded GPU smoke test before full training. |
