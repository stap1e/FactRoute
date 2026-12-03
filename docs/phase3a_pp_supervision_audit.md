# FactRoute Phase 3A++ — Evidence Audit and Local Supervision Amplification (Tasks A & B)

**Base Remote Revision:** `e00103fc9ecbe3a6abbc25e97622c27eae87e411` (`<repo_root>` on `10.20.49.124`, clean working tree; `origin/main` untouched at `790965f`).
**Execution Environment:** Isolated detached worktree `<outputs_root>/phase3a_pp/worktree` at `e00103f`, conda env `rg`, CPU only (`0.000` GPU-h). All original Phase 3A and Phase 3A+ artifacts and preregistration files are preserved untouched.

---

## 1. Task A — Audit of Existing Phase 3A & Phase 3A+ Evidence (`REMOTE_VERIFIED`)

### 1.1 Exact CheXbert 5-Main and 14-All Definitions and Denominators (`n = 1,131`)

Recomputed directly from cached CheXbert status files under `<outputs_root>/cache/phase3a/` (`stanford/chexbert/chexbert.pth`, `bert-base-uncased`, `batch_size = 32`). Binarization maps status `1` (positive) $\to$ Positive and `{0 (blank), 2 (explicit negative), 3 (uncertain)}` $\to$ Not-Positive. Heads `0–12` are 4-way (`0/1/2/3`); head `13` (`no_finding`) is 2-way (`0/1`). Macro F1 is the unweighted mean over the 5 or 14 classes (with `F1 = 0` when `TP = 0`); micro F1 pools `TP / FP / FN` across `5,655` cells (5-main) or `15,834` cells (14-all):

| Observation | `ref_pos` | B0 `pred / TP / FP / FN` | B0 F1 | B1 `pred / TP / FP / FN` | B1 F1 | 5-Main? |
|---|---:|---|---:|---|---:|---|
| `enlarged_cardiomediastinum` | 61 | `19 / 2 / 17 / 59` | 0.0500 | `4 / 0 / 4 / 61` | 0.0000 | Yes |
| `cardiomegaly` | 252 | `251 / 133 / 118 / 119` | 0.5288 | `166 / 96 / 70 / 156` | 0.4593 | Yes |
| `edema` | 111 | `173 / 66 / 107 / 45` | 0.4648 | `33 / 18 / 15 / 93` | 0.2500 | Yes |
| `consolidation` | 26 | `16 / 0 / 16 / 26` | 0.0000 | `0 / 0 / 0 / 26` | 0.0000 | Yes |
| `pleural_effusion` | 258 | `368 / 213 / 155 / 45` | 0.6805 | `173 / 116 / 57 / 142` | 0.5383 | Yes |
| `lung_opacity` | 291 | `199 / 95 / 104 / 196` | 0.3878 | `100 / 40 / 60 / 251` | 0.2046 | No |
| `lung_lesion` | 63 | `22 / 10 / 12 / 53` | 0.2353 | `10 / 5 / 5 / 58` | 0.1370 | No |
| `pneumonia` | 39 | `11 / 5 / 6 / 34` | 0.2000 | `8 / 3 / 5 / 36` | 0.1277 | No |
| `atelectasis` | 253 | `189 / 94 / 95 / 159` | 0.4253 | `113 / 52 / 61 / 201` | 0.2842 | No |
| `pneumothorax` | 29 | `18 / 2 / 16 / 27` | 0.0851 | `22 / 5 / 17 / 24` | 0.1961 | No |
| `pleural_other` | 29 | `1 / 0 / 1 / 29` | 0.0000 | `0 / 0 / 0 / 29` | 0.0000 | No |
| `fracture` | 26 | `9 / 0 / 9 / 26` | 0.0000 | `1 / 0 / 1 / 26` | 0.0000 | No |
| `support_devices` | 309 | `347 / 258 / 89 / 51` | 0.7866 | `264 / 201 / 63 / 108` | 0.7016 | No |
| `no_finding` | 266 | `469 / 213 / 256 / 53` | 0.5796 | `632 / 225 / 407 / 41` | 0.5011 | No |
| **5-Main Aggregate (`5,655` cells)** | **708** | `827 / 414 / 413 / 294` | **0.3448 / 0.5394** | `376 / 230 / 146 / 478` | **0.2495 / 0.4244** | Macro / Micro |
| **14-All Aggregate (`15,834` cells)** | **2,013** | `2,092 / 1,091 / 1,001 / 922` | **0.3160 / 0.5315** | `1,526 / 761 / 765 / 1,252` | **0.2429 / 0.4301** | Macro / Micro |

Note: `no_finding` predicted positives surged from `469 → 632` (+163 studies, FP `256 → 407`), mirroring the stock-normal concentration mode, whereas `pneumothorax` free-report F1 slightly rose (`0.085 → 0.196`, `TP 2 → 5`) even as Fact QA AUROC dropped (Task C).

### 1.2 Verified Scope Boundaries & Precision Corrections to Phase 3A+ Statements

Auditing Phase 3A+ (`e00103f`) identifies five places where phrasing should be tightened to match the exact verified scope (Phase 3A+ files themselves are preserved unaltered; corrections are recorded here):

| Audited Item | Phase 3A+ Phrasing / Limitation | Exact Verified Scope & Correction (`REMOTE_VERIFIED`) |
|---|---|---|
| Implementation checks ("zero implementation defects") | Phase 3A+ Task B/Final Decision described D1 as "Refuted / zero implementation defect." | **Corrected scope:** *No implementation defect was detected within the bounded verified check scope*: `TaskCollator` masking on 20 sampled pilot studies (`all_end_106`, `0` double-BOS, `256` image tokens), stop-token IDs on `60 × 5` generations, `bs=1` vs. `bs=4` on 60 studies (`59/60` HO agreement), `n_truncated = 0`, 250 CPU tests (1 worktree `.git` skip), 1 tokenizer test, and 3 GPU tests. Unchecked regimes (e.g., multi-epoch resume, non-MIMIC datasets, alternate batch compositions) are outside that scope. |
| B0/B1 initialization & LoRA `α=0/1` equivalence | Verified `max |Δ| = 0.0` at both checks. | **Exact scope:** B0 vs. fresh step-0 LoRA verified on **16 studies** (214 QA records, 16 losses, 8 gens, `a76125a`). LoRA-scale `α=0` vs. B0 and `α=1` vs. cached `step1250` verified on **12 studies** (52 QA records, 12 losses, 12 gens, `dbdb325`) — does not exhaustively re-verify all 1,131 studies or `matched_opposite` rows. |
| Cache provenance | 28 entries under `<outputs_root>/cache/phase3a/` (`report_loss: 6`, `generate: 8`, `clinical: 8`, `score: 6`), 1 preprocessing config, 1 library bundle. | **Audit detail:** `.key.json` files intentionally omit `git_commit` (`null` in 28/28 keys) so identical evaluation paths share cache entries across doc/analysis commits; per-run commit lineage is tracked in `eval/*/summary.json` and `docs/phase3a_final_decision.md` §5. |
| Dyadic CIs & visual ranking "equivalence" | Phase 3A+ wrote that matched-pair `pairwise_accuracy` "did not degrade (`0.820 → 0.836`, CI `[−0.020, +0.051]`)." | **Correction:** A 95% CI spanning zero does **not** establish equivalence. Across dependence-aware estimators, 95% CIs are `[−0.020, +0.051]` (analytical dyadic), `[−0.034, +0.065]` (patient jackknife), and `[−0.045, +0.078]` (pigeonhole two-way bootstrap); minimum two-sided TOST equivalence margin at `α = 0.05` is **`±0.067`** (pigeonhole), so negative shifts up to `−4.5 pp` remain compatible with the data. Moreover, **pooled `ΔAUROC = −0.0108`** has patient-clustered 95% CI **`[−0.0209, −0.0009]`** (excludes zero; Task C). |
| Selection bias & oversampling in Phase 3A+ diagnostic panels; D1/D2 naming overlap | Phase 3A+ panels (`Task B 60`, `Task D1 96`, `Task D2 160`) conditioned on `step1250` AP HO failures; `D1/D2` named both Tasks and Diagnostic Hypotheses. | **Quantified oversampling (`task_a_audit.json`):** `ap_ho_fail` (`8.49%` of full val `1,131`) was oversampled **`4.71×`** (Task B 60), **`3.93×`** (Task D1 96), and **`3.09×`** (Task D2 160). Reweighting Phase 3A+ Task D1 by true validation stratum shares (`8.5% ap_ho_fail`, `45.0% ap_non_ho`, `46.5% pa`) changes B1 `ref_prefix_noleak` continuation macro F1 from `0.4029` (raw panel) to **`0.2733`** (below IPW B1 `free` `0.3123` because PA headers dropped PA F1 `0.347 → 0.123`), while IPW B1 `conflict_prefix` collapses even further to **`0.0270`** (vs. B0 `0.2013`). Phase 3A++ adopts distinct **H7–H10** identifiers to eliminate Task/Hypothesis naming collision. |

---

## 2. Task B — Local Conditional Supervision Amplification Analysis (`REMOTE_VERIFIED`, Training Data Only)

**Script:** `diag_pp_b_local_sup.py` (`e00103f`, exit `0`, CPU, `<outputs_root>/phase3a_pp/metrics/task_b_local_supervision.json`).
**Data:** Strictly training data — `pilot_train_20k_seed2026.jsonl` (`n = 20,000`), confirmed against full `train.jsonl` (`n = 145,471`). Real MedGemma tokenizer used for exact token-prefix analysis.

### 2.1 Global Anomaly Prevalence vs. Local Conditional `P_data(EOT | header)`

In `pilot_train_20k_seed2026.jsonl`, strict header-only targets represent only **`0.75%`** globally (`150 / 20,000`: `1.26%` of AP vs. `0.20%` of PA). Yet conditioning on the local examination-header phrasing reveals an **all-or-nothing split** in conditional termination probability `P_data(EOT | header) = #(header → EOT) / #(matching headers)`:

| Header Family (First Sentence, Pilot 20k Training Set) | ALL `n_eot / n_match` (`P_data(EOT)`) | AP `n_eot / n_match` (`P_data`) | PA `n_eot / n_match` (`P_data`) | Full Train 145k Confirmation |
|---|---:|---:|---:|---:|
| **`ap_portable_is_submitted`** (`"Portable [AP/upright/supine/…] … is submitted."`) | **`110 / 112` (`0.9821`)** | **`110 / 112` (`0.9821`)** | `0 / 0` (—) | **`850 / 858` (`0.9907`)** |
| **`any_is_submitted`** (ends with `"is submitted."`) | **`123 / 125` (`0.9840`)** | **`119 / 121` (`0.9835`)** | `4 / 4` (`1.0000`) | — |
| **`any_are_submitted`** (ends with `"are submitted."`) | **`17 / 20` (`0.8500`)** | `4 / 5` (`0.8000`) | `13 / 15` (`0.8667`) | — |
| `portable_prefix_any_ending` (starts with `"Portable…"`) | `121 / 417` (`0.2902`) | `121 / 417` (`0.2902`) | `0 / 0` (—) | — |
| `pa_and_lateral_provided` (`"PA and lateral … provided."`) | **`0 / 735` (`0.0000`)** | `0 / 53` (`0.0000`) | **`0 / 682` (`0.0000`)** | **`0 / 5,555` (`0.0000`)** |
| `pa_and_lateral_obtained` (`"PA and lateral … obtained/reviewed."`) | **`0 / 174` (`0.0000`)** | `0 / 9` (`0.0000`) | **`0 / 165` (`0.0000`)** | — |
| `ap_view_obtained_or_provided` (`"[Single] [Portable] AP … obtained/provided."`) | **`1 / 1,033` (`0.0010`)** | **`1 / 593` (`0.0017`)** | `0 / 440` (`0.0000`) | — |
| `frontal_and_lateral_any` (`"Frontal and lateral …"`) | **`1 / 1,220` (`0.0008`)** | `0 / 273` (`0.0000`) | `1 / 947` (`0.0011`) | — |
| `single_view_any` (`"Single frontal/AP/portable …"`) | **`0 / 354` (`0.0000`)** | `0 / 353` (`0.0000`) | `0 / 1` (`0.0000`) | — |

### 2.2 Exact Normalized Templates and MedGemma Leading-4-Token Prefix Variants

| Normalized First-Sentence Template / Leading 4-Token Prefix | `n_eot / n_match` | `P_data(EOT \| prefix)` |
|---|---:|---:|
| Template: `"portable ap upright chest radiograph <anon> at <time> is submitted"` | `16 / 16` | **1.0000** |
| Template: `"portable ap upright chest film <anon> at <time> is submitted"` | `15 / 15` | **1.0000** |
| Template: `"portable upright chest radiograph <anon> at <time> is submitted"` | `11 / 12` | **0.9167** |
| Template: `"portable supine chest film <anon> at <time> is submitted"` | `6 / 6` | **1.0000** |
| Template: `"pa and lateral views of the chest <anon> at <time> are submitted"` | `7 / 8` | **0.8750** |
| Template: `"pa and lateral views of the chest provided"` | `0 / 539` | **0.0000** |
| Template: `"ap portable upright view of the chest"` | `0 / 120` | **0.0000** |
| 4-token prefix: `'Portable semi-ere'` | `33 / 36` (HO) | **0.9167** |
| 4-token prefix: `'Portable AP upright chest'` | `39 / 77` (HO) | **0.5065** |
| 4-token prefix: `'Portable upright chest radi'` | `12 / 24` (HO) | **0.5000** |
| 4-token prefix: `'AP portable upright view'` | `0 / 122` (HO) | **0.0000** |
| 4-token prefix: `'Frontal and lateral'` | `0 / 1,218` (HO) | **0.0000** |

### 2.3 Comparison Against Model Post-Header `P_model(EOT | header)` Across Checkpoints

| Header Condition | Training `P_data(EOT \| header)` | B0 (`step0000`) | `step0313` | `step0625` | `step0938` | `step1250` |
|---|---:|---:|---:|---:|---:|---:|
| AP `"Portable AP upright chest radiograph ___ at ___ is submitted."` | **`0.9821`** (`1.000` exact) | `0.0000` (`−13.60`) | **`0.9864`** (`+5.10`) | **`0.9856`** (`+4.51`) | **`0.9542`** (`+3.58`) | **`0.9858`** (`+4.67`) |
| PA `"PA and lateral views of the chest provided."` | **`0.0000`** (`0/735`) | `0.0000` (`−13.38`) | `0.0129` (`−3.90`) | `0.0109` (`−4.30`) | `0.0032` (`−5.44`) | `0.0038` (`−5.50`) |

*(Parentheses show mean `logit(<end_of_turn>) − max_non_eos_logit` in nats from Phase 3A+ `task_b_gpu_diagnosis.json`.)*

**Mechanistic interpretation (observational association; causal validation gated to Task E `B1-Clean` vs. `B1-RandomDrop`):** Rather than paradoxically amplifying a `0.75%` global noise floor into a `98.6%` termination rate, cross-entropy SFT accurately calibrated the model to the **local conditional supervision distribution** `P_data(EOT | "…is submitted.") = 98.2%` (`99.1%` in full 145k train) vs. `P_data(EOT | "PA and lateral … provided.") = 0.0%`!

### 2.4 Severe Clinical Enrichment of AP Header-Only Targets in Training

Crucially, the `121` AP `"is submitted"` / header-only training targets are **strongly enriched for critically ill ICU radiographs** relative to complete AP and PA training studies (`pilot_train_20k_seed2026.jsonl`):

| CheXpert Observation | AP Header-Only (`n=121`) | AP Complete (`n=10,289`) | PA Complete (`n=9,571`) | Enrichment (`AP_HO / AP_COMP`) |
|---|---:|---:|---:|---:|
| `enlarged_cardiomediastinum` | **56.2%** (68) | 2.1% (216) | 1.0% | **26.8×** |
| `pleural_other` | **4.1%** (5) | 0.4% (44) | 0.9% | **10.3×** |
| `consolidation` | **19.8%** (24) | 3.4% (351) | 1.3% | **5.8×** |
| `support_devices` | **72.7%** (88) | 31.2% (3,206) | 3.9% | **2.3×** |
| `pneumothorax` | **9.1%** (11) | 4.4% (455) | 2.1% | **2.1×** |
| `lung_opacity` | **52.1%** (63) | 26.6% (2,737) | 12.8% | **2.0×** |
| `edema` | **28.9%** (35) | 15.3% (1,573) | 3.3% | **1.9×** |
| `pleural_effusion` | **37.2%** (45) | 20.8% (2,143) | 9.9% | **1.8×** |
| `atelectasis` | **36.4%** (44) | 21.3% (2,190) | 9.0% | **1.7×** |
| `no_finding` | **0.8%** (1) | 30.5% (3,143) | 57.5% | **0.03×** |

This explains the **two-step associative mechanism** behind Exploratory Hypothesis **H7 (Local Supervision Amplification)**: sick portable ICU AP images (tubes/lines, opacities, effusions, edema, consolidation, widened mediastinum) are disproportionately paired with `"Portable AP … is submitted."` headers in training, steering greedy decoding on sick AP validation scans into a header prefix whose local conditional supervision is `P_data(EOT | header) = 98.2%`. Causal proof requires comparing `B1-Clean` against `B1-RandomDrop` (Task E, `PENDING_APPROVAL`).
