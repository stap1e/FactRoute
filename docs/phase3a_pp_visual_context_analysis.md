# FactRoute Phase 3A++ — Logit-Scale Decomposition and Contextual Visual Grounding Analysis (Tasks C & D)

**Base Remote Revision:** `e00103fc9ecbe3a6abbc25e97622c27eae87e411` (isolated worktree `<outputs_root>/phase3a_pp/worktree`).
**Statuses:**
- **Task C (Cross-fitted affine decomposition, TOST equivalence audit, pneumothorax & support_devices deep dive):** **`REMOTE_VERIFIED`** / **`PILOT_OBSERVED`** (post hoc, CPU, `0.000` GPU-h).
- **Task D CPU preparation (frozen panels, strict patient-disjoint verification, natural erroneous prefix harvest, multi-channel prefix leakage audit, GPU script compile):** **`REMOTE_VERIFIED`**.
- **Task D GPU execution (`diag_pp_d1_forced_cont_gpu.py` + `diag_pp_d2_2x2_context_gpu.py`, est. `0.87` GPU-h `≤ 2.0` GPU-h ceiling):** **`BLOCKED`** — all 8 host GPUs (`0–7`) on `10.20.49.124` were continuously occupied (`8,181–17,179 MiB`, `63–100%` utilization) by external user (`lyj`) `UPCoL`/`EPL` training jobs throughout Phase 3A++. Honoring `AGENTS.md` GPU discipline, no external process was touched and no GPU was shared; turnkey scripts and SHA-256 frozen panels are staged for immediate execution once a single card clears.

---

## 1. Task C — Separating Discrimination, Logit Scale, and Prior Shift (`REMOTE_VERIFIED`, `PILOT_OBSERVED`)

**Script:** `diag_pp_c_affine_decomp.py` (`e00103f`, exit `0`, `<outputs_root>/phase3a_pp/metrics/task_c_affine_decomp.json`).
**Model:** Reusing full-validation endpoint Fact QA predictions (`n = 2,198` definite facts, 433 patients), fit per-observation **5-fold patient-grouped cross-fitted** affine regression:
$$s_{\text{B1}}(I) = a_k \cdot s_{\text{B0}}(I) + b_k + \text{residual}_k(I), \qquad s(I) = \log p_{\text{raw}}(\text{YES} \mid I, q_k) - \log p_{\text{raw}}(\text{NO} \mid I, q_k).$$
**Strict diagnostic caveat:** Cross-fitted affine/inverse-affine projections are used purely to measure how much of B1's prediction shift is linear scale + prior shift vs. image-specific residual change. They are **never** treated as improving the original pilot model or as an argument to restore B0's logit magnitude.

### 1.1 Pooled Cross-Fitted Variance Decomposition & Metric Reconciliation (`n = 2,198`, 433 Patients)

- **Global single-slope affine map:** `a = 0.2129 ± 0.0031`, `b = −0.2799 ± 0.0140`, out-of-fold **`R²_oof = 0.8157`**.
- **Per-observation cross-fitted affine map:** Pooled out-of-fold **`R²_oof = 0.8895`** (`RMSE_oof = 0.5124` nats) — **89.0% of all variance in B1's `YES`-vs.-`NO` log-odds is explained solely by observation-specific linear scale compression (`a_k ≈ 0.19–0.28`) and intercept shift (`b_k`) applied to B0's log-odds**, leaving **11.0%** image-specific non-affine residual variance!

| Readout (`n = 2,198`, 1,751 `YES` / 447 `NO`) | Acc | Pos Rec | Spec | Bal. Acc | AUROC | NLL | Brier | ECE | Conf | Mean / SD LO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **B0 raw (`step0000`)** | 0.8485 | 0.8418 | 0.8747 | 0.8583 | 0.9193 | 0.7245 | 0.1366 | 0.1297 | 0.9760 | `+3.26 / 6.54` |
| **B0 $\to$ B1 affine (OOF, zero residual)** | 0.8494 | 0.8429 | 0.8747 | 0.8588 | 0.9116 | 0.4323 | 0.1305 | 0.0827 | 0.7770 | `+0.41 / 1.46` |
| **B1 raw (`step1250`)** | 0.8512 | 0.8487 | 0.8613 | 0.8550 | 0.9085 | 0.4371 | 0.1328 | 0.0933 | 0.7701 | `+0.42 / 1.54` |
| *B1 inverse-affine to B0 (OOF, diag. only)* | 0.8467 | 0.8538 | 0.8188 | 0.8363 | 0.9096 | 0.7191 | 0.1289 | 0.1139 | 0.9606 | `+3.27 / 7.09` |

**Key finding:** Pure per-observation scale+prior mapping (`B0 → B1 affine`) reproduces **98% of B1's NLL shift** (`0.7245 → 0.4323` vs. `0.4371`), **98% of its confidence shift** (`0.976 → 0.777` vs. `0.770`), and **71% of the pooled AUROC dip** (`0.9193 → 0.9116` vs. `0.9085`, caused by heterogeneous `b_k` shifts reordering scores *across* observations!). Crucially, **pooled `ΔAUROC = −0.0108`** has a patient-clustered 95% CI of **`[−0.0209, −0.0009]`** (`ci95_excludes_zero = True`; TOST `α = 0.05` margin `0.0193`) — confirming a small but statistically non-zero pooled AUROC drop.

### 1.2 Per-Observation Cross-Fitted Affine Parameters, `ΔAUROC` CIs, TOST Bounds, and Residuals

| Observation | `n` (`pos/neg`) | `a_k` (CV) | `b_k` (CV) | `R²_oof` | `r(s0,s1)` | `ΔAUROC` [95% CI] | Min TOST Margin (`α=.05`) | Resid. Signal Gap (`pos−neg`) | `raw_lp` (`B0→B1`) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `pleural_effusion` | 270 (`207/63`) | `0.216` | `+0.145` | **0.864** | 0.932 | `−0.0079 [−0.026, +0.010]` | **0.022** | `+0.159` | `−0.47 → −1.81` |
| `edema` | 198 (`127/71`) | `0.239` | `−0.353` | **0.860** | 0.932 | `−0.0007 [−0.026, +0.026]` | **0.022** | `+0.239` | `−0.89 → −1.87` |
| `cardiomegaly` | 176 (`144/32`) | `0.189` | `+0.325` | **0.844** | 0.921 | `+0.0085 [−0.033, +0.048]` | **0.041** | `+0.145` | `−0.82 → −1.98` |
| `pneumonia` | 158 (`76/82`) | `0.215` | `−0.576` | **0.806** | 0.905 | `−0.0197 [−0.060, +0.021]` | 0.054 | `+0.040` | `−1.00 → −1.99` |
| `consolidation` | 70 (`28/42`) | `0.248` | `−0.636` | **0.795** | 0.899 | `−0.0013 [−0.031, +0.026]` | **0.025** | `+0.255` | `−0.76 → −1.75` |
| `enlarged_cardiom.` | 34 (`18/16`) | `0.281` | `−0.482` | 0.666 | 0.853 | `−0.0278 [−0.139, +0.068]` | 0.117 | `+0.183` | `−1.22 → −2.03` |
| `lung_opacity` | 209 (`201/8`) | `0.225` | `−0.846` | 0.654 | 0.823 | `−0.0429 [−0.127, +0.045]` | 0.113 | `−0.298` | `−0.64 → −1.86` |
| **`support_devices`** | 212 (`201/11`) | `0.210` | `−0.441` | **0.639** | 0.805 | `−0.0968 [−0.258, +0.075]` | 0.238 | **`−0.234`** | `−0.37 → −1.61` |
| **`pneumothorax`** | 143 (`32/111`) | `0.184` | `−0.474` | **0.559** | 0.754 | **`−0.0881 [−0.193, −0.005]`** | 0.174 | `+0.018` | `−1.34 → −1.87` |
| `no_finding` | 497 (`497/0`) | `0.114` | `+0.141` | 0.559 | 0.756 | `undef` (0 neg) | `undef` | `undef` | `−0.41 → −1.78` |
| `atelectasis` | 174 (`172/2`) | `0.169` | `+0.719` | 0.392 | 0.634 | `−0.2994 [−0.570, −0.028]` | 0.553 | `−0.226` | `−0.36 → −1.81` |
| `lung_lesion` | 37 (`33/4`) | `0.091` | `+0.563` | 0.320 | 0.671 | `−0.2197 [−0.440, +0.000]` | 0.410 | `−0.216` | `−2.04 → −2.16` |
| `fracture` | 17 (`12/5`) | `0.243` | `−0.376` | 0.043 | 0.643 | `+0.1917 [−0.083, +0.558]` | 0.470 | `+0.780` | `−2.23 → −2.31` |
| `pleural_other` | 3 (`3/0`) | `0.233` | `+0.725` | −0.560 | 0.906 | `undef` (0 neg) | `undef` | `undef` | `−3.25 → −2.54` |

- **Strictly bounded equivalence summary:** Only the four high-support balanced observations (`edema`, `pleural_effusion`, `consolidation`, `cardiomegaly`) support tight visual-ranking preservation within TOST margins `≤ 0.022–0.041` (and high affine `R²_oof = 0.795–0.864`). For matched-pair `Δ_pairwise_accuracy = +0.0155`, dependence-aware 95% CIs are `[−0.020, +0.051]` (analytical), `[−0.034, +0.065]` (patient jackknife), and `[−0.045, +0.078]` (pigeonhole), corresponding to a minimum TOST margin of **`±0.067`** — so small degradations up to `−4.5 pp` cannot be ruled out.

### 1.3 Deep Dive: `pneumothorax` and `support_devices`

1. **`pneumothorax` (`n = 143`: 32 pos / 111 neg; `ΔAUROC = −0.0881 [−0.193, −0.005]`, `R²_oof = 0.559`):**
   - **Stratifying by projection exposes a hidden view-confounded residual shift (`corr(resid, AP) = +0.272`):**
     - **PA (`n = 36`, 13 pos / 23 neg):** AUROC actually stayed stable/slightly up **`0.7358 → 0.7492`**, `acc 0.722 → 0.722`, `mean_resid = −0.326`!
     - **AP (`n = 107`, 19 pos / 88 neg):** AUROC dropped **`0.7165 → 0.6534` (`−0.0631`)**, `acc 0.841 → 0.841`, `mean_resid = +0.108`!
   - Thus, B1's pooled `−0.088` pneumothorax drop combines (a) a genuine `−0.063` AP discrimination loss (`44.1%` non-affine variance) with (b) a **`+0.433`-nat view-confounded residual shift** pushing AP negative log-odds upward relative to PA positive log-odds in the pooled ranking!
2. **`support_devices` (`n = 212`: 201 pos / 11 neg; `ΔAUROC = −0.0968 [−0.258, +0.075]`, `R²_oof = 0.639`):**
   - **View stratification resolves the extreme class-imbalance artifact:**
     - **PA (`n = 26`, 22 pos / 4 neg):** AUROC stays high **`0.9318 → 0.9091`** (`mean_resid = −0.199`).
     - **AP (`n = 186`, 179 pos / 7 neg):** Even **B0** was at chance (`AUROC = 0.5164`, `lo_pos = +8.50` vs. `lo_neg = +8.36` — B0 already assumed nearly every AP film has a line/tube!), and B1 slipped to `0.3651` on the 7 AP explicit negatives (`mean_resid_neg = +0.228`, `resid_signal_gap = −0.234`, `7` damaged vs. `1` repaired; `Brier 0.054 → 0.090`, `ECE 0.056 → 0.132`). Because `n_neg = 11` (only 7 AP, 4 PA), uncertainty is wide (`TOST margin = 0.238`).

---

## 2. Task D — Frozen Panels, Multi-Channel Prefix Leakage Audit & Staged GPU Diagnostics

### 2.1 Frozen Validation Panels (`REMOTE_VERIFIED`, CPU)

Built by `diag_pp_d_panel_and_leakage_cpu.py` (`e00103f`, exit `0`, `<outputs_root>/phase3a_pp/metrics/task_d_panel_and_leakage_audit.json`):

| Panel Artifact (`<outputs_root>/phase3a_pp/manifests/`) | SHA-256 (prefix) | Composition & Disjointness Guarantee | Status |
|---|---|---|---|
| `task_d1_ho96_panel.json` | `3944f1cc54c5a952…` | All **96** `step1250` AP HO studies (53 unique patients); 96/96 carry sheet `correct_image`, `no_image`, `random_image`; **52/96** carry verified `matched_opposite_image` partners. | `REMOTE_VERIFIED` |
| `task_d2_indep_2x2_panel.json` | `7882b569b3efc763…` | **52** balanced matched positive-negative pairs (`10 pleural_effusion`, `12 edema`, `7 cardiomegaly`, `3 consolidation`, `3 pneumothorax`, `5 lung_opacity`, `12 pneumonia`; 42 PA / 10 AP; **94 unique patients**), **strictly patient-disjoint** from all 93 patients in `ho_96` and Phase 3A+ Task D1 (`0` shared patients verified). Plus **30** naturally self-generated erroneous openings harvested per checkpoint (`69` found in B1, 100% `false_normal_opening`; `91` found in B0: `88` false-normal, `3` false-positive). | `REMOTE_VERIFIED` |

### 2.2 Multi-Channel Prefix Leakage Audit Beyond CheXbert Positives (`REMOTE_VERIFIED`, CPU)

Auditing every prefix set across explicit negation cues, uncertainty/hedging cues, technical/projection cues (`AP/PA/portable/upright/supine/lateral`), device terms, clinical finding words, and MedGemma token lengths uncovered an **important leakage channel in Phase 3A+'s `ref_prefix_noleak`**:

| Prefix Set (`n`) | Mean Words / Tokens `[min, max]` | Negation Cues | Uncertainty Cues | Tech / Proj Cues | Explicit View Word (`AP/PA/…`) | Device Cues | Clinical Finding Words |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Phase 3A+ `ref_prefix_noleak` (96)** | `8.01 / 9.75 [7, 19]` | `0.000` | `0.000` | **`1.000`** | **`0.990`** | `0.010` | `0.000` |
| **Phase 3A++ `2×2 Ctx+` (52)** | `6.29 / 7.40 [7, 9]` | `0.000` | `0.000` | **`0.000`** | **`0.000`** | `0.000` | `1.000` (target only) |
| **Phase 3A++ `2×2 Ctx−` (52)** | `6.40 / 7.52 [7, 8]` | `1.000` | `0.000` | **`0.000`** | **`0.000`** | `0.000` | `1.000` (target only) |
| **Natural self-erroneous B1 (30)** | `5.13 / 6.20 [5, 13]` | `1.000` | `0.033` | `0.000` | `0.000` | `0.000` | `1.000` |
| **Natural self-erroneous B0 (30)** | `7.40 / 12.00 [9, 23]` | `0.967` | `0.000` | `0.000` | `0.000` | `0.000` | `1.000` |

**Audit finding:** Although Phase 3A+'s `ref_prefix_noleak` contained `0/480` CheXbert positives and `0%` clinical/negation/uncertainty words, **`99.0%` carried explicit projection words (`AP portable` vs. `PA and lateral`)** — which strongly leak MIMIC-CXR ICU-vs.-outpatient disease prevalence (explaining both B1's `+18.8 pp` `no_image` accuracy jump under `ref_prefix_noleak` and its PA F1 drop `0.347 → 0.123`). By contrast, the new Phase 3A++ `2×2 Ctx+` / `Ctx−` prefixes have **`0.0%` projection/technical cues, `0.0%` uncertainty cues, `0.0%` device cues**, and matched `7.40` vs. `7.52` token lengths.

### 2.3 Task D GPU Diagnostics Status (`BLOCKED` — Turnkey Staged Handoff, `≤ 2.0` GPU-h)

**Blocker (`REMOTE_VERIFIED` via `nvidia-smi` at `05:10`, `05:13`, `05:18 UTC`):** All 8 GPUs (`0–7`) on `10.20.49.124` were continuously occupied (`8,181–17,179 MiB`, `63–100%` utilization) by external user (`lyj`) `UPCoL`/`EPL` training jobs. Per `AGENTS.md`, no GPU was shared or interrupted.

Both diagnostic scripts passed `python -m py_compile` on remote (`e00103f`, exit `0`) and stay well within the `2.00` GPU-h ceiling:

| Script (`<outputs_root>/phase3a_pp/`) | Diagnostic Design | Est. GPU-h | Output Artifact | Status |
|---|---|---:|---|---|
| `diag_pp_d1_forced_cont_gpu.py` | `step1250` forced continuation (`min_new_tokens=30`, `max=256`, `bs=4`, diagnostic only) under `correct_image` (`96`), `no_image` (`96`), `fixed_random_image` (`96`), `matched_opposite_image` (`52`) + CheXbert 5m/14a + target flip rate + patient-boot CIs | **`~0.22` GPU-h** | `metrics/task_d1_forced_cont_image_dep.json` | `BLOCKED` (`NOT_RUN`, staged) |
| `diag_pp_d2_2x2_context_gpu.py` | Strictly patient-disjoint `52`-pair `2×2` (`Img± × Ctx±`, plus `Ctx0`) Fact QA + `24`-pair `2×2` report continuation + `30`-case natural self-erroneous prefix lock-in + CheXbert multi-status leakage check at BOTH `step0000` and `step1250` | **`~0.65` GPU-h** | `metrics/task_d2_indep_2x2_context.json` | `BLOCKED` (`NOT_RUN`, staged) |
| **Total Task D GPU** | **Well below `2.00` GPU-h diagnostic ceiling (43.5%)** | **`~0.87` GPU-h** | — | **`BLOCKED`** |

**Exact turnkey launch commands (once any single GPU reports `0 MiB` via `nvidia-smi`):**
```bash
cd <outputs_root>/phase3a_pp/worktree
CUDA_VISIBLE_DEVICES=<idle_gpu> python -u <outputs_root>/phase3a_pp/diag_pp_d1_forced_cont_gpu.py \
  | tee <outputs_root>/phase3a_pp/logs/task_d1_forced_cont.log
CUDA_VISIBLE_DEVICES=<idle_gpu> python -u <outputs_root>/phase3a_pp/diag_pp_d2_2x2_context_gpu.py \
  | tee <outputs_root>/phase3a_pp/logs/task_d2_indep_2x2.log
```
