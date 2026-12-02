# FactRoute Phase 3A+ — Language Prior Amplification, Visual Utilization & Interventions (Tasks C & D)

**Status:** All analyses below are **`PILOT_OBSERVED`** (**post hoc**, single-seed `seed=2026`, MIMIC-CXR validation split, report-derived references — never equated with independently verified image truth); numerical equivalence checks and script executions are **`REMOTE_VERIFIED`**.

---

## 1. Executive Synthesis: Decomposing the `V_t` and `S` Drops

The Phase 3A pilot observed `V_t: 1.022 → 0.372 nats`, `no_image` accuracy `0.517 → 0.646`, and matched-pair sensitivity `S: 0.427 → 0.286`. Post-hoc analysis across Tasks C and D shows that these shifts reflect **four distinct, quantified mechanisms** — NOT a wholesale destruction of visual representations:

1. **Out-of-format ~4× logit-scale compression (calibration softening):** Training exclusively on long radiology reports reduces 1-word Fact QA logit magnitudes by **3.6–4.7×** (`correct_image` mean confidence `0.976 → 0.769`; `logodds_pos − logodds_neg` `10.99 → 2.48 nats`; matched-pair `D_logodds` `6.55 → 1.59 nats` AND non-target log-odds disturbance `3.61 → 0.99 nats`), while shifting raw probability mass away from `{YES, NO, UNCERTAIN}` (`ΔA_raw = −1.077 nats` even as normalized `ΔA_norm = +0.287 nats`).
2. **Between-observation class-prior shift (language-prior amplification):** **100.0%** of the `+12.92 pp` `no_image` accuracy jump (`284 / 2,198` facts) comes from exactly **three observations** (`atelectasis` +170, `cardiomegaly` +112, `enlarged_cardiomediastinum` +2) crossing 0 in their constant per-question text-only prior log-odds, with **zero within-observation discrimination** (`AUROC = 0.500` identically). Consequently, `ΔV_norm` is sharply negative on `YES` facts (`−0.948 nats`) yet **strictly positive (`+0.522 nats`, improved!) on explicit `NO` facts**.
3. **Preserved core visual ranking alongside selective observation drops:** Across all 323 matched pairs, rank-based **pairwise accuracy (`D > 0`) did not degrade** (`0.820 → 0.836`, `Δ = +0.0155`, dyadic 95% CI `[−0.020, +0.051]`), and within-observation AUROCs remained virtually unchanged on the four largest balanced findings (`pleural_effusion 0.938→0.930`, `edema 0.887→0.887`, `consolidation 0.936→0.935`, `cardiomegaly 0.824→0.833`). Genuine visual discrimination losses did appear selectively on **`pneumothorax`** (`0.730 → 0.642`) and **`support_devices`** (`0.673 → 0.576`, 11 negs), plus a modest drop in matched-pair signal-to-disturbance ratio (`D_lo / nt_lo: 1.81 → 1.60`).
4. **Heightened exposure bias / prefix lock-in during free-form generation (Task D1 & D2):** While frozen visual representations remain accessible, B1 is far more easily hijacked by conflicting or header-only text prefixes than B0 (`conflict_prefix` continuation 5-main recall `0.059` vs. B0 `0.329`), and the free-generation CheXbert crash occurs as a sharp late-stage cliff between LoRA scales `α = 0.75` and `α = 1.00`, decoupled from smooth monotonic logit compression across `α ∈ [0, 1]`.

---

## 2. Task C — Language Prior Amplification Across Conditions & Checkpoints (`diag_c_cpu.py`)

### 2.1 Full Endpoint Comparison (`step0000` → `step1250`, `n = 2,198` Definite Facts, 433 Patients; `matched_opposite`: `n = 2,118`, 211 Patients)

| Condition | Ckpt | `YES` / `NO` / `UNC` Rate | Acc | Bal. Acc | Pos Rec | Spec | AUROC (LO) | AUPRC (LO) | Brier | ECE | Conf | `logp_norm` | `logp_raw` | `LO_pos / LO_neg` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `correct_image` | B0 | `0.696 / 0.304 / 0.000` | 0.8485 | 0.8583 | 0.8418 | 0.8747 | 0.9193 | 0.9707 | 0.1366 | 0.1296 | 0.9760 | −0.7246 | −0.8197 | `+5.50 / −5.49` |
| `correct_image` | B1 | `0.704 / 0.296 / 0.000` | 0.8512 | 0.8550 | 0.8487 | 0.8613 | 0.9085 | 0.9686 | 0.1330 | 0.0937 | 0.7695 | −0.4379 | −1.8971 | `+0.92 / −1.56` |
| `no_image` | B0 | `0.321 / 0.679 / 0.000` | 0.5173 | 0.6904 | 0.3986 | 0.9821 | 0.8083 | 0.9428 | 0.4415 | 0.4048 | 0.8812 | −1.7461 | −1.9108 | `−1.58 / −4.07` |
| `no_image` | B1 | `0.496 / 0.504 / 0.000` | 0.6465 | 0.7298 | 0.5894 | 0.8703 | 0.8097 | 0.9383 | 0.2882 | 0.3418 | 0.7373 | −0.8102 | −1.8697 | `−0.16 / −1.39` |
| `neutral_image` | B0 | `0.400 / 0.600 / 0.000` | 0.5946 | 0.7372 | 0.4969 | 0.9776 | 0.8200 | 0.9461 | 0.3681 | 0.3516 | 0.9462 | −1.6519 | −1.6921 | `+0.65 / −4.56` |
| `neutral_image` | B1 | `0.513 / 0.487 / 0.000` | 0.6597 | 0.7348 | 0.6082 | 0.8613 | 0.8104 | 0.9404 | 0.2568 | 0.1913 | 0.7170 | −0.7228 | −1.5692 | `+0.03 / −1.07` |
| `random_image` | B0 | `0.491 / 0.509 / 0.000` | 0.6033 | 0.6677 | 0.5591 | 0.7763 | 0.7212 | 0.8862 | 0.3686 | 0.3579 | 0.9577 | −2.2089 | −2.2987 | `+1.13 / −3.97` |
| `random_image` | B1 | `0.523 / 0.477 / 0.000` | 0.6274 | 0.6753 | 0.5945 | 0.7562 | 0.7167 | 0.8814 | 0.2812 | 0.1617 | 0.7571 | −0.8576 | −2.2672 | `−0.03 / −1.32` |
| `matched_opposite` | B0 | `0.500 / 0.500 / 0.000` | 0.5670 | 0.5708 | 0.5545 | 0.5872 | 0.5958 | 0.6864 | 0.4040 | 0.3971 | 0.9633 | −2.6298 | −2.7644 | `+1.17 / −1.12` |
| `matched_opposite` | B1 | `0.524 / 0.476 / 0.000` | 0.5751 | 0.5734 | 0.5805 | 0.5663 | 0.5895 | 0.6753 | 0.2995 | 0.2047 | 0.7731 | −0.8871 | −2.4704 | `+0.06 / −0.46` |

### 2.2 Five-Checkpoint Monitoring Trajectory (`val_monitor_500`, `n = 946` Definite Facts, 194 Patients)

| Ckpt | `correct` Acc / Bal / AUROC / Conf / `LO_pos,LO_neg` | `no_image` `YES` / Acc / Brier / `logp_n` | `V_norm` (no-img) | MP `D_lo` / `S_prob` / `pw_acc` / `nt_lo` |
|---|---|---|---|---|
| `step0000` | `0.845 / 0.853 / 0.9119 / 0.978 / +5.62, −5.34` | `0.318 / 0.525 / 0.4388 / −1.763` | `+1.016` | `6.592 / 0.425 / 0.819 / 3.486` |
| `step0313` | `0.864 / 0.849 / 0.9027 / 0.834 / +1.43, −1.74` | `0.308 / 0.501 / 0.3093 / −0.875` | `+0.479` | `2.016 / 0.330 / 0.834 / 1.106` |
| `step0625` | `0.841 / 0.854 / 0.9112 / 0.796 / +0.94, −2.02` | `0.385 / 0.546 / 0.3085 / −0.877` | `+0.426` | `1.863 / 0.313 / 0.841 / 1.018` |
| `step0938` | `0.846 / 0.843 / 0.9008 / 0.780 / +0.96, −1.62` | `0.385 / 0.546 / 0.2991 / −0.844` | `+0.405` | `1.650 / 0.294 / 0.841 / 0.961` |
| `step1250` | `0.856 / 0.852 / 0.9000 / 0.778 / +0.99, −1.51` | `0.481 / 0.633 / 0.2954 / −0.829` | `+0.400` | `1.638 / 0.295 / 0.841 / 0.943` |

Notice the temporal dissociation: **89% of the logit-scale compression** (`D_lo: 6.59 → 2.02`, `nt_lo: 3.49 → 1.11`, `conf: 0.978 → 0.834`) occurs in the **first 25% of training (`step0000 → 0313`)**, BEFORE `no_image` `YES` rate even rises (`0.318 → 0.308`), whereas the class-prior jump (`no_image` `YES` rate `0.308 → 0.385 → 0.481`, accuracy `0.501 → 0.546 → 0.633`) accumulates across `step0313 → 1250`!

### 2.3 Exact `ΔA = ΔB + ΔV` Decomposition by Control, Normalization, and Polarity (`n = 2,198`, Patient-Clustered 95% CIs)

| Control | Scale & Stratum | `n` | `ΔA` [95% CI] | `ΔB` [95% CI] | `ΔV = ΔA − ΔB` [95% CI] |
|---|---|---:|---|---|---|
| `no_image` | All (`logp_norm`) | 2,198 | `+0.2866 [+0.218, +0.355]` | `+0.9359 [+0.834, +1.025]` | **`−0.6493 [−0.748, −0.542]`** |
| `no_image` | All (`logp_raw`) | 2,198 | **`−1.0775 [−1.143, −1.008]`** | `+0.0411 [−0.058, +0.128]` | **`−1.1185 [−1.226, −0.999]`** |
| `no_image` | `YES` (`logp_norm`) | 1,751 | `+0.2882 [+0.211, +0.372]` | **`+1.2364 [+1.129, +1.332]`** | **`−0.9482 [−1.064, −0.827]`** |
| `no_image` | `NO` (`logp_norm`) | 447 | `+0.2805 [+0.159, +0.418]` | **`−0.2413 [−0.268, −0.216]`** | **`+0.5218 [+0.397, +0.661]`** |
| `no_image` | `NO` (`logp_raw`) | 447 | `−1.1864 [−1.318, −1.040]` | `−1.1535 [−1.203, −1.109]` | `−0.0329 [−0.171, +0.117]` |
| `neutral_image` | All (`logp_norm`) | 2,198 | `+0.2866 [+0.218, +0.355]` | `+0.9291 [+0.803, +1.039]` | `−0.6425 [−0.753, −0.520]` |
| `neutral_image` | `YES` / `NO` (`logp_norm`) | 1,751 / 447 | `+0.2882` / `+0.2805` | `+1.2219` / `−0.2180` | `−0.9337` / **`+0.4985`** |
| `random_image` | All (`logp_norm`) | 2,198 | `+0.2866 [+0.218, +0.355]` | `+1.3513 [+1.211, +1.489]` | `−1.0647 [−1.203, −0.927]` |
| `random_image` | `YES` / `NO` (`logp_norm`) | 1,751 / 447 | `+0.2882` / `+0.2805` | `+1.4525` / `+0.9550` | `−1.1643` / `−0.6745` |

Identity residual `max |ΔA − (ΔB + ΔV)| ≤ 1.8 × 10⁻¹⁵` across every slice.

### 2.4 Why Did `no_image` Accuracy Rise `+12.92 pp`? Per-Observation Diagnosis (`n = 2,198`)

Under `no_image`, every study asking observation $k$ receives the **identical text-only prompt with zero image tokens**, so within-observation discrimination is identically **`0.500`** at both checkpoints (`no_image` pooled AUROC `0.808 → 0.810` comes purely from between-observation prior ranking; Pearson correlation of `no_image` log-odds with 20k training definite positive prevalence is `0.502 → 0.503`).

| Observation | `n` (`pos / neg`) | `correct` Acc (`B0→B1`) | `correct` AUROC (`B0→B1`) | `correct` LO Gap (`B0→B1`) | `no_image` `YES` (`B0→B1`) | `no_image` Acc (`B0→B1`) | `no_image` LO (`B0→B1`) | `V_no` (`B0→B1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`atelectasis`** | 174 (`172 / 2`) | `0.983 → 0.989` | `0.767 → 0.468` | `+0.81 → −0.09` | **`0.00 → 1.00`** | **`0.011 → 0.989` (+170)** | **`−1.00 → +1.88`** | `+1.22 → +0.00` |
| **`cardiomegaly`** | 176 (`144 / 32`) | `0.778 → 0.864` | **`0.824 → 0.833`** | `6.38 → 1.35` | **`0.00 → 1.00`** | **`0.182 → 0.818` (+112)** | **`−2.69 → +0.38`** | `+1.61 → +0.21` |
| **`enlarged_cardiom.`** | 34 (`18 / 16`) | `0.706 → 0.765` | `0.823 → 0.795` | `4.17 → 1.35` | **`0.00 → 1.00`** | **`0.471 → 0.529` (+2)** | **`−2.62 → +0.75`** | `+0.73 → +0.20` |
| `pleural_effusion` | 270 (`207 / 63`) | `0.863 → 0.874` | **`0.938 → 0.930`** | `11.21 → 2.58` | `0.00 → 0.00` | `0.233 → 0.233` (0) | `−3.12 → −1.12` | `+1.81 → +0.82` |
| `edema` | 198 (`127 / 71`) | `0.717 → 0.712` | **`0.887 → 0.887`** | `9.18 → 2.42` | `0.00 → 0.00` | `0.359 → 0.359` (0) | `−5.31 → −1.88` | `+1.77 → +0.70` |
| `consolidation` | 70 (`28 / 42`) | `0.843 → 0.843` | **`0.936 → 0.935`** | `9.01 → 2.47` | `0.00 → 0.00` | `0.600 → 0.600` (0) | `−4.25 → −1.25` | `+1.11 → +0.38` |
| `pneumonia` | 158 (`76 / 82`) | `0.703 → 0.671` | `0.772 → 0.752` | `5.88 → 1.31` | `0.00 → 0.00` | `0.519 → 0.519` (0) | `−4.75 → −1.62` | `+0.49 → +0.22` |
| `pneumothorax` | 143 (`32 / 111`) | `0.811 → 0.811` | **`0.730 → 0.642`** | `3.85 → 0.72` | `0.00 → 0.00` | `0.776 → 0.776` (0) | `−4.31 → −2.12` | `−0.35 → +0.08` |
| `support_devices` | 212 (`201 / 11`) | `0.943 → 0.915` | **`0.673 → 0.576`** | `4.42 → 0.72` | `0.00 → 0.00` | `0.052 → 0.052` (0) | `−4.12 → −1.62` | `+3.57 → +1.39` |
| `lung_opacity` | 209 (`201 / 8`) | `0.904 → 0.761` | `0.864 → 0.821` | `5.69 → 1.00` | `1.00 → 1.00` | `0.962 → 0.962` (0) | `+1.00 → +0.00` | `+0.07 → +0.14` |
| `lung_lesion` | 37 (`33 / 4`) | `0.351 → 0.676` | `0.780 → 0.561` | `3.49 → 0.08` | `0.00 → 0.00` | `0.108 → 0.108` (0) | `−2.88 → −0.12` | `−0.36 → +0.13` |
| `fracture` | 17 (`12 / 5`) | `0.235 → 0.294` | `0.517 → 0.708` | `−1.11 → +0.26` | `0.00 → 0.00` | `0.294 → 0.294` (0) | `−3.75 → −1.38` | `−0.86 → −0.02` |
| `no_finding` | 497 (`497 / 0`) | `0.938 → 0.964` | `undef` (0 neg) | `undef` | `1.00 → 1.00` | `1.000 → 1.000` (0) | `+1.12 → +0.75` | `+0.07 → +0.02` |
| `pleural_other` | 3 (`3 / 0`) | `0.000 → 0.333` | `undef` (0 neg) | `undef` | `0.00 → 0.00` | `0.000 → 0.000` (0) | `−6.06 → −1.88` | `+1.30 → +1.18` |

**Exact arithmetic:** `(170 + 112 + 2) / 2,198 = +12.921 pp` (`0.51729 → 0.64650`). Zero other observations changed their `no_image` argmax.

### 2.5 Matched-Pair `YES`-vs.-`NO` Log-Odds Discrimination & Dyadic Bootstrap Audit (`diag_c_cpu.py`)

**Audit of existing Phase 3A bootstrap (`factroute/analysis/dynamics.py::clusters_of_pairs`):**
Phase 3A formed union-find connected components over both patients in each matched pair. On this validation split, **311 of 323 pairs (96.28%)** collapse into **one giant connected component** (12 components total: sizes `[311, 2, 1, 1, 1, …]`), and **582 of 604 non-target disturbance items (96.36%)** collapse into one giant component (9 components: `[582, 6, 4, 2, 2, …]`). Multinomial component resampling therefore omits the giant component in ~35% of draws, yielding coarse/degenerate intervals (e.g., `dS_prob: [−0.362, −0.073]` and `d_pairwise_acc: [−0.083, +0.267]`).

Using the symmetric fixed positive-fact score `LO(I, q) = log p(YES | I, q) − log p(NO | I, q)` (`D_logodds = LO(I⁺, q) − LO(I⁻, q)`, `nt_logodds = |LO(I_own, c) − LO(I_opp, c)|`) across **four dependence-aware dyadic estimators** (Cameron–Gelbach–Miller analytical dyadic SE, leave-one-patient-out jackknife, Owen pigeonhole two-way patient bootstrap, and greedy maximal patient-disjoint subset):

| Matched-Pair Contrast (`B1 − B0`, 323 pairs / 604 non-target items) | B0 Mean | B1 Mean | `Δ (B1 − B0)` | Old Comp. Boot 95% CI *(degenerate)* | Analytical Dyadic 95% CI | Patient Jackknife 95% CI | Pigeonhole Two-Way 95% CI | Patient-Disjoint Subset (`n=70/48`) |
|---|---:|---:|---:|---|---|---|---|---|
| `D_logodds` (nats) | 6.551 | 1.588 | **−4.963** | `[−6.79, −2.57]` | **`[−5.64, −4.29]`** | `[−5.89, −4.04]` | `[−5.99, −3.75]` | `−4.58 [−5.81, −3.34]` |
| `S_prob` (`p(YES⁺) − p(YES⁻)`) | 0.427 | 0.286 | **−0.142** | `[−0.362, −0.073]` | **`[−0.185, −0.098]`** | `[−0.199, −0.084]` | `[−0.209, −0.068]` | `−0.124 [−0.203, −0.044]` |
| `pairwise_accuracy` (`D > 0`, tie=0.5) | 0.820 | 0.836 | **+0.0155** | `[−0.083, +0.267]` | **`[−0.020, +0.051]`** | `[−0.034, +0.065]` | `[−0.045, +0.078]` | `+0.014 [−0.063, +0.091]` |
| `nt_disturbance_prob` | 0.189 | 0.164 | −0.0249 | `[−0.194, +0.042]` | **`[−0.062, +0.013]`** | `[−0.075, +0.025]` | `[−0.082, +0.032]` | `−0.023 [−0.100, +0.053]` |
| `nt_disturbance_logodds` (nats) | 3.611 | 0.991 | **−2.620** | `[−3.86, −0.81]` | **`[−3.05, −2.19]`** | `[−3.22, −2.02]` | `[−3.42, −1.98]` | `−2.59 [−3.58, −1.60]` |

**Key interpretation:** Both target log-odds separation (`4.13×`) and non-target log-odds disturbance (`3.64×`) shrink in lockstep (signal-to-disturbance ratio `1.81 → 1.60`), while pairwise rank accuracy stays slightly positive (`0.820 → 0.836`, NS). Matched-pair sensitivity reflects report-derived pair labels and is NOT equivalent to independently verified visual ground truth.

---

## 3. Task D1 — Bounded Post-Hoc Prefix Intervention (`diag_d1_prefix_gpu.py`)

**Protocol:** Fixed 96-study stratified panel from `val_monitor_500` (`32 ap_ho_fail`, `32 ap_non_ho`, `32 pa`; `16` native leakage-free reference headers; GPU cost `1.1703` GPU-h on Card 2, `dbdb325`). Leakage verification: `ref_prefix_noleak` produced **0 / 480** CheXbert 5-main positives. Prefixes are **diagnostic interventions only**, not deployable inputs.

| Ckpt | Prefix Condition (`pref_w`) | Cont. Words | Imm. Stop (`p_eot0`) | **Cont.-Only** 5m Macro / Micro F1 (R / P) | `ap_ho_fail` Cont. 5m Macro / Micro | `pa` Cont. 5m Macro / Micro | QA `cor` Acc / AUROC | QA `no` Acc (`YES`) | QA `V_norm` / `V_raw` / `acc_adv` |
|---|---|---:|---:|---|---|---|---|---|---|
| B0 | `free` (0.0) | 59.4 | 0.0% (`0.000`) | `0.3583 / 0.5683` (`0.612 / 0.531`) | `0.3602 / 0.5806` | `0.3111 / 0.4516` | `0.835 / 0.9275` | `0.487 (0.250)` | `+1.215 / +1.275 / +0.348` |
| B0 | `ref_prefix_noleak` (8.0) | 63.2 | 0.0% (`0.000`) | `0.3350 / 0.5444` (`0.577 / 0.516`) | `0.3306 / 0.5400` | `0.3067 / 0.4615` | `0.844 / 0.9289` | `0.540 (0.348)` | `+0.478 / +0.522 / +0.304` |
| B0 | `self_prefix` (8.1) | 52.4 | 0.0% (`0.000`) | `0.3574 / 0.5652` (`0.612 / 0.525`) | `0.3634 / 0.5833` | `0.2333 / 0.3571` | `0.812 / 0.9216` | `0.545 (0.353)` | `+0.094 / +0.537 / +0.268` |
| B0 | `conflict_prefix` (11.0) | 74.8 | 0.0% (`0.001`) | **`0.2105 / 0.3314`** (**`0.329`** / `0.333`) | `0.1942 / 0.3117` | `0.1150 / 0.2105` | `0.638 / 0.8251` | `0.210 (0.027)` | **`+0.640 / +0.646 / +0.429`** |
| **B1** | `free` (0.0) | 24.7 | 0.0% (`0.000`, 31.3% HO) | `0.2118 / 0.3509` (`0.235 / 0.690`) | `0.0333 / 0.0444` | `0.3467 / 0.5385` | `0.839 / 0.9213` | `0.589 (0.415)` | `+0.458 / −0.024 / +0.250` |
| **B1** | **`ref_prefix_noleak` (8.0)** | **38.2** | **1.0%** (`0.016`) | **`0.4029 / 0.5769`** (`0.529 / 0.634`) | **`0.4456 / 0.6047`** | `0.1231 / 0.3636` | `0.866 / 0.8999` | `0.777 (0.746)` | `+0.146 / +0.506 / +0.089` |
| **B1** | `self_prefix` (7.8) | 15.1 | **35.4%** (`0.351`) | `0.1453 / 0.2549` (`0.153 / 0.765`) | **`0.0000 / 0.0000`** (`100%` stop!) | `0.4000 / 0.5833` | `0.853 / 0.9028` | `0.768 (0.701)` | `+0.071 / −0.012 / +0.085` |
| **B1** | **`conflict_prefix` (11.0)** | **16.1** | 0.0% (`0.028`) | **`0.0734 / 0.1064`** (**`0.059`** / `0.556`) | `0.1058 / 0.1600` | **`0.0000 / 0.0000`** | `0.844 / 0.8054` | `0.732 (0.737)` | **`+0.147 / −0.113 / +0.112`** |

**Three diagnostic discoveries from Task D1:**
1. **Zero-leakage AP technical header unleashes B1 above B0:** Supplying an 8-word neutral opening without `"…is submitted."` drops `ap_ho_fail` immediate stop from `100.0%` (`self_prefix`, `p_eot0=0.992`) to `3.1%` (`p_eot0=0.038`) and lifts B1 continuation-only 5-main F1 across all 96 studies to **`0.4029 / 0.5769`**, outperforming B0 `free` (`0.3583 / 0.5683`). On the strictly native-reference-header subgroup (`n=16`), B1 jumps `0.1467 / 0.2500 → 0.4476 / 0.7273` (vs. B0 `0.3478 / 0.5714`). Conversely, on `pa` studies, a `"PA and lateral…"` header lowers B1 continuation F1 (`0.3467 → 0.1231`) because MIMIC PA headers strongly predict normal outpatient templates.
2. **Severe exposure bias / prefix lock-in in B1 vs. B0:** Under `conflict_prefix`, B0 resists the false clinical opening and writes `74.8` words recovering `32.9%` 5-main recall (`F1 0.211 / 0.331`), whereas B1 collapses into the conflicting text (`16.1` words, `5.9%` recall, `F1 0.073 / 0.106`; `0.000` on PA).
3. **Greater text-context susceptibility in Fact QA:** Adding any `"Draft report opening:"` context shrinks B1's `V_norm` to `+0.07–0.15` and `acc_adv` to `+0.085–0.112` (under `conflict_prefix`, B0 retains `acc_adv = +0.429` and `V_norm = +0.640`, vs. B1 `acc_adv = +0.112`, `V_norm = +0.147`, `V_raw = −0.113`).

---

## 4. Task D2 — Bounded Post-Hoc LoRA-Scale Intervention `W(α) = W_base + α ΔW_LoRA` (`diag_d2_lora_scale_gpu.py`)

**Strict caveat:** **POST-HOC DIAGNOSTIC ONLY** — these results must **not** be used to select a deployment `α` or retrospectively tune the Phase 3A pilot.

**Endpoint Equivalence Verification (`REMOTE_VERIFIED`, 12-study slice, 52 QA records, 238 LoRA modules):**
- `α = 0.00` vs. freshly loaded frozen B0: **`max_abs_diff_log_prob = 0.0`**, **`max_abs_diff_report_loss = 0.0`**, **`12/12` exact generations**.
- `α = 1.00` vs. cached Phase 3A `step1250`: **`max_abs_diff_log_prob = 0.0`**, **`max_abs_diff_report_loss = 0.0`**.

**Full Sweep (`n = 160` stratified panel from `val_monitor_500`: `42 ap_ho_fail`, `38 ap_non_ho`, `80 pa`; `80` matched pairs; GPU cost `1.3331` GPU-h on Card 1, `dbdb325`):**

| `α` | `TF_loss` | `cor` Acc / Bal / AUROC | `cor` Conf / ECE / `logp_raw` | `no` Acc (`YES`) | `V_no` norm / raw / `adv` | `V_rnd` `adv` | MP `D_lo` / `S` / `pw_acc` / `nt_lo` / Ratio | `HO_ap` / `top3` / Words | CheXbert 5m Macro / Micro (R / P) | `AP` / `PA` 5m Macro |
|---:|---:|---|---|---|---|---|---|---|---:|---|
| `0.00` | 2.741 | `0.849 / 0.850 / 0.9346` | `0.977 / 0.128 / −0.708` | `0.472 (0.308)` | `+1.275 / +1.340 / +0.377` | `+0.308` | `7.49 / 0.510 / 0.825 / 4.26 / 1.76` | `0.000 / 0.250 / 54.4` | `0.3200 / 0.5401` (`0.571 / 0.512`) | `0.337 / 0.253` |
| `0.25` | 1.612 | `0.862 / 0.866 / 0.9285` | `0.961 / 0.109 / −0.621` | `0.561 (0.403)` | `+1.087 / +1.029 / +0.302` | `+0.318` | `5.34 / 0.494 / 0.800 / 2.73 / 1.95` | `0.000 / 0.244 / 51.0` | `0.3495 / 0.5703` (`0.634 / 0.518`) | `0.369 / 0.257` |
| `0.50` | 1.161 | `0.872 / 0.857 / 0.9232` | `0.930 / 0.063 / −0.664` | `0.561 (0.416)` | `+0.677 / +0.560 / +0.311` | `+0.305` | `3.76 / 0.453 / 0.775 / 1.94 / 1.94` | `0.000 / 0.312 / 41.6` | **`0.3501 / 0.5783`** (`0.643 / 0.526`) | `0.362 / 0.312` |
| `0.75` | 1.044 | `0.885 / 0.865 / 0.9222` | `0.880 / 0.032 / −1.008` | `0.629 (0.498)` | `+0.536 / +0.250 / +0.256` | `+0.298` | `2.63 / 0.402 / 0.806 / 1.47 / 1.78` | `0.163 / 0.344 / 31.8` | `0.3363 / 0.5538` (`0.482 / 0.651`) | `0.342 / 0.302` |
| `1.00` | 1.018 | `0.882 / 0.870 / 0.9102` | `0.781 / 0.112 / −1.878` | `0.603 (0.466)` | `+0.449 / +0.018 / +0.279` | `+0.325` | `1.71 / 0.313 / 0.831 / 1.03 / 1.65` | **`0.525`** `/ 0.375 / 23.2` | **`0.1651 / 0.2895`** (`0.196 / 0.550`) | **`0.101`** `/ 0.282` |

**Mechanistic decoupling demonstrated by the `α` sweep:**
1. **Smooth continuous regime (`α = 0.00 → 1.00`):** Logit compression (`D_lo: 7.49 → 1.71`, `nt_lo: 4.26 → 1.03`, `conf: 0.977 → 0.781`), `V_no` decline (`+1.275 → +0.449`), and `no_image` prior shift (`YES: 0.308 → 0.466`) vary smoothly across `α`, while `correct_image` balanced accuracy (`0.850 → 0.870`), random-image accuracy advantage (`+0.308 → +0.325`), and matched-pair `pairwise_accuracy` (`0.825 → 0.831`) remain intact. Calibration passes from overconfidence (`α=0`, `ECE=0.128`) through near-ideal calibration (`α=0.75`, `ECE=0.032`) to underconfidence (`α=1.0`, `ECE=0.112`) as `logp_raw` drops sharply (`−0.664 → −1.878`).
2. **Abrupt inverted-U generation cliff (`α = 0.75 → 1.00`):** While `TF_loss` drops monotonically (`2.741 → 1.018`), 91.8% of the loss drop occurs by `α = 0.50` where free-form CheXbert actually **improves** over B0 (`0.320 → 0.350` macro, `0.540 → 0.578` micro, `HO_ap = 0.000`). The final `0.143`-nat loss drop (`α = 0.50 → 1.00`) triggers conservative shortening (`41.6 → 23.2` words) and the abrupt AP header-only cliff (`HO_ap: 0.000 → 0.163 → 0.525`), crashing `AP_5m` (`0.362 → 0.101`) while `PA_5m` stays above B0 (`0.282` vs. `0.253`).

---

## 5. Optimization & Layer-Wise LoRA Magnitude Audit (`diag_d_opt_cpu.py`)

### 5.1 Gradient Clipping & Schedule Audit (1,250 Steps, `max_grad_norm = 1.0`)

| Phase (Steps) | Mean Loss | Median Grad Norm | Clipped Rate | Mean Clip Coeff. | Mean Effective LR |
|---|---:|---:|---:|---:|---:|
| Warmup (`1–62`) | 1.744 | 1.595 | 100.0% | 0.569 | `3.28 × 10⁻⁵` |
| Q1 post-warmup (`63–313`) | 1.109 | 1.109 | 85.3% | 0.894 | `8.62 × 10⁻⁵` |
| Q2 (`314–625`) | 1.025 | 1.063 | 78.2% | 0.924 | `6.75 × 10⁻⁵` |
| Q3 (`626–938`) | 0.967 | 1.098 | 87.5% | 0.908 | `3.12 × 10⁻⁵` |
| Q4 (`939–1250`) | 0.959 | 1.111 | 94.9% | 0.893 | `4.93 × 10⁻⁶` |
| **All (`1–1250`)** | **1.047** | **1.101** | **87.2%** | **0.888** | **`4.48 × 10⁻⁵`** |

**Conclusion on clipping:** Frequent clipping (87.2%) is **NOT an instability or optimization defect** — `non_finite_grad_steps = 0`, median grad norm sits steadily at `~1.06–1.11` (just above `1.0`), and the mean scaling coefficient is a mild `0.888` (`r(gnorm, loss) = +0.316`, `r(gnorm, sup_tokens) = −0.195`).

### 5.2 Exact QR-SVD Layer-Wise & Projection-Wise LoRA Magnitudes (`ΔW = (α/r) B A`, 238 Modules)

| Snapshot | Total `‖ΔW‖_F` | `gate_proj` (eff. rank) | `up_proj` (er) | `down_proj` (er) | `q_proj` (er) | `o_proj` (er) | `k_proj` (er) | `v_proj` (er) | Cosine to Next / Final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ckpt_step313` | **10.03** (71.8% of final) | 6.72 (4.0) | 5.68 (5.4) | 2.69 (5.9) | 2.32 (6.5) | 2.31 (8.3) | 1.62 (7.0) | 1.61 (4.6) | cos→625 `0.845`; →1250 `0.814` |
| `ckpt_step625` | **13.04** (93.4%) | 8.81 (3.8) | 7.34 (5.5) | 3.52 (6.5) | 2.96 (6.7) | 2.95 (9.3) | 2.11 (6.9) | 2.10 (5.0) | cos→938 `0.968` |
| `ckpt_step938` | **13.89** (99.4%) | 9.40 (3.7) | 7.80 (5.5) | 3.74 (6.6) | 3.12 (6.7) | 3.12 (9.5) | 2.23 (6.9) | 2.24 (5.1) | cos→1250 **`0.9985`** |
| `ckpt_step1250` | **13.97** (100%) | **9.46 (3.7)** | **7.85 (5.5)** | 3.76 (6.7) | 3.14 (6.7) | 3.14 (9.5) | 2.24 (6.9) | 2.26 (5.1) | — |

Depth profile across all 34 Gemma-3 LM layers at `step1250` is smooth and gently U-shaped (`L0–7`: mean `2.455`, `L8–16`: `2.317`, `L17–24`: `2.340`, `L25–33`: `2.456`). Two structural signatures stand out: (1) **71.8% of the final LoRA norm forms in Q1** (matching Q1's 89% share of Fact QA logit compression), while **cos(`step938`, `step1250`) = `0.9985`** (`Δ‖W‖ = 5.5%` of final) yet AP HO jumped `2.7% → 16.4%`, confirming hypersensitivity of greedy argmax near the `"Portable"` opening boundary; and (2) **MLP gating (`gate_proj`, low effective rank `3.7 / 16`, norm `9.46`) and `up_proj` (`7.85`) dominate** over attention projections (`2.24–3.14`), consistent with heavy language-prior/style adaptation inside MLP key-value memory. No hyperparameter is altered here without a separately approved protocol.
