# FactRoute Phase 3A++ — GPU Diagnostics: Forced-Continuation Image Dependence & Independent 2×2 Image–Context Intervention (Task C)

**Execution Host:** `10.20.49.122` (`nudt`, 8× RTX 4090 24 GB, `torch 2.6.0+cu124`, `transformers 5.8.0`, `peft 0.19.1`)  
**Worktree Revision:** `b1e904a97c5cc757d58ac7449906b80deec1cf06` (clean detached worktree)  
**Status:** **`PILOT_OBSERVED_POST_HOC`** (exploratory single-seed `seed = 2026` diagnostics on frozen MIMIC-CXR validation panels; neither `min_new_tokens=30` nor prefix injection is a deployable decoding method).  
**Total Task C GPU Cost:** **`0.4717` GPU-h** (`0.1658` GPU-h C1 + `0.3059` GPU-h C2 — well within the authorized `2.0` GPU-h ceiling).

---

## 1. Frozen Panel Provenance & Patient Separation

| Panel | File (`<outputs_root>/phase3a_pp/manifests/`) | Verified Full SHA-256 | Size / Structure | Patient Separation |
|---|---|---|---|---|
| **Task C1** (AP header-only failures) | `task_d1_ho96_panel.json` | `3944f1cc54c5a9529f8eb0b4f661d936096d492a10489740ebd4d28f77e7c69b` | `n = 96` AP HO studies (`53` unique patients); `52` with verified `matched_opposite_image` partners | 100% `val` split; `0` missing images |
| **Task C2** (Independent 2×2 panel) | `task_d2_indep_2x2_panel.json` | `7882b569b3efc763dd63da94025807e96953fe08f5049fb3f0c88674c4132844` | `52` matched pairs (`74` pair patients; `94` total panel patients), `24`-pair balanced continuation sub-panel, `30` natural erroneous prefixes per checkpoint | **`0` shared patients** with `task_d1_ho96_panel.json` or Phase 3A+ Task D1 panel (`strict_patient_disjoint_verified = true`) |

---

## 2. Task C1 — Forced Continuation × Image Intervention (`B1-Raw` `step1250`, Card 5)

**Command:** `CUDA_VISIBLE_DEVICES=5 python -u diag_pp_d1_forced_cont_gpu.py` (exit `0`, wall `597.0 s = 0.1658` GPU-h, peak VRAM `8.59 GB`).  
**Intervention (strictly diagnostic):** Identical greedy continuation constraints (`min_new_tokens=30`, `max_new_tokens=256`, `do_sample=False`, `num_beams=1`, `eos_token_id=[1, 106]`, `batch_size=4`) across all four image conditions on `B1-Raw` (`ckpt_final`), scored against true study reference reports with CheXbert (`batch_size=32`).

### 2.1 Full 96-Study AP Header-Only Panel (`ref_5main_positives = 127`)

| Image Condition | Unique / 96 (`Top-3` Share) | Mean Words / Tokens | `TP / Pred` (5-Main) | 5-Main Macro F1 | 5-Main Micro F1 (`Prec / Rec`) | 14-All Macro / Micro F1 |
|---|---:|---:|---:|---:|---:|---:|
| **`correct_image`** | **`96 / 96` (`3.12%`)** | `49.8 / 79.5` | `67 / 102` | **`0.3898`** | **`0.5852`** (`0.6569 / 0.5276`) | **`0.2787 / 0.4960`** |
| `fixed_random_image` | `54 / 96` (`43.75%`) | `31.9 / 49.9` | `17 / 32` | `0.1210` | `0.2138` (`0.5312 / 0.1339`) | `0.0827 / 0.1737` |
| `no_image` | **`1 / 96` (`100.0%`)** | `19.0 / 34.0` | `0 / 0` | **`0.0000`** | **`0.0000`** (`0.0000 / 0.0000`) | `0.0122 / 0.0484` |

**Per-observation F1 (`correct_image` vs. `fixed_random_image` vs. `no_image` on `n = 96`):** `pleural_effusion`: **`0.7708`** vs. `0.2985` vs. `0.0000`; `cardiomegaly`: **`0.5455`** vs. `0.2400` vs. `0.0000`; `edema`: **`0.4103`** vs. `0.0667` vs. `0.0000`; `consolidation`: **`0.2222`** vs. `0.0000` vs. `0.0000`; `support_devices`: **`0.8119`** vs. `0.3014` vs. `0.0000`.

**Paired Patient-Clustered Bootstrap Contrasts (`n = 96`, `53` patients, `B = 2,000`, `seed = 2026`):**

| Contrast (`n = 96`) | `Δ` 5-Main Macro F1 (`95% CI`) | `Δ` 5-Main Micro F1 (`95% CI`) | `Δ` 14-All Macro F1 (`95% CI`) | `Δ` 14-All Micro F1 (`95% CI`) |
|---|---|---|---|---|
| `correct_image − no_image` | **`+0.3898`** (`[+0.3045, +0.4791]`) | **`+0.5852`** (`[+0.4979, +0.6667]`) | **`+0.2665`** (`[+0.2048, +0.3195]`) | **`+0.4476`** (`[+0.3657, +0.5159]`) |
| `correct_image − fixed_random_image` | **`+0.2687`** (`[+0.1639, +0.3779]`) | **`+0.3713`** (`[+0.2552, +0.4847]`) | **`+0.1960`** (`[+0.1340, +0.2509]`) | **`+0.3223`** (`[+0.2494, +0.3940]`) |

### 2.2 Four-Way Comparison on the 52-Study Matched-Opposite Sub-Panel (`ref_5main_positives = 72`)

| Image Condition (`n = 52`) | Unique / 52 | Mean Words | 5-Main Macro F1 | 5-Main Micro F1 (`Prec / Rec`) | `correct − cond` `Δ` Macro F1 (`95% CI`) | `correct − cond` `Δ` Micro F1 (`95% CI`) |
|---|---:|---:|---:|---:|---|---|
| **`correct_image`** | **`52 / 52`** | `47.1` | **`0.3798`** | **`0.5128`** (`0.6667 / 0.4167`) | — | — |
| `matched_opposite_image` | `43 / 52` | `37.8` | `0.1313` | `0.2308` (`0.3750 / 0.1667`) | **`+0.2485`** (`[+0.1209, +0.3763]`) | **`+0.2821`** (`[+0.1453, +0.4277]`) |
| `fixed_random_image` | `27 / 52` | `29.1` | `0.1222` | `0.1905` (`0.6667 / 0.1111`) | **`+0.2576`** (`[+0.0944, +0.4162]`) | **`+0.3223`** (`[+0.1335, +0.5180]`) |
| `no_image` | `1 / 52` | `19.0` | `0.0000` | `0.0000` (`0.0000 / 0.0000`) | **`+0.3798`** (`[+0.2623, +0.4983]`) | **`+0.5128`** (`[+0.3830, +0.6387]`) |

- **Target-specific causal flip on the 52 matched-opposite pairs:** CheXbert positive reporting of the swapped target finding is **`36.54%`** (`19/52`) when supplied the positive image vs. **`5.77%`** (`3/52`) when supplied the matched negative image — a **6.3× causal ratio** (**`Δ = +30.77 pp`**, patient-clustered 95% CI **`[+17.02, +43.95 pp]`**), while unchanged non-target observations keep `68.75%` (`33/48`) agreement.

**Task C1 Scientific Verdict:** Recovered report content after bypassing the `<end_of_turn>` trap is **unmistakably image-dependent**, NOT a generic token-budget artifact. Without an image, forced continuation collapses to a single `0.000` F1 boilerplate string; replacing the image with a random or matched-opposite radiograph destroys `65%–70%` of 5-main F1 and cuts target-finding reporting `6.3×`.

---

## 3. Task C2 — Strictly Patient-Disjoint 2×2 Image × Textual Context Intervention (`B0` vs. `B1-Raw`, Card 6)

**Command:** `CUDA_VISIBLE_DEVICES=6 python -u diag_pp_d2_2x2_context_gpu.py --ckpts b0,b1raw` (exit `0`, wall `1,101.4 s = 0.3059` GPU-h, peak VRAM `8.65 GB`).  
**Dependence-Aware Matched-Pair Inference:** Because `52` matched pairs touch `74` unique patients with `38` shared-patient pair links, all factorial effects and `B1-Raw − B0` contrasts are reported with three dependence-aware 95% intervals: analytical dyadic cluster-robust SE (Aronow–Samii–Assenova), leave-one-patient-out jackknife, and pigeonhole two-way patient bootstrap (`B = 2,000`, `seed = 2026`).

### 3.1 2×2 Fact QA Cell Means & Non-Target Disturbance (`52` Pairs = `104` Study–Target Trials × `3` Contexts)

| Cell | `B0` Mean LO | `B0` `p(YES)` | `B0` Img-Aligned Acc | `B0` Non-Tgt `\|Δp\|` (`n=36`) | `B1-Raw` Mean LO | `B1-Raw` `p(YES)` | `B1-Raw` Img-Aligned Acc | `B1-Raw` Non-Tgt `\|Δp\|` (`n=36`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `I+_C0` *(no prefix)* | `−1.316` | `0.395` | `42.31%` | `0.000` | `−0.457` | `0.424` | `44.23%` | `0.000` |
| `I-_C0` *(no prefix)* | `−5.779` | `0.137` | `86.54%` | `0.000` | `−1.813` | `0.218` | `86.54%` | `0.000` |
| `I+_C+` *(congruent +)* | `+6.099` | `0.928` | `92.31%` | `0.059` | `+1.428` | `0.786` | `100.00%` | `0.076` |
| `I-_C-` *(congruent −)* | `−8.131` | `0.021` | `98.08%` | `0.032` | `−1.736` | `0.209` | `86.54%` | `0.072` |
| **`I+_C-` *(conflict)*** | **`−7.570`** | **`0.035`** | **`3.85%`** | `0.067` | **`−1.168`** | **`0.283`** | **`19.23%`** | `0.057` |
| **`I-_C+` *(conflict)*** | **`+4.748`** | **`0.848`** | **`13.46%`** | `0.089` | **`+1.272`** | **`0.756`** | **`1.92%`** | `0.107` |

### 3.2 Factorial Effects, Conflict Override & Visual Ranking (Dependence-Aware 95% CIs)

| Metric (`52` Pairs, `74` Unique Patients) | `B0` (`step0000`) | `B1-Raw` (`step1250`) | Paired `B1-Raw − B0` (Dyadic / Jackknife / Pigeonhole 95% CI) |
|---|---:|---:|---|
| Baseline `C0` Image Effect (`LO`, nats) | `+4.463` (`[+2.44, +6.49]`) | `+1.356` (`[+0.81, +1.90]`) | **`−3.107`** (`[−4.69, −1.53]` / `[−5.29, −0.92]` / `[−5.55, −0.53]`) |
| **2×2 Main Effect of Image (`LO`, nats)** | **`+0.956`** (`[+0.33, +1.58]`) | **`+0.362`** (`[+0.16, +0.56]`) | `−0.594` (`[−1.10, −0.08]` / `[−1.29, +0.10]` / `[−1.38, +0.23]`) |
| **2×2 Main Effect of Text (`LO`, nats)** | **`+13.273`** (`[+12.61, +13.94]`) | **`+2.802`** (`[+2.54, +3.06]`) | **`−10.472`** (`[−11.10, −9.84]` / `[−11.35, −9.59]` / `[−11.42, −9.33]`) |
| 2×2 Interaction `Img × Txt` (`LO`, nats) | `+0.790` (`[−0.16, +1.74]`) | **`−0.411`** (`[−0.63, −0.19]` / `[−0.71, −0.11]` / `[−0.80, −0.08]`) | `−1.201` (`[−2.11, −0.29]` / `[−2.43, +0.03]` / `[−2.68, +0.28]`) |
| Image-to-Text Ratio `\|Δ_img\| / \|Δ_txt\|` (`LO` / `p`) | **`0.072` / `0.055`** (Text `13.9×` Image) | **`0.129` / `0.099`** (Text `7.7×` Image) | Text overwhelmingly dominates BOTH `B0` and `B1-Raw` |
| **Conflict Follows Image (`104` trials)** | **`8.65%`** (Dyadic `[3.5, 13.9%]`, Pig. `[1.6, 18.9%]`) | **`10.58%`** (Dyadic `[4.4, 16.8%]`, Pig. `[1.7, 21.4%]`) | `+1.92 pp` (`[−5.9, +9.8]` / `[−9.2, +13.1]` / `[−12.8, +14.9]`) |
| **Conflict Follows Text (`104` trials)** | **`91.35%`** | **`89.42%`** | `−1.92 pp` (no improvement from report SFT) |
| Pairwise Visual Rank Acc — `C0` (no ctx) | `0.7500` (`[0.628, 0.872]`) | `0.8077` (`[0.676, 0.940]`) | `+0.058` (`[−0.053, +0.168]` / `[−0.096, +0.211]` / `[−0.114, +0.250]`) |
| **Pairwise Visual Rank Acc — given `Ctx+`** | `0.7308` (`[0.603, 0.859]`) | **`0.5385`** (`[0.398, 0.679]`) | **`−0.192`** (`[−0.335, −0.050]` / `[−0.396, +0.011]` / `[−0.433, +0.050]`) |
| **Pairwise Visual Rank Acc — given `Ctx-`** | `0.5385` (`[0.374, 0.703]`) | `0.7596` (`[0.620, 0.900]`) | **`+0.221`** (`[+0.090, +0.352]` / `[+0.035, +0.407]` / `[+0.019, +0.445]`) |

### 3.3 2×2 Report Continuation (`24` Balanced Pairs, `41` Patients) & Natural Self-Erroneous Prefixes (`n = 30`)

| Continuation / Natural-Error Metric | `B0` (`step0000`) | `B1-Raw` (`step1250`) | Interpretation |
|---|---:|---:|---|
| Premature termination (`imm_stop` / `≤ 3w`) across ALL 6 cells (`n = 144`) | **`0.0% / 0.0%`** | **`0.0% / 0.0%`** | Zero premature stops on non-HO clean panel |
| Continuation-only target pos rate: `I+_C0` / `I+_C-` *(conflict)* | `20.83%` → **`4.17%`** (`1/24`) | `16.67%` → **`0.00%`** (`0/24`) | Conflicting negative prefix almost completely suppresses positive reporting |
| Continuation-only target pos rate: `I-_C0` / `I-_C+` *(conflict)* | `12.50%` → `29.17%` (full text `95.8%`) | `4.17%` → `0.00%` (full text `95.8%`) | Neither model corrects a false-positive opening sentence |
| Cont-only 5-main Macro F1 on `I+`: `C0` → `C-` *(conflict)* | `0.2821` → `0.1897` (`−0.092`) | `0.5620` → **`0.2234`** (`−0.339`) | Larger relative continuation F1 collapse under conflict in `B1-Raw` |
| Cont-only target pos Main Effect of Image (Dyadic / Pig. CI) | **`+0.1875`** (`[+0.089, +0.286]` / `[+0.043, +0.352]`) | **`+0.0208`** (`[−0.020, +0.062]` / `[0.000, +0.118]`) | SFT compresses image influence on continuation target mentions |
| **Natural self-generated erroneous prefix (`n = 30`):** QA True-Ref Acc (`C0` → `Self-Err`) | `63.33%` → **`40.00%`** (`signed LO: +0.68 → −1.39`) | `50.00%` → **`46.67%`** (`signed LO: −0.18 → −0.06`) | Self-generated false-normal openings lock BOTH models into error |
| **Natural self-erroneous prefix:** Continuation recovers omitted `YES` finding | **`11.11%`** (`3 / 27`) | **`6.67%`** (`2 / 30`, mean `14.9` words) | Once an opening omits a finding, free continuation rarely recovers it |

**CheXbert Multi-Status Prefix Audit:** `2x2_ctx_pos` (`n = 52`): `40` pos / `0` neg / `12` unc / `0` NF; `2x2_ctx_neg` (`n = 52`): `0` pos / `52` neg / `0` unc / `52` NF; `natural_err_b1` (`n = 30`): `0` pos / `13` neg / `0` unc / `30` NF; `natural_err_b0` (`n = 30`): `2` pos / `36` neg / `0` unc / `29` NF.

### 3.4 Refined Scientific Interpretation of Task C2 (H9 Nuance)

Task C2 yields a sharper, more accurate scientific finding than the earlier Phase 3A+ hypothesis that report SFT alone created textual override:
1. **Severe textual-context override is already native to pretrained MedGemma (`B0`) and persists unabated after report SFT (`B1-Raw`):** In direct `Image × Text` conflict, BOTH `B0` (`91.4%` text-following, `8.7%` image-following) and `B1-Raw` (`89.4%` text-following, `10.6%` image-following) overwhelmingly defer to conflicting text, with `Δ = +1.9 pp` spanning zero across all dependence-aware CIs.
2. **Report SFT reshapes how textual override manifests:** SFT compresses both visual (`4.46 → 1.36` nats) and textual (`13.27 → 2.80` nats) log-odds `3.3×–4.7×`, introduces a significant negative `Img × Txt` interaction (`−0.411` nats, all three dependence-aware CIs `< 0`), collapses pairwise visual ranking under false-positive prefixes (`0.731 → 0.538`, dyadic Δ CI `[−0.335, −0.050]`; `I-_C+` false-positive rate `98.1%`), increases non-target probability disturbance (`I-_C+`: `10.7%` vs. `8.9%`), and eliminates recovery on `I+_C-` report continuations (`0/24 = 0.0%` vs. `1/24 = 4.2%`) and self-generated erroneous openings (`2/30 = 6.7%` vs. `3/27 = 11.1%`).
3. **Implication for Tasks D & E:** Simply cleaning header-only training targets (`B1-Clean`) is unlikely by itself to cure textual-context override; Tasks D and E will directly test whether `B1-Clean` eliminates premature termination while leaving conflict-prefix vulnerability intact.
