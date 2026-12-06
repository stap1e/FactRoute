# FactRoute Phase 3A++ — Final Scientific Decision and Provenance Ledger

**Authoritative Execution Server:** `10.20.49.122` (`nudt`, Tasks A, B, C1, C2, D)  
**Authorized Evaluation Assist Server:** `10.20.49.124` (`ubuntu`, Task E evaluation only — user-authorized due to 8/8 external GPU occupancy on `10.20.49.122`; historical artifacts preserved untouched; outputs mirrored back to `10.20.49.122`)  
**Backbone:** MedGemma 1.5-4B-IT (`config.json` SHA-1 `e7fd455ed9ac13bd8f081a11e6ff8ff2356f0fda`, LoRA Setting A)  
**GPU Budget Ledger:**
- **Migration & cross-server compatibility (tracked separately):** **`0.1012` GPU-h** (`10.20.49.122` Card 5).
- **Task C GPU diagnostics (ceiling `2.0` GPU-h):** **`0.4717` GPU-h** (`0.1658` C1 + `0.3059` C2 on `10.20.49.122`).
- **Tasks D & E training + full validation evaluation (ceiling `11.0` GPU-h):** **`10.3378` GPU-h** (`6.4377` Task D on `10.20.49.122` + `3.9001` Task E on `10.20.49.124`).
- **Total experimental GPU cost (Tasks C + D + E):** **`10.8095` GPU-h ≤ `13.0` GPU-h ceiling**.

---

## 1. Scientific Verdict on the Five Core Questions (Section 8)

All primary inferences compare **`B1-Clean`** vs. matched **`B1-RandomDrop`** (`19,842` studies, `10,272 AP / 9,570 PA`, `1,240` executed optimizer steps, `1,241` cosine horizon, `62` warmup steps, `seed = 2026`, `n = 1,131` full validation set). Single-seed results establish **pilot/baseline causal evidence**, NOT definitive multi-seed confirmation, and MIMIC-CXR CheXbert/CheXpert labels remain **report-derived agreement**, NOT independent radiologist image truth.

| Scientific Question | Verdict (`PILOT_OBSERVED`, `seed = 2026`) | Quantitative Evidence |
|---|---|---|
| **1. Does targeted supervision cleaning eliminate premature termination?** | **YES — Completely (`0.00%`)** | AP header-only rate drops from **`8.26%` (`50/605`)** in `B1-RandomDrop` and **`15.87%` (`96/605`)** in `B1-Raw` to **`0.00%` (`0/605`)** in `B1-Clean` (`Clean − RDrop = −8.26 pp`, patient-clustered 95% CI **`[−12.34, −4.62 pp]`**). Canonical AP post-header `P(<end_of_turn>)` collapses from **`0.9848` (`+4.74` nats, `100%` top-1)** in `B1-RandomDrop` to **`0.0011` (`−6.43` nats, `0%` top-1)** in `B1-Clean` (**`−11.17`-nat causal swing**). |
| **2. Does it improve report agreement beyond random removal?** | **YES — Statistically grounded on Micro F1, AP Macro/Micro F1, and 14-All Macro/Micro F1** | **`B1-Clean` vs. `B1-RandomDrop`:** Overall 5-main Micro F1 **`0.5127` vs. `0.4679`** (**`+0.0448`**, CI `[+0.0153, +0.0743]`); Overall 5-main Macro F1 **`0.3119` vs. `0.2850`** (`+0.0269`, CI `[−0.0000, +0.0531]`); **AP 5-main Macro F1 `0.2920` vs. `0.2581`** (**`+0.0340`**, CI `[+0.0012, +0.0653]`); **AP 5-main Micro F1 `0.4989` vs. `0.4489`** (**`+0.0500`**, CI `[+0.0138, +0.0881]`); 14-all Macro **`+0.0233`** (`[+0.0061, +0.0406]`) & Micro **`+0.0465`** (`[+0.0254, +0.0671]`). PA 5-main Macro F1 is tied (`0.3551` vs. `0.3551`, both exceeding `B0` `0.3228`). Secondary vs. `B1-Raw`: **`+0.0624` Macro / `+0.0883` Micro**. |
| **3. Does it preserve visual discrimination?** | **YES — Preserved overall (with selective `pneumothorax` SFT drop intact)** | Pooled mean AUROC across 10 observations: `B0 = 0.7964`, `B1-Raw = 0.7879`, **`B1-Clean = 0.7929`**, `B1-RandomDrop = 0.7953`. Matched-pair pairwise visual ranking (`323` pairs): **`B1-Clean = 0.8421`** (dyadic `[0.800, 0.884]`, pigeonhole `[0.764, 0.904]`) vs. `B1-RandomDrop = 0.8266` (`Δ = +0.0155`, spans zero) and `B0 = 0.8204`. `B1-Clean` lifts `cardiomegaly` AUROC (`0.8597` vs. `RDrop 0.8366`, CI `[+0.005, +0.043]`), while `pneumothorax` AUROC drop vs. `B0` (`−0.080`, CI `[−0.166, −0.007]`) and `~5×` affine logit compression (`median a = 0.197`, `R²_oof = 0.884`) persist unchanged. |
| **4. Does it reduce stock-report concentration?** | **NO (marginal only; distinct mechanism)** | Top-3 exact share shifts only from `36.25%` (`B1-Raw`) / `35.28%` (`B1-RandomDrop`) to **`33.95%`** (`B1-Clean`; Jaccard-0.80 top-3 `42.35% / 38.90% → 37.40%`), remaining well above `B0` (`21.49%` exact) and reference (`2.65%`). Mean length rises modestly (`27.9 / 32.1 → 33.5` words vs. `B0 57.0`), leaving `−14.1 pp` 5-main micro recall gap vs. `B0` (`0.4435` vs. `0.5847`, at `+10.7 pp` higher precision `0.6074` vs. `0.5006`). |
| **5. Does it improve textual-context robustness?** | **NO — Conflict-prefix override persists unabated** | On the strictly patient-disjoint 2×2 panel (`7882b569…`, `52` pairs / `74` pair patients), `B1-Clean` still follows conflicting text **`86.54%`** (follows image `13.46%`, dyadic CI `[6.3%, 20.6%]`) vs. `B1-RandomDrop` **`90.38%`** (`Δ = +3.85 pp`, dyadic CI `[−0.7, +8.4 pp]`), `B1-Raw` `89.42%`, and `B0` `91.35%`. Text dominates image `7.5×` (`+2.82` vs. `+0.37` nats), `I+_C-` continuation recovery is **`0 / 24 (0.0%)`**, `I-_C+` full-text false positives are **`24 / 24 (100.0%)`**, and natural self-erroneous opening recovery is **`0 / 30 (0.0%)`**. |

### Additional Confirmed Finding from Task C1 (Objective #1)
- Forced-continuation (`min_new_tokens=30`, diagnostic only) recovered content on the 96 `B1-Raw` AP header-only failures (`3944f1cc…`) is **strongly image-dependent**, NOT a token-budget artifact: `correct_image` achieves `0.3898 / 0.5852` 5-main Macro/Micro F1 (`96/96` unique) vs. `no_image` `0.0000 / 0.0000` (`1/96` boilerplate; `ΔMacro = +0.3898 [+0.305, +0.479]`), `fixed_random_image` `0.1210 / 0.2138` (`ΔMacro = +0.2687 [+0.164, +0.378]`), and `matched_opposite_image` `0.1313 / 0.2308` (`ΔMacro = +0.2485 [+0.121, +0.376]`, `6.3×` target positive flip: `36.5%` vs. `5.8%`, `Δ = +30.8 pp [+17.0, +44.0 pp]`).

---

## 2. Preserved Hypothesis Registry (H0–H6 Unchanged; H7–H10 Updated)

- **Original Hypotheses H0–H6 & Preregistration (`docs/phase3a_preregistration.md`):** Preserved completely unaltered (none fabricated or overwritten; `experiments/RESULTS.md` untouched). **H3 gates selective supervision routing and H4 ONLY** — H3 does NOT gate ordinary Fact QA (`B2`), context-conditioned Fact QA (`B2-Ctx` / H10), or counterfactual ranking arms. **M4 and adaptive routing remain deferred.**
- **H7 (Local Supervision Amplification):** **Supported in single-seed causal intervention (`PILOT_OBSERVED`).** Targeted removal of the `158` confirmed header-only/empty targets (`0.79%` global, `98.2%` local `P_data(EOT | header)`) completely eliminates AP premature termination (`0/605` vs. `50/605` `B1-RandomDrop`, `−11.17`-nat post-header EOT swing) and significantly improves AP & overall Micro/14-all CheXbert F1. Requires multi-seed replication (`1024`, `42`) before claiming full confirmation.
- **H8 (Semantic Discrimination Preservation Despite Logit-Scale Changes):** **Supported across all three SFT arms (`PILOT_OBSERVED`).** `B1-Clean`, `B1-RandomDrop`, and `B1-Raw` all show `~5×` affine logit compression (`a ≈ 0.20`, `R²_oof = 0.88–0.91`), intact overall visual ranking (`AUROC 0.788–0.795`, matched-pair `0.827–0.842`), and persistent selective `pneumothorax` AUROC degradation vs. `B0` (`−0.080`).
- **H9 (Textual Override of Visual Evidence):** **Supported with crucial nuance (`PILOT_OBSERVED`).** Severe textual-context override (`86.5%–91.4%` text-following in 2×2 conflict Fact QA; `0%–4%` continuation recovery on `I+_C-`) is already native to pretrained `B0` and **persists unabated after clean report SFT (`B1-Clean`)**, while SFT further compresses log-odds `3.3×–4.7×`, adds a negative `Img × Txt` interaction (`−0.40` nats), and drives self-generated erroneous opening recovery to `0/30` (`0%`).
- **H10 (Evidence-Grounded Expression via Context-Aware Supervision):** **`NOT_RUN` — Strongly Motivated Next Stage B Hypothesis.** Because `B1-Clean` recovers report generation (`0%` HO, `0.5127` 5-main Micro F1, exceeding `B0` on PA) while conflict-prefix vulnerability (`86.5%` text override, `0%` continuation recovery) persists completely unchanged, **the exact Section 8 criterion is triggered**: recommend a future controlled Stage B comparison between **ordinary Fact QA (`B2`)** and **context-conditioned Fact QA (`B2-Ctx`, H10)** on top of the validated `B1-Clean` baseline.

---

## 3. Complete Provenance, Command, Exit-Code & GPU-Hour Ledger

| Stage / Task | Host / GPU | Git Rev | Key Input / Output Hashes | Command / Script | Wall Time | GPU-h | Peak VRAM | Exit |
|---|---|---|---|---|---:|---:|---:|---:|
| **Task A** Preflight & `prepare_mimic.py` + `audit_122_readiness.py` | `10.20.49.122` / CPU | `b1e904a` | `train.jsonl` `5c724206…`, `val.jsonl` `d411a721…`, MedGemma `e7fd455e…`, `23,361` imgs (`0` miss) | `prepare_mimic.py` + `audit_122_readiness.py` | `~520 s` (incl. 51.5 GB rsync) | `0.0000` | — | `0` |
| **Task B** Pytest CPU (`250p/1s`) + Tokenizer (`1p`) + GPU (`3p`) | `10.20.49.122` / Card 5 | `b1e904a` | Clean detached worktree | `pytest` (CPU / `real_tokenizer` / `gpu`) | `219 s` (`79 s` GPU) | `0.0219` *(sep.)* | — | `0` |
| **Task B** Cross-server B0/B1-Raw compat (16 studies + ULP check) | `10.20.49.122` / Card 5 | `b1e904a` | `val_sheet` `ba794c35…`, `B1-Raw` `09b5e9e4…` | `verify_122_compat.py` + follow-up | `285.3 s` | `0.0793` *(sep.)* | `9.62 GB` | `0` |
| **Task C1** Forced-cont × 4 image interventions (`n = 96` / `52`) | `10.20.49.122` / Card 5 | `b1e904a` | Panel `3944f1cc…`, `B1-Raw` `09b5e9e4…` | `diag_pp_d1_forced_cont_gpu.py` | `597.0 s` | **`0.1658`** | `8.59 GB` | `0` |
| **Task C2** Indep. 2×2 Image×Context (`B0` vs. `B1-Raw`) | `10.20.49.122` / Card 6 | `b1e904a` | Panel `7882b569…` (`52` pairs, `94` pts) | `diag_pp_d2_2x2_context_gpu.py --ckpts b0,b1raw` | `1,101.4 s` | **`0.3059`** | `8.65 GB` | `0` |
| **Task D (Audit)** Pre-training audit & protocol lock commit | `10.20.49.122` / CPU | `88aaf65` | Clean `7db744ff…`, RDrop `35310080…` | `audit_task_d_protocol.py` + `git commit` | `13.4 s` | `0.0000` | — | `0` |
| **Task D (Train)** `B1-Clean` (`1,240` steps, 1 epoch, `seed=2026`) | `10.20.49.122` / Card 5 | `88aaf65` | `ckpt_final` SHA-256 `85884a14dc15f0b2…` | `scripts/train.py -c configs/pilot/b1_clean_pilot20k.yaml --studies-file …` | `11,507.3 s` | **`3.1965`** | `10.46 GB` | `0` |
| **Task D (Train)** `B1-RandomDrop` (`1,240` steps, 1 epoch) | `10.20.49.122` / Card 6 | `88aaf65` | `ckpt_final` SHA-256 `0ced39d8047a55a8…` | `scripts/train.py -c configs/pilot/b1_randomdrop_pilot20k.yaml --studies-file …` | `11,668.3 s` | **`3.2412`** | `10.46 GB` | `0` |
| **Task E (Eval)** `B1-Clean` full `1,131`-study val monitor | `10.20.49.124` / Card 0 *(auth.)* | `2bc848d` | Sheet `ba794c35…`, adapter `85884a14…` | `scripts/phase3a_monitor.py run --label b1_clean_final` | `6,433 s` | **`1.7869`** | `9.88 GB` | `0` |
| **Task E (Eval)** `B1-RandomDrop` full `1,131`-study val monitor | `10.20.49.124` / Card 1 *(auth.)* | `2bc848d` | Sheet `ba794c35…`, adapter `0ced39d8…` | `scripts/phase3a_monitor.py run --label b1_randomdrop_final` | `6,451 s` | **`1.7919`** | `9.88 GB` | `0` |
| **Task E (Probe)** 4-model canonical AP/PA post-header EOT | `10.20.49.124` / Card 0 *(auth.)* | `2bc848d` | `n = 60` stratified studies, all 4 models | `eval_task_e_eot_probe_gpu.py` | `214.4 s` | **`0.0596`** | `8.34 GB` | `0` |
| **Task E (2×2)** Indep. 2×2 Context (`B1-Clean` vs. `B1-RandomDrop`) | `10.20.49.124` / Card 1 *(auth.)* | `2bc848d` | Panel `7882b569…`, adapters `85884a14…`/`0ced39d8…` | `diag_pp_d2_2x2_context_gpu.py --ckpts b1clean,b1rdrop` | `942.0 s` | **`0.2617`** | `8.65 GB` | `0` |
| **Task E (Stats)** Full 4-way CPU analysis (`B = 2,000` boot + dyadic) | `10.20.49.124` / CPU | `2bc848d` | `task_e_fourway_analysis.json` | `analyze_task_e_fourway.py` | `209.1 s` | `0.0000` | — | `0` |
| **TOTALS** | | | | **Migration/Compat (sep.): `0.1012` \| Task C: `0.4717 / 2.0` \| Tasks D+E: `10.3378 / 11.0`** | | **`10.8095 / 13.0` exp.** | | **All `0`** |

### Recorded Deviations & Hard-Stop Compliance
1. **CUDA runtime difference on `10.20.49.122`:** Retained native `torch 2.6.0+cu124` (driver `550.135`, max CUDA `12.4`) while aligning `transformers 5.8.0`, `peft 0.19.1`, `accelerate 1.13.0`, `pytest 9.1.1`; quantified exact ±1 ULP `bf16` cross-server bounds in `docs/server_migration_and_sync_report.md`.
2. **User-authorized Task E evaluation assist on `10.20.49.124`:** After Task D finished on `10.20.49.122`, all 8 GPUs on `10.20.49.122` were occupied by external users; with explicit user approval, Task E evaluation ran on `10.20.49.124` idle Cards `0` and `1` using SHA-256-verified adapters pulled from `122`, preserving all historical `124` artifacts and mirroring all Task E outputs back to `122`.
3. **Hard-stop compliance:** Zero additional random seeds, zero `B2–B7` or counterfactual or context-conditioned training, zero M4/routing code, zero full-dataset training, zero test-split model evaluation, zero restricted dataset downloads, zero `git push`, zero edits to `experiments/RESULTS.md` or `docs/phase3a_preregistration.md`, and zero interference with external GPU jobs.

---

## 4. Recommended Next Phase (Awaiting Separate Approval)

1. **Multi-Seed Replication of `B1-Clean` (`seeds 1024, 42`):** Establish 3-seed variance bounds for the canonical clean SFT baseline before treating H7 or `B1-Clean` as definitive (`~9.9` GPU-h for 2 additional seeds train + full-val eval).
2. **Controlled Stage B Comparison (`B2` vs. `B2-Ctx` [H10]):** Because `B1-Clean` recovers report generation (`0%` HO, `0.5127` 5-main micro F1) while textual-context override persists (`86.5%` conflict text-following, `0%` self-error continuation recovery), directly compare:
   - Validated **`B1-Clean`** and compute-matched **`B1-Clean-Extended`**;
   - **`B2` (Ordinary Fact QA):** `B1-Clean` + balanced `(Image, Question) → Fact State`;
   - **`B2-Ctx` (Context-Conditioned Fact QA — H10):** `B1-Clean` + balanced `(Image, Report Context, Question) → Image-supported Fact State` spanning neutral, consistent, conflicting, and self-generated training-split contexts;
   - **`CF-Matched-QA`** (and counterfactual ranking arms only if visual-selectivity gaps justify them).
3. **Independent Evaluation Ground Truth:** Obtain authorized PhysioNet **VinDr-CXR** test access (`3,000` PA consensus studies, evaluated strictly against MIMIC-CXR PA-only `n = 526`) plus a 100+100 human report-parser audit to separate independent visual accuracy from MIMIC report-derived agreement.
