# FactRoute Phase 3A++ — Final Scientific Decision and Provenance Ledger

**Base Remote Revision:** `e00103fc9ecbe3a6abbc25e97622c27eae87e411` (`<repo_root>` on `10.20.49.124`, clean tree; `origin/main` untouched at `790965f`; nothing pushed).
**GPU Consumed in Phase 3A++:** **`0.000` GPU-hours** (Tasks A, B, C, Task D panel/leakage prep, and Task E manifest/readiness checks ran cleanly on remote CPU; Task D GPU diagnostics [`~0.87` GPU-h `≤ 2.0` GPU-h ceiling] are **`BLOCKED`** because all 8 host GPUs were occupied by external user `lyj` training processes throughout this session; Task E training [`~10.17` GPU-h] is **`PENDING_APPROVAL`** / **`NOT_RUN`**).

---

## 1. Executive Synthesis: What Phase 3A++ Established

1. **Tightened Evidence & Audit Boundaries (Task A, `REMOTE_VERIFIED`):**
   - Verified all 14-all and 5-main CheXbert denominators (`n = 1,131`, `5,655` / `15,834` cells), all 28 cache keys (1 preprocessing config, 1 library bundle), and exact scopes of the 16-study B0/step-0 and 12-study LoRA `α=0/1` equivalence checks.
   - Replaced overly broad Phase 3A+ phrases ("zero implementation defects", "visual ranking did not degrade") with exact check scopes and explicit TOST equivalence margins.
   - Exposed `3.09×–4.71×` outcome-conditioned oversampling of `ap_ho_fail` in Phase 3A+ diagnostic panels: IPW-reweighting Phase 3A+ Task D1 to true validation stratum shares shows that `ref_prefix_noleak` is **not** a uniform global win (`0.2733` IPW vs. B1 `free` `0.3123`, because PA headers suppress PA recall `0.347 → 0.123`), whereas **`conflict_prefix` collapse is even sharper under IPW (`B1 0.0270` vs. `B0 0.2013`)**!
2. **Local Conditional Supervision Explains the Header Trap Precisely (Task B / H7, `REMOTE_VERIFIED`):**
   - Although header-only targets are only `0.79%` of the 20k training set (`158 / 20,000`), **local conditional supervision** on `"Portable AP … is submitted."` is **`P_data(EOT | header) = 110 / 112 = 98.21%`** (`850 / 858 = 99.07%` in full 145k train!), compared to **`0 / 735 = 0.00%`** (`0 / 5,555` in full train) on `"PA and lateral … provided."` — matching B1's learned post-header `P_model(EOT) = 95.4–98.6%` vs. `0.3–1.3%`!
   - Furthermore, AP header-only training targets are massively enriched for acute ICU pathology (`enlarged_cardiomediastinum` **26.8×**, `consolidation` **5.8×**, `support_devices` **2.3×**, `pneumothorax` **2.1×**, `lung_opacity` **2.0×**, `edema` **1.9×**, `no_finding` `0.8%` vs. `30.5%`), steering sick AP validation scans into the `"…is submitted."` prefix. Causal verification requires Task E (`B1-Clean` vs. `B1-RandomDrop`).
3. **89.0% of Log-Odds Shift Is Affine Scale + Prior Shift, Alongside Specific View-Confounded Degradation (Task C / H8, `PILOT_OBSERVED`, post hoc):**
   - 5-fold patient-grouped cross-fitted `s_B1 = a_k s_B0 + b_k + resid_k` explains **`R²_oof = 0.8895`** of B1's `YES`-vs.-`NO` log-odds (`a ≈ 0.213`), reproducing `98%` of B1's NLL and confidence change and `71%` of its pooled AUROC dip (`0.9193 → 0.9116` affine vs. `0.9085` B1 raw; pooled `ΔAUROC = −0.0108 [−0.0209, −0.0009]`, statistically negative!).
   - Tight TOST visual-ranking preservation (`≤ 0.022–0.041`) holds on `edema`, `pleural_effusion`, `consolidation`, and `cardiomegaly` (`R²_oof = 0.795–0.864`), while matched-pair `pairwise_accuracy` (`+0.0155`) carries a pigeonhole TOST margin of `±0.067` (cannot rule out `−4.5 pp`).
   - **`pneumothorax` (`ΔAUROC = −0.0881 [−0.193, −0.005]`, `R²_oof = 0.559`)** combines an AP discrimination drop (`0.717 → 0.653`; PA stayed `0.736 → 0.749`) with a **`+0.433`-nat AP-vs.-PA residual shift** (`corr(resid, AP) = +0.272`). **`support_devices` (`−0.0968 [−0.258, +0.075]`)** remains intact on PA (`0.932 → 0.909`) while AP was already near chance in B0 (`0.516 → 0.365` on `7` AP negatives).
4. **Multi-Channel Leakage Audit & Staged Independent Contextual Diagnostics (Task D / H9):**
   - Audited Phase 3A+'s `ref_prefix_noleak` beyond CheXbert positives and found **`99.0%` explicit view/projection words (`AP/PA/portable/lateral`)**, explaining its strong prior-leakage shift in `no_image` Fact QA.
   - Froze two verified panels (`task_d1_ho96_panel.json` [`3944f1cc…`] and strictly patient-disjoint `task_d2_indep_2x2_panel.json` [`7882b569…`]: 52 pairs, 94 clean patients, `0` overlap with `ho_96`/Phase 3A+ D1, `0.0%` projection/uncertainty/device leakage in `2×2 Ctx±`, plus 69/91 naturally self-generated erroneous openings harvested from B1/B0) and staged turnkey GPU scripts (`~0.87` GPU-h total, **`BLOCKED`** pending an idle GPU).
5. **Turnkey Clean SFT Baseline Readiness (Task E, `REMOTE_VERIFIED` prep / `PENDING_APPROVAL` training):**
   - Audited all `20,000` training targets (`0` borderline remaining), excluding `158` confirmed header-only/empty stubs (`138 AP + 20 PA`) while preserving all `100` valid short normal/clinical targets. Built and verified SHA-256 manifests for **`B1-Clean`** (`7db744ff…`) and projection-matched **`B1-RandomDrop`** (`35310080…`), exact `19,842` studies / `1,240` executed steps / `62` warmup steps each, `16/16` collator checks passed, configs `configs/pilot/b1_{clean,randomdrop}_pilot20k.yaml` ready (`~10.17` GPU-h total).

---

## 2. Hypothesis Matrix (Preserved H0–H6 vs. Exploratory H7–H10)

- **H0–H6:** Preserved completely untouched in `docs/phase3a_preregistration.md` (none confirmed or refuted). **H3 gates selective supervision routing and H4 ONLY** (not independent `B2`, context-conditioned Fact QA `H10`, or counterfactual `CF-*` arms). **M4 and adaptive routing remain deferred.**
- **H7 (Local Supervision Amplification):** Strong training-data support (`P_data(EOT | "…is submitted.") = 98.2%` vs. `0.0%` PA); causal test (`B1-Clean` vs. `B1-RandomDrop`) **`PENDING_APPROVAL`**.
- **H8 (Semantic Discrimination Preservation Despite Logit-Scale Changes):** **`PILOT_OBSERVED`** (`R²_oof = 0.890`, tight TOST on 4 core findings; genuine AP/view-confounded drop on `pneumothorax`).
- **H9 (Textual Override of Visual Evidence):** Partially **`PILOT_OBSERVED`** (IPW `conflict_prefix` F1 `0.027` vs. B0 `0.201`); strictly patient-disjoint `2×2` GPU verification **`BLOCKED`** by external GPU occupancy (`~0.87` GPU-h staged).
- **H10 (Evidence-Grounded Expression via Context-Aware Supervision):** **`NOT_RUN`** (Stage B candidate `(Image, Report Context, Fact Question) → Image-supported Fact State`, gated behind `B1-Clean` validation + approval).

---

## 3. Complete Phase 3A++ Provenance, Resource & Exit-Code Ledger

All tasks executed on `10.20.49.124` inside conda env `rg` and isolated worktree `<outputs_root>/phase3a_pp/worktree` at commit `e00103fc9ecbe3a6abbc25e97622c27eae87e411`.

| Task | Script / Artifact | Manifest / Sheet Hash | Sample Count | Runtime | GPU-h | Exit | Status |
|---|---|---|---:|---:|---:|---:|---|
| **Task A** | `diag_pp_a_audit.py` $\to$ `metrics/task_a_audit.json` | Val `ba794c35…`, 28 cache keys | 1,131 val / 3 panels | `7 s` | `0.000` | `0` | `REMOTE_VERIFIED` |
| **Task B** | `diag_pp_b_local_sup.py` $\to$ `metrics/task_b_local_supervision.json` | Pilot train `7cc29c00…` + full train `5c724206…` | 20,000 + 145,471 | `20 s` | `0.000` | `0` | `REMOTE_VERIFIED` |
| **Task C** | `diag_pp_c_affine_decomp.py` $\to$ `metrics/task_c_affine_decomp.json` | Endpoint `step0000` & `step1250` records | 2,198 facts (433 pats) | `13 s` | `0.000` | `0` | `REMOTE_VERIFIED` (`PILOT_OBSERVED`) |
| **Task D (CPU)** | `diag_pp_d_panel_and_leakage_cpu.py` $\to$ `task_d_panel_and_leakage_audit.json` + 2 frozen panels | `3944f1cc…` (`ho96`), `7882b569…` (`2×2`) | 96 HO + 52 indep. pairs (94 pats) | `18 s` | `0.000` | `0` | `REMOTE_VERIFIED` |
| **Task D (GPU)** | `diag_pp_d1_forced_cont_gpu.py` + `diag_pp_d2_2x2_context_gpu.py` (`py_compile` OK) | Same 2 frozen panels, `step0000` & `step1250` | 96×3 + 52 + 52 pairs×6 + 60 nat. | — | est. `0.87` (`≤ 2.0`) | — | **`BLOCKED`** (all 8 host GPUs busy by external `lyj` jobs) |
| **Task E (Prep)** | `build_pp_e_clean_manifests.py` $\to$ `task_e_clean_manifests_summary.json` + 2 manifests + 2 YAML configs | Clean `7db744ff…`, RDrop `35310080…` | 20,000 audited; 19,842 each; 16×2 collator | `28 s` | `0.000` | `0` | `REMOTE_VERIFIED` |
| **Task E (Train)** | `B1-Clean` + `B1-RandomDrop` (1 epoch + full-val endpoint + conflict eval) | Clean `7db744ff…`, RDrop `35310080…`, sheet `ba794c35…` | 19,842 train / 1,131 val each | — | est. `10.17` | — | **`PENDING_APPROVAL`** / **`NOT_RUN`** |
| **Task F** | VinDr-CXR test eval + seeds `1024, 42` replication + human parser audit | — | 3,000 PA test / 2 seeds / 100+100 | — | est. `~4.0` + `~9.9` | — | **`BLOCKED`** / **`PENDING_APPROVAL`** / **`NOT_RUN`** |
| **Task G** | Stage B overall comparison (`B1-Clean`, `B1-Clean-Ext`, `B2`, `B2-Ctx`, `CF-*`) | — | — | — | separate | — | **`NOT_RUN`** |

**Hard-stop compliance:** Zero test-split access, zero backbone changes, zero unapproved training runs, zero hyperparameter searches, zero additional seeds, zero router code, zero restricted downloads, zero `git push`, zero edits to `experiments/RESULTS.md` or `docs/phase3a_preregistration.md`, and zero interference with external GPU processes (`lyj`).

---

## 4. Evidence-Based Recommendation for the Next Phase

1. **Immediate (once 1 host GPU clears, `~0.87` GPU-h already within Phase 3A++'s `2.0` GPU-h diagnostic scope):** Execute the two staged Task D GPU scripts (`diag_pp_d1_forced_cont_gpu.py` and `diag_pp_d2_2x2_context_gpu.py`) to directly measure (a) whether forced continuation on `ho_96` depends on the actual radiograph vs. `no_image`/`random`/`matched_opposite`, and (b) exact `2×2` Image vs. Text dominance ratios on the strictly patient-disjoint 52-pair panel and natural self-erroneous openings.
2. **Next Approval Gate (`~10.17` GPU-h, Task E):** Approve launching **`B1-Clean` (`7db744ff…`)** and **`B1-RandomDrop` (`35310080…`)** (`seed = 2026`, 1 epoch, full-val endpoint + conflict-prefix eval) to causally test **H7** and establish whether a clean SFT baseline eliminates premature termination while retaining textual override (**H9**) and logit compression (**H8**).
3. **Following `B1-Clean` Validation:** Authorize (a) 2-seed replication (`1024`, `42`) of the winning clean baseline, (b) PhysioNet VinDr-CXR evaluation-only test access + human parser audit so claims move beyond report-derived labels, and (c) Stage B evaluation of **`B2-Ctx` (H10)** against `B1-Clean`, `B1-Clean-Extended`, `B2`, and `CF-Matched-QA`.
