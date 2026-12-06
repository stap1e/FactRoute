# FactRoute Phase 3B — Experimental Results & Scientific Decision Ledger

**Status:** **`PENDING_FULL_TRAINING_APPROVAL`** (Step I Authorization Gate)  
**Authoritative Execution Host:** `10.20.49.122` (`nudt`, GPU 2)  
**Pre-Approval GPU Smoke Spend:** **`0.5931` GPU-h** (`0.1659` GPU-h GPU pytest + `0.4272` GPU-h bounded real-model smokes/eval — strictly within the `2.0` GPU-h initial smoke authorization).

> [!IMPORTANT]
> **Strict Honesty Notice:** ZERO full Phase 3B training or full-validation evaluation runs have been executed prior to explicit user approval of the compute budget (Step I). No metrics are fabricated, extrapolated, or inferred. Passing smoke tests below are **`ENGINEERING_VERIFIED`** plumbing checks only — NOT scientific evidence for or against H-V, H-C, or H-VC.

---

## 1. Carried-Forward Reference Baselines (From Completed Phase 3A++ @ `bbf4757`)

Reused directly as fixed baselines without re-training (`PILOT_OBSERVED`, single seed `2026`, MIMIC-CXR `val` `n = 1,131`, `task_d2_indep_2x2_panel.json` `52` pairs):

| Reference Arm | Seed | AP HO Rate | CheXbert 5-Main Macro / Micro F1 | CheXbert 14-All Macro / Micro F1 | LM Pooled AUROC (10 obs) | Matched-Pair Rank Acc (`323`) | 2×2 Conflict Follows Image (`104`) | Evidence Level |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `B0` *(zero-shot)* | — | `0.00%` | `0.3448 / 0.5394` | `0.3160 / 0.5315` | `0.7964` | `0.8204` | `8.65%` | `PILOT_OBSERVED` |
| `B1-Clean` *(Phase 3A++)* | `2026` | `0.00%` | `0.3119 / 0.5127` | `0.2853 / 0.5112` | `0.7929` | `0.8421` | `13.46%` | `PILOT_OBSERVED` |
| `B1-RandomDrop` *(Phase 3A++)* | `2026` | `8.26%` | `0.2850 / 0.4679` | `0.2620 / 0.4646` | `0.7953` | `0.8266` | `9.62%` | `PILOT_OBSERVED` |

---

## 2. Phase 3B Experiment Run Status Table

| Stage | Exp ID | Seed | Status | GPU-h Spent | Peak VRAM | Notes |
|---|---|---:|---|---:|---:|---|
| Smoke | `gpu_pytest_suite` (5 tests) | — | **`ENGINEERING_VERIFIED`** | `0.1659` | — | `5/5` passed on real MedGemma 1.5-4B-IT (GPU 2) |
| Smoke | `smoke_b2_ctx` (`limit=64, 4 steps`) | `2026` | **`ENGINEERING_VERIFIED`** | `0.0479` | `10,059 MiB` | Steady `10.01 s/step`, `0` non-finite grads |
| Smoke | `smoke_visual_probe_cq` (`limit=64, 4 steps`) | `2026` | **`ENGINEERING_VERIFIED`** | `0.0444` | `8,694 MiB` | Steady `1.54 s/step`, `vision_tower` strictly frozen |
| Smoke | `smoke_visual_lora_cq` (`limit=64, 4 steps`) | `2026` | **`ENGINEERING_VERIFIED`** | `0.0179` | `14,310 MiB` | Steady `1.50 s/step`, `vision_tower` LoRA + `visual_head` grads verified |
| Smoke | `smoke_factorial_full` (`0→2`, resume `2→4`) | `2026` | **`ENGINEERING_VERIFIED`** | `0.1314` | `10,421 MiB` | Steady `12.14 s/step`, exact save/resume + all 4 module grad groups verified |
| Smoke | `smoke_eval_factorial_full` (`limit=8`, 6 comps) | `2026` | **`ENGINEERING_VERIFIED`** | `0.0818` | `9,645 MiB` | End-to-end `visual,score,2x2,report_loss,generate,clinical` passed |
| **A** | `b1_clean_seed1024` | `1024` | **`NOT_RUN`** *(awaiting Step I approval)* | `0.0000` | — | — |
| **A** | `b1_clean_seed42` | `42` | **`NOT_RUN`** *(awaiting Step I approval)* | `0.0000` | — | — |
| **A (opt)** | `b1_randomdrop_seed1024`, `seed42` | `1024, 42` | **`NOT_RUN`** *(optional H7 replication)* | `0.0000` | — | — |
| **B** | `b1_extended` (`2,382` steps) | `2026` | **`NOT_RUN`** *(awaiting Step I approval)* | `0.0000` | — | — |
| **B** | `b2_fact_qa` (`2,382` steps) | `2026` | **`NOT_RUN`** *(awaiting Step I approval)* | `0.0000` | — | — |
| **B** | `b2_ctx_fact_qa` (`2,382` steps) | `2026` | **`NOT_RUN`** *(awaiting Step I approval)* | `0.0000` | — | — |
| **C** | `visual_probe_linear` | `2026` | **`NOT_RUN`** *(awaiting Step I approval)* | `0.0000` | — | — |
| **C** | `visual_probe_mlp` | `2026` | **`NOT_RUN`** *(awaiting Step I approval)* | `0.0000` | — | — |
| **C** | `visual_probe_concept_query` | `2026` | **`NOT_RUN`** *(awaiting Step I approval)* | `0.0000` | — | — |
| **C** | `visual_lora_concept_query` | `2026` | **`NOT_RUN`** *(awaiting Step I approval)* | `0.0000` | — | — |
| **D** | `factorial_baseline` (Setting C, OFF/OFF) | `2026` | **`NOT_RUN`** *(awaiting Step I approval)* | `0.0000` | — | — |
| **D** | `factorial_visual` (Setting C, ON/OFF) | `2026` | **`NOT_RUN`** *(awaiting Step I approval)* | `0.0000` | — | — |
| **D** | `factorial_context` (Setting C, OFF/ON) | `2026` | **`NOT_RUN`** *(awaiting Step I approval)* | `0.0000` | — | — |
| **D** | `factorial_full` (Setting C, ON/ON) | `2026` | **`NOT_RUN`** *(awaiting Step I approval)* | `0.0000` | — | — |

---

## 3. Section 15 Scientific Decision Questions (Pre-Training Status)

| # | Scientific Question | Current Status | Evidence Note |
|---:|---|---|---|
| 1 | Does direct visual supervision improve visual medical concept recognition? | **`NOT_TESTED`** | Awaits Stage C & Stage D execution |
| 2 | Does Visual LoRA provide gains beyond a frozen visual encoder? | **`NOT_TESTED`** | Awaits Stage C `C4` vs. `C3` |
| 3 | Does Concept Query outperform global visual pooling? | **`NOT_TESTED`** | Awaits Stage C `C3` vs. `C1` / `C2` |
| 4 | Does ordinary Fact QA improve visual utilization? | **`NOT_TESTED`** | Awaits Stage B `B2` vs. `B1-Extended` |
| 5 | Does Context Fact QA outperform ordinary Fact QA under controlled conflicts? | **`NOT_TESTED`** | Awaits Stage B `B2-Ctx` vs. `B2` |
| 6 | Do these improvements transfer to free-form report generation? | **`NOT_TESTED`** | Awaits Stage B & Stage D CheXbert / quality eval |
| 7 | Are visual and context supervision complementary? | **`NOT_TESTED`** | Awaits Stage D 2×2 factorial (`D3` vs. `D1`, `D2`, `D0`) |
| 8 | Does the final model improve independent image-level evaluation? | **`BLOCKED`** | VinDr-CXR independent image-truth test set not authorized/downloaded |
| 9 | Are the improvements robust across random seeds? | **`NOT_TESTED`** | Awaits Stage A (`1024, 42`) and post-screening 3-seed confirmation |
| 10 | What is the remaining bottleneck (representation, alignment, context interference, or generation)? | **`NOT_TESTED`** | To be synthesized after full Stage A–D evidence |

---

## 4. Failure Records

- **Smoke 1 initial launch (`task-972`):** Aborted cleanly by `audit_context_leakage` (`mi_target_context_type_nats = 0.02763 > 0.02`) on `limit=64` due to small-bucket cursor reset in `context_fact_qa.py`. Resolved by per-target running cursors + regression test (`test_small_bucket_context_balance_regression`); subsequent Smoke 1–5 runs all exited `0`.
- **Zero full-run failures** (no full runs launched prior to approval).
