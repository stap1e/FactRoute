# FactRoute Phase 3B — Reproducible Training Protocol, Measured Throughput & Compute Budget Proposal

**Status:** **`FROZEN_PRE_APPROVAL`** (Step I Authorization Gate — NO full training runs launched before explicit budget approval)  
**Authoritative Execution Host:** `10.20.49.122` (`nudt`, RTX 4090 24 GB, `torch 2.6.0+cu124`, `transformers 5.8.0`, `peft 0.19.1`)  
**Pre-Approval Smoke Budget Used:** **`0.5931` GPU-h** (`≤ 2.0` GPU-h authorized ceiling)  
**Planning Envelope:** `30–45` GPU-hours *(planning estimate, NOT automatic authorization)*

---

## 1. Frozen Dataset, Model & Manifest Identities

| Artifact | Path Key / Basename | Verified SHA-256 (or SHA-1) | Scope |
|---|---|---|---|
| MedGemma 1.5-4B-IT | `<medgemma_dir>/config.json` | SHA-1 `e7fd455ed9ac13bd…` / SHA-256 `300c724c…` | `4,300,079,472` base params |
| `B1-Clean` train manifest | `<outputs_root>/phase3a_pp/manifests/pilot_train_20k_b1_clean_seed2026.jsonl` | `7db744ff076850839e01d310fe403201a1e26187263bbaa14530da8ad347334f` | `19,842` studies, `8,080` patients, `0` missing images |
| `B1-RandomDrop` manifest | `<outputs_root>/phase3a_pp/manifests/pilot_train_20k_b1_randomdrop_seed2026.jsonl` | `353100805bd0597ec84345e1709cfb40122d66ed95c8b7d99f1354a2726e43a1` | `19,842` studies, `8,073` patients, `0` missing images |
| Official CheXpert CSV | `<mimic_official_dir>/mimic-cxr-2.0.0-chexpert.csv` | `efb1eac787b0b65fb40d8553c4d04861ea1899578c31c97844ba85c7d16ace1a` | Authoritative explicit-negative source |
| CheXbert checkpoint | `<ckpt_zoo_dir>/stanford/chexbert/chexbert.pth` | `6550703c92d640e1e04d8105a7a185d76ece0f25fcbf033d292785bf22c0fde1` | Report-level clinical evaluator |
| Validation evaluation sheet | `<outputs_root>/phase3a/sheets/mimic_cxr_val_sheet.json` | Canonical `ba794c35d97c799c79f8182e1875fa04982255ef1af2b65795163166215ee601` | `1,131` label-bearing / `1,151` val studies (`448` patients) |
| Validation 2×2 panel | `<outputs_root>/phase3a_pp/manifests/task_d2_indep_2x2_panel.json` | `7882b569b3efc763dd63da94025807e96953fe08f5049fb3f0c88674c4132844` | `52` pairs (`94` panel patients) + `30` self-erroneous openings |
| MIMIC-CXR `test.jsonl` | `<processed_root>/mimic_cxr/test.jsonl` | `d26fb8e1a219be1ecadc06ac343f36579ce7fe0c6dd4bcc824f75f658ad1b5f3` | **UNTOUCHED during Phase 3B development** |

---

## 2. Empirically Measured RTX 4090 Throughput & Peak VRAM (`10.20.49.122`, GPU 2)

Every budget number below is derived directly from measured steady-state throughput on `10.20.49.122` (Phase 3A++ `B1-Clean` full run + Phase 3B real-model GPU smoke runs):

| Workload Class | Batch × Accum | Trainable Params | Measured Steady Rate | Peak VRAM | Reference Measurement |
|---|---|---:|---:|---:|---|
| Setting A Report SFT (`B1-Clean` / `B1-Extended`) | `1 × 16` | `29,802,496` (`0.688%`) | **`9.28 s/step`** | `10,715 MiB` | Phase 3A++ `B1-Clean` full 1,240 steps (`3.20 GPU-h`) |
| Setting A Report + Fact QA / Context QA (`B2` / `B2-Ctx`) | `1 × 16` | `29,802,496` (`0.688%`) | **`10.01 s/step`** | `10,059 MiB` | Phase 3B `smoke_b2_ctx` steps 2–4 (`9.55, 10.34, 10.14 s`) |
| Stage C Frozen Probe (`A1/A2/A3`, `visual_only`) | `4×4` / `8×2` | `16K – 864K` | **`1.30–1.54 s/step`** | `8,694 MiB` | Phase 3B `smoke_visual_probe_cq` steps 2–4 (`1.54 s/step`) |
| Stage C Visual LoRA + Concept Query (`C-VisOnly`) | `4 × 4` | `2,043,662` (`0.048%`) | **`1.50–1.80 s/step`** *(incl. 20% I/O buffer)* | `14,310 MiB` | Phase 3B `smoke_visual_lora_cq` steps 2–4 (`1.50 s/step`) |
| Stage D Setting C Joint (`Visual + Context + Report`) | `1 × 16` | `34,796,430` (`0.803%`) | **`12.14 s/step`** | `10,421 MiB` | Phase 3B `smoke_factorial_full` steady steps 2 & 4 (`11.88, 12.39 s`) |
| Eval: Visual Head (`1,151` val studies) | `bs = 8` | Frozen | `0.65 s/study` + `72 s` load | `9,645 MiB` | Phase 3B `smoke_eval` (`5.2 s / 8` studies → **`0.23 GPU-h`**) |
| Eval: Full LM (`score + 2x2 + report_loss + generate + CheXbert`) | `12 / 4 / 32` | Frozen | `1.79` (`phase3a_monitor`) + `0.13` (`2x2`) + `~0.23` overhead | `9,880 MiB` | Phase 3A++ full val (`1.79 + 0.13 GPU-h`) + Phase 3B smoke → **`2.15 GPU-h`** (`2.35 GPU-h` w/ visual head) |

---

## 3. Exact Per-Experiment Compute Budget Table

| Stage | Exp ID | Config (`configs/phase3b/`) | Seed | Setting | Instances / Steps | Est. Train GPU-h | Est. Eval GPU-h | **Est. Total GPU-h** | Peak VRAM |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| **A** | `b1_clean_seed1024` | `b1_clean_seed1024.yaml` | `1024` | A | `19,842 / 1,240` | `3.20` | `2.15` | **`5.35`** | `~10.5 GiB` |
| **A** | `b1_clean_seed42` | `b1_clean_seed42.yaml` | `42` | A | `19,842 / 1,240` | `3.20` | `2.15` | **`5.35`** | `~10.5 GiB` |
| **A (opt)** | `b1_randomdrop_seed1024` | `b1_randomdrop_seed1024.yaml` | `1024` | A | `19,842 / 1,240` | `3.20` | `2.15` | `5.35` *(opt)* | `~10.5 GiB` |
| **A (opt)** | `b1_randomdrop_seed42` | `b1_randomdrop_seed42.yaml` | `42` | A | `19,842 / 1,240` | `3.20` | `2.15` | `5.35` *(opt)* | `~10.5 GiB` |
| **B** | `b1_extended` | `b1_extended.yaml` | `2026` | A | `38,112 / 2,382` | `6.14` | `2.15` | **`8.29`** | `~10.5 GiB` |
| **B** | `b2_fact_qa` | `b2_fact_qa.yaml` | `2026` | A | `38,117 / 2,382` | `6.62` | `2.15` | **`8.77`** | `~10.1 GiB` |
| **B** | `b2_ctx_fact_qa` | `b2_ctx_fact_qa.yaml` | `2026` | A | `38,117 / 2,382` | `6.62` | `2.15` | **`8.77`** | `~10.1 GiB` |
| **C** | `visual_probe_linear` | `visual_probe_linear.yaml` | `2026` | Frozen | `12,715 × 2 / 1,590` | `0.60` | `0.23` | **`0.83`** | `~8.5 GiB` |
| **C** | `visual_probe_mlp` | `visual_probe_mlp.yaml` | `2026` | Frozen | `12,715 × 2 / 1,590` | `0.62` | `0.23` | **`0.85`** | `~8.5 GiB` |
| **C** | `visual_probe_concept_query` | `visual_probe_concept_query.yaml` | `2026` | Frozen | `12,715 × 2 / 1,589` | `0.70` | `0.23` | **`0.93`** | `~8.5 GiB` |
| **C** | `visual_lora_concept_query` | `visual_lora_concept_query.yaml` | `2026` | C-VisOnly | `12,715 × 2 / 1,589` | `0.81` | `0.23` | **`1.04`** | `~14.0 GiB` |
| **D** | `factorial_baseline` | `factorial_baseline.yaml` | `2026` | C | `38,112 / 2,382` | `7.50` | `2.15` | **`9.65`** | `~10.2 GiB` |
| **D** | `factorial_visual` | `factorial_visual.yaml` | `2026` | C | `38,112 / 2,382` | `7.85` | `2.35` | **`10.20`** | `~10.2 GiB` |
| **D** | `factorial_context` | `factorial_context.yaml` | `2026` | C | `38,117 / 2,382` | `7.85` | `2.15` | **`10.00`** | `~10.2 GiB` |
| **D** | `factorial_full` | `factorial_full.yaml` | `2026` | C | `38,117 / 2,382` | `8.03` | `2.35` | **`10.38`** | `~10.2 GiB` |

### Stage Subtotals & Budget Authorization Options

Because empirically measured throughput puts the full 13-experiment matrix (`Stages A Core + B + C + D`) at **`80.4 GPU-h`** (`91.1 GPU-h` including optional H7 `B1-RandomDrop` × 2 seeds) — above the `30–45 GPU-h` planning envelope — we propose three explicit authorization options so the user chooses exact scope and cost:

| Authorization Option | Included Experiments | Est. GPU-h | Fits `30–45 GPU-h` Envelope? | Scientific Coverage |
|---|---|---:|---|---|
| **Option 1 (Recommended Wave 1)** | **Stage A Core** (`B1-Clean` seeds `1024, 42`) + **Stage B** (`B1-Extended`, `B2`, `B2-Ctx`) + **Stage C** (`C1 Linear`, `C2 MLP`, `C3 Concept Query`, `C4 Visual LoRA + Concept Query`) | **`40.2 GPU-h`** *(ceiling `44.0`)* | **YES (`40.2 / 45`)** | Answers Q1–Q6 & Q9 baseline variance; gates Stage D empirically on whether `C4` improves visual recognition and `B2-Ctx` beats `B2`. |
| **Option 2 (Visual + Factorial First)** | **Stage C** (`C1–C4`) + **Stage D 2×2 Factorial** (`D0`, `D1`, `D2`, `D3`) | **`43.9 GPU-h`** *(ceiling `45.0`)* | **YES (`43.9 / 45`)** | Tests H-V, H-C, and H-VC complementarity directly in Setting C (`D0..D3`), deferring Stage A extra seeds and Setting A `B2` vs `B2-Ctx`. |
| **Option 3 (Full Matrix)** | **Stages A Core + B + C + D** (13 runs; or +`A_h7` = 15 runs) | **`80.4 GPU-h`** *(or `91.1` w/ `A_h7`)* | Exceeds `45` *(requires explicit extended approval)* | Executes the complete 4-stage matrix sequentially without pruning. |

---

## 4. GPU Allocation Proposal & Operational Commands (`10.20.49.122`)

- **GPU Allocation:** Pin exclusively to **1 confirmed idle RTX 4090** (currently **GPU 2**, `1 MiB`, `0` compute processes; re-verified automatically before EVERY run by `scripts/phase3b/run_phase3b.sh`). Never touch GPUs `0, 1, 3, 4, 5, 6, 7` while occupied by external users; never kill external processes; never switch to `10.20.49.124`.
- **Sequential Execution Commands (ONLY after explicit user budget approval):**
  ```bash
  # Option 1 (Recommended Wave 1: ~40.2 GPU-h)
  export PYTHON_BIN="$(conda run -n rg which python)"
  bash scripts/phase3b/run_phase3b.sh --gpu 2 --stage C
  bash scripts/phase3b/run_phase3b.sh --gpu 2 --stage B
  bash scripts/phase3b/run_phase3b.sh --gpu 2 --stage A

  # Stage D (upon Wave 1 review or Option 2/3 approval)
  bash scripts/phase3b/run_phase3b.sh --gpu 2 --stage D

  # Patient-aware paired statistical comparison (CPU-only)
  ${PYTHON_BIN} scripts/phase3b/compare_phase3b.py \
      --arm-a <outputs_root>/phase3b/eval/b2_ctx_fact_qa_seed2026 \
      --arm-b <outputs_root>/phase3b/eval/b2_fact_qa_seed2026 \
      --out <outputs_root>/phase3b/eval/compare_b2ctx_vs_b2.json
  ```
- **Failure Recovery & Ledger:** Every run writes individual logs under `<outputs_root>/phase3b/logs/`, saves `ckpt_latest` every 200 steps (400 in Stage C), skips already-completed `.done.json` runs, automatically resumes interrupted `ckpt_latest` checkpoints, and records Git SHA, config SHA-256, wall time, GPU-h, peak VRAM, and exit code in `<outputs_root>/phase3b/run_ledger.jsonl`.
