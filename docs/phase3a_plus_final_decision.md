# FactRoute Phase 3A+ — Final Scientific Decision & Delegated Task Ledger

**Base Repository Revision:** `dbdb325b265117846aa1be9477ee2ec31c3ad7b2` (authoritative remote repository on `10.20.49.124`, clean working tree; `origin/main` untouched at `790965f`; nothing pushed).
**Nature of Evidence:** All Phase 3A+ diagnostic findings are **post hoc** and **`PILOT_OBSERVED`** (single-seed `seed=2026`, 1 epoch on 20,000 MIMIC-CXR studies, validation split only, report-derived references). All code, cache, equivalence, and regression audits are **`REMOTE_VERIFIED`**. `docs/phase3a_preregistration.md` (body) and `experiments/RESULTS.md` remain completely untouched.

---

## 1. Scientific Verdict: Why Standard 1-Epoch Report SFT (B1) Behaved As Observed

Phase 3A+ resolves the apparent paradox of B1 (teacher-forced loss `2.738 → 1.019` and frozen vision/projector unchanged alongside CheXbert macro F1 `0.345 → 0.250`, `V_t: 1.022 → 0.372`, `no_image` accuracy `0.517 → 0.646`, and `S: 0.427 → 0.286`):

1. **NOT an implementation bug (`REMOTE_VERIFIED`):** Every training, collator, stop-token, left-padding/batching, frozen-path, cache, CheXbert denominator, and regression-suite check passed cleanly on the isolated remote worktree (`dbdb325`).
2. **NOT a wholesale collapse of visual representations (`PILOT_OBSERVED`, post hoc):**
   - Frozen vision tower + projector weights and features are bit-identical (`max |Δ| = 0.0`).
   - Core visual ranking on high-support balanced observations is essentially intact (`pleural_effusion` AUROC `0.938 → 0.930`, `edema 0.887 → 0.887`, `consolidation 0.936 → 0.935`, `cardiomegaly 0.824 → 0.833`), and matched-pair **pairwise rank accuracy (`D > 0`) did not drop** (`0.820 → 0.836`, dyadic 95% CI `[−0.020, +0.051]`).
   - On the 96 AP header-only failure studies, blocking `<end_of_turn>` for 30 tokens (`min_new_tokens=30`, diagnostic only) immediately recovers `96/96` unique grounded reports (`0%` boilerplate, 5-main macro F1 `0.000 → 0.3644` vs. B0 `0.3554`), and supplying a zero-leakage 8-word AP header (`ref_prefix_noleak`, 0/480 CheXbert positives) raises B1 continuation-only 5-main F1 across 96 studies from `0.2118` to **`0.4029`** (exceeding B0's `0.3583`).
3. **A four-part learned behavioral shift under text-only report SFT (`PILOT_OBSERVED`, post hoc):**
   - **Free-form generation failure (~59% AP header trap + ~41% stock-normal shortening):** Upstream MIMIC-CXR `FINDINGS` contains `131/10,410 (1.26%)` AP header-only targets (`6.4×` PA's `0.20%`). By step 313, B1 arms a `+4.7`-nat (`98.6%`) `<end_of_turn>` trap after `"…is submitted."` (`−5.5` nats / `0%` after PA headers); an abrupt greedy phase cliff occurs between LoRA scale `α = 0.75` and `α = 1.00`, while PA CheXbert F1 stays at/above B0 (`0.342` vs. `0.338` monitor). Remaining ~41% recall drop stems from conservative shortening (`57.0 → 27.9` words) and 35–115× greedy amplification of normal stock templates (`36.3%` top-3, precision up `+11.1 pp`).
   - **Out-of-format ~4× logit-scale compression:** Report-only SFT shrinks 1-word Fact QA log-odds by `3.6–4.7×` (`D_logodds: 6.55 → 1.59`, `nt_logodds: 3.61 → 0.99`, `conf: 0.976 → 0.769`, `logp_raw: −0.82 → −1.90`), smoothly across `α ∈ [0, 1]` and largely by step 313 (89% of compression, matching 71.8% of LoRA norm concentrated in MLP `gate_proj`/`up_proj`).
   - **Between-observation class-prior amplification:** **100.0%** (`284/2,198 = +12.92 pp`) of the `no_image` accuracy rise comes from exactly three observations (`atelectasis` +170, `cardiomegaly` +112, `enlarged_cardiomediastinum` +2) crossing 0 in constant text-only prior log-odds (`within_observation_AUROC = 0.500`), causing `ΔV_norm = −0.948` on `YES` vs. **`+0.522` (improved)** on explicit `NO` items.
   - **Heightened exposure bias & selective visual discrimination drop:** B1 is dramatically more vulnerable than B0 to conflicting text prefixes (`conflict_prefix` continuation 5-main recall `0.059` vs. B0 `0.329`; Fact QA `V_norm = +0.147` vs. B0 `+0.640`, `V_raw = −0.113`), and shows genuine visual AUROC loss on specific harder observations (**`pneumothorax` `0.730 → 0.642`**, **`support_devices` `0.673 → 0.576`**) alongside a modest decline in matched-pair selectivity ratio (`D_lo / nt_lo: 1.81 → 1.60`).

---

## 2. Preservation of H0–H6 and Separate Diagnostic Hypotheses D1–D5

### 2.1 Original Research Hypotheses H0–H6 (Preserved Unchanged)

**H0–H6 remain untouched** as originally defined in the project specification and `docs/phase3a_preregistration.md`. None of H0–H6 is confirmed or refuted by this single-seed pilot (`PILOT_OBSERVED` / `NOT_RUN` for confirmatory tests).

### 2.2 Post-Hoc Diagnostic Hypotheses D1–D5 (Introduced Separately)

| ID | Diagnostic Hypothesis (Post Hoc) | Primary Diagnostic Evidence (Tasks A–D) | Post-Hoc Verdict | Status |
|---|---|---|---|---|
| **D1** | *Implementation Defect:* B1's degradation arises from a bug in training, collator masking, stop tokens, batching/left-padding, frozen-path drift, or evaluation caching. | 250 CPU + 1 tokenizer + 3 GPU tests pass (`dbdb325`); `max \|Δ\| = 0.0` on B0/step-0, `α=0/B0`, `α=1/B1`, frozen path, CheXbert batching; `all_end_106=True`, `0` double-BOS, `0` truncated; `bs1` vs. `bs4` `59/60` HO agreement. | **Refuted** | `REMOTE_VERIFIED` |
| **D2** | *Upstream Target Artifact & Greedy Decoding Trap:* Premature AP termination and stock-report collapse reflect greedy amplification of upstream MIMIC `FINDINGS` artifacts (1.26% AP header-only targets, high-prior normal templates), not lost visual encoding. | Canonical AP header probe `P(106)` jumps `0.000 → 0.986` (`+18.7` nats) by step 313 (`PA` stays `−5.5` nats); diagnostic `min_new_tokens=30` recovers `96/96` unique reports (`0.000 → 0.3644` vs. B0 `0.3554`, `59.3%` of full-val drop); `ref_prefix_noleak` lifts B1 to `0.4029` (> B0 `0.3583`); `α` sweep shows sharp cliff at `α = 0.75 → 1.00`. | **Strongly Supported** (single seed) | `PILOT_OBSERVED` |
| **D3** | *Logit-Scale Compression & Calibration Shift:* Large drops in `V_t`, `D_logodds`, and `S_prob` are heavily confounded by ~4× logit-scale softening and probability mass moving away from 1-word QA tokens during prose-only SFT. | `D_lo: 6.55 → 1.59` (`4.1×`) AND `nt_lo: 3.61 → 0.99` (`3.6×`) shrink together (89% in Q1); `logp_raw` drops `−1.08` while `logp_norm` rises `+0.29`; `pairwise_accuracy` holds `0.820 → 0.836` (`[−0.020, +0.051]`); core balanced-finding AUROCs hold; smooth monotonic curve across `α ∈ [0, 1]`. | **Strongly Supported** (single seed) | `PILOT_OBSERVED` |
| **D4** | *Between-Observation Language-Prior Amplification:* The `+12.9 pp` `no_image` accuracy jump and positive-item `V_t` drop arise from per-observation text-prior shifts rather than improved image-free discrimination. | Exactly 3 observations (`atelectasis` +170, `cardiomegaly` +112, `enlarged_cardiomediastinum` +2) cross 0 in constant `no_image` log-odds, accounting for **100.0%** (`284/2,198`) of the accuracy jump (`within_obs_AUROC = 0.500`); `ΔV_norm` is `−0.948` on `YES` vs. **`+0.522`** on explicit `NO`. | **Strongly Supported** (single seed) | `PILOT_OBSERVED` |
| **D5** | *Exposure Bias, Prefix Lock-In & Selective Visual Utilization Loss:* Beyond calibration and the header trap, report SFT increases text-prefix dominance in free generation and degrades visual discrimination on specific challenging observations. | Under `conflict_prefix`, B1 continuation recall collapses to `0.059` (vs. B0 `0.329`) and QA `V_norm` drops 4.4× (`+0.147` vs. B0 `+0.640`); `stock_top3` rises to `36.3%` (`41%` residual F1 drop); selective AUROC drops on `pneumothorax` (`0.730 → 0.642`) and `support_devices` (`0.673 → 0.576`); `D_lo / nt_lo` slips `1.81 → 1.60`. | **Partially Supported — Nuanced** (selective & prefix-dependent, not global blindness) | `PILOT_OBSERVED` |

---

## 3. Corrected Scientific Dependencies & Stage B Direction

1. **Corrected H3 Gating Dependency:**
   - **H3 scientifically gates ONLY selective supervision routing and H4** (state-conditioned repair claims).
   - **H3 does NOT scientifically gate** independent **B2** (report + Fact QA), **H5** (counterfactual supervision: `CF-Matched`, `CF-Random`, `CF-Shuffle`, `CF-Matched-QA`), or **H6** experiments.
   - All of those experiments remain **`PENDING_APPROVAL`** and require separate execution authorization after baseline replication.
2. **M4 Deferred — Overall Supervision-Effect Analysis:**
   - Because validation per-state candidate support (`31–42` vs. `≥ 185` required) cannot power a state × supervision interaction, **M4 is deferred** in favor of an **overall supervision-effect comparison** (`Validated B1`, `B1-Extended`, `B2`, `CF-Matched-QA`, `CF-Random`, `CF-Matched`, `CF-Shuffle`; `B5` keeps its original definition without counterfactual ranking).
3. **Primary Research Opportunity (Contingent on 2-Seed Replication):**
   - If seeds `1024` and `42` reproduce these dynamics, the real scientific opportunity is **NOT** "fixing a visually blind encoder," because visual encoding and core Fact QA ranking survive report SFT. Instead, it is **a combination of three specific, measurable pathologies of text-dominated report SFT**:
     1. **Free-generation exposure bias / prefix lock-in & greedy template/termination collapse** (B1 fails to let visual evidence override an opening header or conflicting prefix, despite still encoding the finding);
     2. **Language-prior amplification & out-of-format calibration/logit compression** on visual fact queries;
     3. **Selective visual utilization loss on subtle/low-prevalence clinical findings** (notably `pneumothorax`, plus modest target-vs.-non-target selectivity erosion).
   - **Baseline fairness discipline:** Canonical B1 must **never** be artificially weakened to inflate later methods; future comparisons must evaluate both unmodified canonical B1 and scale-invariant visual endpoints alongside PA/AP stratified reporting and independent image truth (VinDr-CXR).

---

## 4. Recommended Next Authorization Sequence (Nothing Launched Without Approval)

1. **Approve Task E — 2-seed B1 replication (`seeds 1024, 42`)** (`PENDING_APPROVAL`, `~6.5` GPU-h training + `~3.4` GPU-h endpoint eval = `~9.9` GPU-h total) to separate training-seed variance (especially AP header-trap hypersensitivity) from reproducible systematic shifts.
2. **Authorize Task F — Evaluation-only VinDr-CXR test-set access** (`BLOCKED`, `31.3 GB` test split, `~2.0` GPU-h/ckpt) and **human parser audit** (`BLOCKED`, 100-mention + 100-report samples) so visual utilization claims are no longer restricted to report-derived CheXpert references.
3. **Then authorize Stage B overall supervision-effect comparison** (`PENDING_APPROVAL`, `docs/phase3b_proposed_experiments.md` Protocol 1 + Protocol 2) on the validated baseline.

---

## 5. Phase 3A+ Compute Budget Ledger & Hard-Stop Compliance

### 5.1 GPU Budget Ledger (Proposed Ceiling: `≤ 5.00` GPU-hours)

| Component | Card | Wall Time (s) | GPU-Hours | Status |
|---|---|---:|---:|---|
| Task A — GPU regression suite (`pytest -m gpu`) | 1 | 58.9 | `0.0164` | `REMOTE_VERIFIED` |
| Task B — CPU diagnosis (`diag_b_cpu.py`) | CPU | ~30 | `0.0000` | `REMOTE_VERIFIED` |
| Task C — Prior & dyadic bootstrap (`diag_c_cpu.py`) | CPU | ~35 | `0.0000` | `REMOTE_VERIFIED` |
| Task D — Optimization & LoRA norm audit (`diag_d_opt_cpu.py`) | CPU | ~19 | `0.0000` | `REMOTE_VERIFIED` |
| Task B — GPU EOS/batch/`min_new_tokens=30` (`diag_b_gpu.py`) | 1 | 1,833.8 | `0.5094` | `REMOTE_VERIFIED`, `PILOT_OBSERVED` |
| Task D1 — GPU 4-prefix intervention (`diag_d1_prefix_gpu.py`) | 2 | 4,213.0 | `1.1703` | `REMOTE_VERIFIED`, `PILOT_OBSERVED` |
| Task D2 — GPU LoRA-scale sweep `α ∈ {0..1}` (`diag_d2_lora_scale_gpu.py`) | 1 | 4,799.2 | `1.3331` | `REMOTE_VERIFIED`, `PILOT_OBSERVED` |
| **TOTAL PHASE 3A+ GPU COST** | **Cards 1 & 2 only** | **10,904.9 s** | **`3.0292` GPU-h** | **60.6% of 5.00 GPU-h ceiling** |

### 5.2 Hard-Stop Compliance

| Hard Stop | Respected? | Verification |
|---|---|---|
| No additional B1 training (`seeds 1024, 42`) | Yes | `PENDING_APPROVAL` / `NOT_RUN` |
| No Stage B training (`B2`, `CF-*`, `B1-Extended`, `B5`) | Yes | `NOT_RUN` |
| No M4, no adaptive router, no full-dataset training | Yes | `NOT_RUN`; `factroute/routing/` untouched |
| No test-split evaluation | Yes | Validation split only |
| No restricted dataset downloads (VinDr-CXR or other) | Yes | `BLOCKED` / `NOT_RUN` |
| No `git push` | Yes | `origin/main` untouched at `790965f` |
| No edits to `experiments/RESULTS.md` or `docs/phase3a_preregistration.md` body | Yes | Verified via `git status` / `git diff` |
| GPU discipline (`1` process/GPU, max `2` concurrent, never touch other projects' cards `0,3,4,5,6,7`) | Yes | Cards `1` and `2` verified `0 MiB` before every launch |
| No restricted clinical text, patient IDs, weights, or large caches synced locally | Yes | Docs + aggregated non-sensitive JSON summaries only |

---

## 6. Complete Delegated Remote Task Ledger (Section 10 Traceability)

All tasks executed on `10.20.49.124` inside conda env `rg` and isolated detached worktree `<outputs_root>/phase3a_plus/worktree` pinned to `dbdb325b265117846aa1be9477ee2ec31c3ad7b2` (with read-only `data` symlink and copied `configs/paths.yaml`).

| Task ID | Objective | Base Commit | Script / Command | Expected Artifacts | Resource Limit | Acceptance Criteria | Actual Rev & Exit | Outcome & Status |
|---|---|---|---|---|---|---|---|---|
| `P3A+-A0` | Verify Git state, manifests, 5 checkpoints, caches, CheXbert denominators, frozen path, B0/B1 step-0 | `dbdb325` | `task-260` audit script + metadata inspection | Console provenance report, verified hashes | CPU, `< 5 min` | All hashes, counts & CheXbert totals match Phase 3A summaries | `dbdb325`, exit `0` | 28 caches (1 preproc, 1 env), all 5 ckpts & CheXbert exact (`REMOTE_VERIFIED`) |
| `P3A+-A1` | Re-run CPU, real-tokenizer, and GPU regression suites on isolated worktree | `dbdb325` | `pytest -m "not gpu and not real_tokenizer"`, `-m real_tokenizer`, `CUDA_VISIBLE_DEVICES=1 pytest -m gpu` | `task-260.log` | Card 1 (`0 MiB`), `< 0.1` GPU-h | 0 test failures | `dbdb325`, exit `0` | 250 CPU passed (1 worktree `.git` skip), 1 tokenizer passed, 3 GPU passed in `58.9 s` (`0.0164` GPU-h; `REMOTE_VERIFIED`) |
| `P3A+-B1` | Audit 20k training targets, source Chen `annotation.json`, 5-ckpt generation concentration, and `TaskCollator` masks | `dbdb325` | `python .../phase3a_plus/diag_b_cpu.py` | `phase3a_plus/metrics/task_b_cpu_diagnosis.json` | CPU, `< 5 min` | Complete target/ckpt/collator tables; 0 collator defects | `dbdb325`, exit `0` | 131 AP vs. 19 PA HO targets; 20/20 clean `106` masks; top-3 36.3% (`REMOTE_VERIFIED`, `PILOT_OBSERVED`) |
| `P3A+-B2` | GPU EOS/token-ID audit across 5 ckpts, `bs=1` vs. `4`, and diagnostic `min_new_tokens=30` on 96 HO studies | `dbdb325` | `CUDA_VISIBLE_DEVICES=1 python .../diag_b_gpu.py` | `phase3a_plus/metrics/task_b_gpu_diagnosis.json` | Card 1, `< 0.8` GPU-h | Token-level AP/PA margins, `bs1/bs4` agreement, CheXbert on 96 HO | `dbdb325`, exit `0` | `0.5094` GPU-h; AP probe `+4.67` nats (`100%` `106`) vs. PA `−5.50`; `bs1/bs4` 59/60; `minlen30` 0.3644 (`REMOTE_VERIFIED`, `PILOT_OBSERVED`) |
| `P3A+-C1` | 5-ckpt × 5-cond prior analysis, `ΔA=ΔB+ΔV` by polarity, YES/NO log-odds MP, and 5-estimator dyadic bootstrap audit | `dbdb325` | `python .../diag_c_cpu.py` | `phase3a_plus/metrics/task_c_prior_and_bootstrap.json` | CPU, `< 5 min` | Exact `ΔA=ΔB+ΔV` residual `<1e-12`; valid dyadic CIs | `dbdb325`, exit `0` | 100% no-img acc jump from 3 obs; 4× logit compression; 96.3% giant component fixed (`REMOTE_VERIFIED`, `PILOT_OBSERVED`) |
| `P3A+-D0` | Optimization phase, gradient-clipping, and exact QR-SVD layer/projection LoRA norm audit across 4 snapshots | `dbdb325` | `python .../diag_d_opt_cpu.py` | `phase3a_plus/metrics/task_d_optimization_audit.json` | CPU, `< 5 min` | All 4 snapshots & 1,250 steps audited | `dbdb325`, exit `0` | Median gnorm `1.101`, clip `0.888`; 71.8% norm by step 313; `gate_proj` er `3.7` (`REMOTE_VERIFIED`, `PILOT_OBSERVED`) |
| `P3A+-D1` | Bounded GPU 4-prefix intervention (`free`, `ref_prefix_noleak`, `self_prefix`, `conflict_prefix`) at B0 & B1 | `dbdb325` | `CUDA_VISIBLE_DEVICES=2 python .../diag_d1_prefix_gpu.py` | `phase3a_plus/metrics/task_d1_prefix_intervention.json` | Card 2, `< 1.5` GPU-h | 0/480 leakage on `ref_prefix_noleak`; continuation + QA metrics | `dbdb325`, exit `0` | `1.1703` GPU-h; 0/480 leakage; B1 `ref_noleak` 0.4029 > B0; B1 `conflict` recall 0.059 vs. B0 0.329 (`REMOTE_VERIFIED`, `PILOT_OBSERVED`) |
| `P3A+-D2` | Bounded GPU LoRA-scale sweep `α ∈ {0, 0.25, 0.5, 0.75, 1}` with B0/B1 equivalence verification | `dbdb325` | `CUDA_VISIBLE_DEVICES=1 python .../diag_d2_lora_scale_gpu.py` | `phase3a_plus/metrics/task_d2_lora_scale.json` | Card 1, `< 1.8` GPU-h | `α=0` matches B0 & `α=1` matches B1 within `1e-2`; all 5 `α` scored | `dbdb325`, exit `0` | `1.3331` GPU-h; bit-exact `0.0` endpoint checks; smooth compression vs. `α=0.75→1.00` HO cliff (`REMOTE_VERIFIED`, `PILOT_OBSERVED`) |
| `P3A+-E` | 2-seed B1 replication (`seeds 1024, 42`, endpoint eval) | `dbdb325` | Prepared in `docs/phase3a_plus_replication_plan.md` §1.3 | 2 checkpoints + endpoint evals | `~9.9` GPU-h | Separate seed vs. sample variance | — | `PENDING_APPROVAL` / `NOT_RUN` |
| `P3A+-F` | Evaluation-only VinDr-CXR test integration + human parser audit | `dbdb325` | Prepared in `docs/phase3a_plus_replication_plan.md` §2–3 | PA-matched external eval + parser precision/recall | `~4.0` GPU-h + human | DUA + explicit-neg human check | — | `BLOCKED` / `NOT_RUN` |
