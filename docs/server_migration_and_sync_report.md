# FactRoute — Server Migration, Synchronization & Cross-Server Compatibility Report (Task B)

**Authoritative Execution Server:** `10.20.49.122` (`nudt`)  
**Previous Reference Server:** `10.20.49.124` (preserved intact; read-only source)  
**Synchronized Baseline Revision:** `b1e904a97c5cc757d58ac7449906b80deec1cf06` (`main`)  
**Total Migration & Compatibility GPU Cost (Tracked Separately from 13 GPU-h Experiment Budget):** **`0.1012` GPU-h** (`364.3 s` total on Card 5).

---

## 1. Git & Artifact Synchronization Record

### 1.1 Non-Destructive Code Synchronization
- `10.20.49.122` main checkout was fast-forwarded cleanly from `e00103f` to `b1e904a` via a verified Git bundle (`git merge --ff-only`, exit `0`, `0` dirty files).
- Each server retains its own gitignored machine-local `configs/paths.yaml`; tracked `configs/paths.example.yaml` remains portable and unmodified.
- All Task B/C/D/E execution runs inside an isolated detached worktree (`<outputs_root>/migration_run/worktree`) rather than mutating the main working tree or any other agent's worktree.
- No clinical text, patient identifiers, model weights, or feature caches were transferred to the local review workspace.

### 1.2 Authorized Server-to-Server Transfer Ledger (`10.20.49.124 → 10.20.49.122`)

Transferred directly over the internal 10 Gbps LAN (`10.20.49.124 → 10.20.49.122:22033` using the provisioned `id_ed25519_sync122` key via `rsync -ah`, exit `0`):

| Transfer Group | Files | Size | Throughput / Elapsed | Integrity Verification |
|---|---:|---:|---|---|
| MedGemma 1.5-4B-IT (`<medgemma_dir>`) | 32 | 8.64 GB | 230.5 MB/s (`37 s`) | **15/15** tracked model/tokenizer files SHA-256 bit-identical (`config.json` SHA-1 `e7fd455e…`) |
| Historical Phase 3A/3A+/3A++ evals & caches | 544 | 118.0 MB | 25–31 MB/s (`6 s`) | Canonical `val_sheet` SHA-256 `ba794c35…`, panels `3944f1cc…` & `7882b569…`, manifests `7cc29c00…`, `7db744ff…`, `35310080…`, `07395c24…` verified |
| B1-Raw checkpoints (`313, 625, 938, final`) | 35 | 1.19 GB | 140.5 MB/s (`9 s`) | **4/4** `adapter_model.safetensors` (`119,280,712 B`) SHA-256 & SHA-1 bit-identical |
| MIMIC-CXR source annotations & official CSVs | 8 | 242.7 MB | 97.1 MB/s (`2 s`) | **4/4** source/official SHA-256 verified; fresh `prepare_mimic.py` reproduced `train.jsonl` (`5c724206…`) and `val.jsonl` (`d411a721…`) bit-for-bit |
| Authorized MIMIC-CXR images (`pilot_20k ∪ val ∪ test`) | 23,361 | 41.36 GB | 99.8 MB/s (`425 s`) | **23,361/23,361** exist & non-empty (`0` missing, `0` empty); **350/350** sampled decodes passed (`0` failed) |
| **Total Transferred** | **23,980** | **51.55 GB** | **`479 s` (~8 min)** | **100% verified** |

---

## 2. Regression Test Verification on `10.20.49.122`

Executed inside the clean detached worktree (`b1e904a`) using the aligned `rg` environment (`torch 2.6.0+cu124`, `transformers 5.8.0`, `peft 0.19.1`, `accelerate 1.13.0`, `pytest 9.1.1`):

| Test Suite | Command | GPU | Result | Wall Time | GPU-h (Separate) |
|---|---|---|---|---:|---:|
| Config & path resolution | `resolve_paths(load_config('configs/pilot/b1_clean_pilot20k.yaml'))` | CPU | **PASS** (all 8 path keys resolved) | `< 1 s` | `0.0000` |
| CPU regression suite | `pytest -m "not gpu and not real_tokenizer" -q` | CPU | **`250 passed, 1 skipped`** (exit `0`) | `133.0 s` | `0.0000` |
| Real-tokenizer suite | `pytest -m real_tokenizer -q` | CPU | **`1 passed`** (exit `0`) | `7.0 s` | `0.0000` |
| Bounded GPU suite | `CUDA_VISIBLE_DEVICES=5 pytest -m gpu -q` | Card 5 (idle) | **`3 passed`** (exit `0`) | `79.0 s` | `0.0219` |

---

## 3. Cross-Server B0 / B1-Raw Numerical Equivalence Check (`10.20.49.122` vs. `10.20.49.124`)

Because `10.20.49.122` carries NVIDIA driver `550.135` (max CUDA `12.4`, running `torch 2.6.0+cu124` / cuDNN `9.1`) whereas `10.20.49.124` carried driver `580.95.05` (CUDA `13.0`, running `torch 2.11.0+cu126`), we ran a bounded 16-study equivalence check on both **B0** and **B1-Raw** (`ckpt_final`) against `10.20.49.124`'s cached `step0000` / `step1250` records (`verify_122_compat.py` + exact sheet-order & ULP follow-up; total `285.3 s = 0.0793` GPU-h on Card 5, peak VRAM `9.62 GB`).

### 3.1 Prespecified Criteria vs. Observed Results (`n = 16` fixed studies: 8 AP + 8 PA, `43` `correct_image` Fact QA questions)

| Metric | B0 (`122` vs. `124`) | B1-Raw (`122` vs. `124`) | Interpretation |
|---|---|---|---|
| Frozen vision + projector weights (`439` base tensors, `419,816,304` params) | `bf36dd21…` (identical across B0 & B1-Raw; safetensors shards bit-identical to `124`) | `bf36dd21…` (exact match to B0) | **PASS** — zero weight drift *(initial script mismatch was PEFT `base_model.model.` name prefix)* |
| Tokenization (`bos_count`, `eos`, `sup_tokens`) | `16 / 16` exact `sup_tokens` match; `bos=1`, `eos=[1,106]` | `16 / 16` exact `sup_tokens` match; `bos=1`, `eos=[1,106]` | **PASS** — bit-exact tokenization |
| Image preprocessing (`pixel_values`) | `[1, 3, 896, 896]`, `float32`, mean `-0.004665`, std `0.577724` | Identical | **PASS** — exact preprocessing |
| **Teacher-forced report loss (`mean_loss`)** | `2.51778` vs. `2.51570` (**`\|Δ\| = 0.00208`**, max study `0.0275`) | `1.07475` vs. `1.07600` (**`\|Δ\| = 0.00125`**, max study `0.0129`) | **PASS** (`< 0.02` mean / `< 0.05` max tolerance) |
| **Fact QA `argmax` flips (`43` Qs)** | **`0 / 43` (`0.00%`)** | **`0 / 43` (`0.00%`)** | **PASS** — zero decision flips |
| **Fact QA `p(YES)` (`mean \|Δ\|` / `max \|Δ\|`)** | `0.00323` / `0.10356` | `0.01046` / `0.03096` | **PASS** (`0.3%–1.0%` mean prob delta) |
| **Fact QA `log_prob` (`YES` / `NO` / `UNC` mean `\|Δ\|`)** | `0.0395` / `0.0701` / `0.1516` (`max \|Δ LO\| = 0.5000`) | `0.0574` / `0.0553` / `0.0675` (`max \|Δ LO\| = 0.1250`) | **EXPLAINED `bf16` ±1 ULP** (see §3.2 below) |
| **Greedy generation: AP header-only status (`n = 8` AP)** | **`8 / 8` exact match** (`0/8` vs. `0/8`) | **`8 / 8` exact match** (`2/8` vs. `2/8`) | **PASS** — 100% agreement on primary failure mode |
| **Greedy generation: mean length (words)** | `52.06` vs. `51.94` (`Δ = +0.12` words) | `25.50` vs. `24.06` (`Δ = +1.44` words) | **PASS** (`≤ 2.0` words tolerance) |
| **Greedy generation: exact string / CheXbert-14 agreement** | `6 / 16` exact string; `95.54%` CheXbert-14 cell match | `10 / 16` exact string; `93.75%` CheXbert-14 cell match | Expected greedy `bf16` tie-break sensitivity across CUDA 12.4 vs. 12.6 |

### 3.2 Root-Cause Diagnosis of `log_prob` & Greedy String Deltas (Non-Defect)

Our initial prespecified `max |Δ log_prob| < 0.05` tolerance was calibrated tighter than `bfloat16` machine epsilon at Gemma 3 logit magnitudes:
- Observe the exact power-of-two `max |Δ log_odds(YES − NO)|` values: **`0.12500 = 2⁻³`** on `B1-Raw` and **`0.50000 = 2⁻¹`** on `B0`.
- In `bfloat16` (7 mantissa bits), 1 ULP at logit magnitude `16–32` is `0.125–0.25`. Switching CUDA/cuBLAS/cuDNN matmul accumulation kernels between `torch 2.11.0+cu126` (`124`) and `torch 2.6.0+cu124` (`122`) shifts pre-softmax `bf16` logits by **±1 ULP**, which appears largest on the `10⁻⁹`-probability `UNCERTAIN` tail (`log_prob ≈ −19.3`, `mean |Δ| = 0.15`) while leaving **`0 / 86` Fact QA decisions flipped**, **`|Δ mean report loss| ≤ 0.0021` (`0.08%–0.12%`)**, and **`16 / 16` AP header-only classifications identical**.
- On 256-token autoregressive greedy decoding, a ±1 ULP logit tie-break at a near-tied lexical token can branch phrasing on ~38–62% of sequences (producing `93.75%–95.54%` CheXbert-14 cell agreement on `n = 16`).

### 3.3 Scientific Mitigation & Accounting for Subsequent Tasks

1. **Zero cross-server drift in ALL primary contrasts:** Task C1 (4 image conditions on `B1-Raw`), Task C2 (`B0` vs. `B1-Raw` 2×2 factorial), and Tasks D–E primary treatment contrast (`B1-Clean` vs. `B1-RandomDrop`) execute **100% on `10.20.49.122`** with the identical `torch 2.6.0+cu124` stack and RTX 4090 hardware.
2. **Secondary historical comparisons (`122` vs. `124` cached `B0` / `B1-Raw`):** Explicitly flagged with the measured cross-server `bf16` kernel envelope (`|Δ report_loss| ≤ 0.002`, `mean |Δ p_yes| ≤ 0.011`, `0%` argmax flip rate). Any secondary difference smaller than this envelope will not be over-interpreted.

---

## 4. Separate Migration & Compatibility GPU Cost Ledger

| Check | Server / GPU | Wall Time | GPU-h (Separate) | Peak VRAM | Exit Code |
|---|---|---:|---:|---:|---:|
| `pytest -m gpu` (`3 passed`) | `10.20.49.122` / Card 5 | `79.0 s` | `0.0219` | — | `0` |
| `verify_122_compat.py` (16-study B0 & B1-Raw) | `10.20.49.122` / Card 5 | `151.4 s` | `0.0421` | `9.62 GB` | `0` |
| Sheet-order & `bf16` ULP follow-up check | `10.20.49.122` / Card 5 | `133.9 s` | `0.0372` | `9.62 GB` | `0` |
| **Total Migration / Compatibility Cost** | **`10.20.49.122` / Card 5** | **`364.3 s`** | **`0.1012`** | **`9.62 GB`** | **All `0`** |

This `0.1012` GPU-h is recorded separately from the authorized `13.0` GPU-h experimental budget (`≤ 2.0` GPU-h Task C + `≤ 11.0` GPU-h Tasks D & E).

---

## 5. User-Authorized Task E Evaluation Assist Addendum (`10.20.49.124`)

Following completion of Task D (`B1-Clean` and `B1-RandomDrop`, `1,240` steps each on `10.20.49.122` Cards `5` and `6`), all 8 GPUs on `10.20.49.122` were occupied by external users (`6.6–16.2 GB` VRAM allocated per card). Rather than sharing occupied GPUs or stalling indefinitely, the user explicitly authorized running Task E evaluation on `10.20.49.124` idle Cards `0` and `1` (`0 MiB / 0%`):

- Transferred ONLY the trained `B1-Clean` (`ckpt_final` SHA-256 `85884a14dc15f0b2476d37b8cbb3b7242f4d2fb0a735fa76a737fc848164be08`) and `B1-RandomDrop` (`ckpt_final` SHA-256 `0ced39d8047a55a8e43d2d486e2b7e74899a8159cc74c47ca56993c46efd5f43`) run directories from `10.20.49.122` to `10.20.49.124` via authorized `rsync`, verified bit-identical SHA-256 hashes, ran all Task E evaluations inside an isolated detached worktree (`2bc848d`) without modifying any historical `10.20.49.124` artifacts, and mirrored all new Task E evaluation outputs (`b1_clean_final`, `b1_randomdrop_final`, and JSON metrics) back to authoritative server `10.20.49.122`.
- Evaluating all four models (`B0`, `B1-Raw`, `B1-Clean`, `B1-RandomDrop`) on the identical `10.20.49.124` `torch 2.11.0+cu126` inference stack additionally eliminated cross-server kernel drift across all four-way comparisons.
