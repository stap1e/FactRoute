# FactRoute — Server `10.20.49.122` Readiness Report (Task A Preflight Gate)

**Execution Host:** `10.20.49.122` (`nudt`, Linux `5.4.0-216-generic` `x86_64`)  
**Previous Reference Server:** `10.20.49.124` (read-only historical source; no new experiments launched there)  
**Target Git Revision:** `b1e904a97c5cc757d58ac7449906b80deec1cf06` (`main`)  
**Preflight Verdict:** Initial audit identified missing datasets/weights/artifacts and an outdated `rg` Transformers/PEFT stack; all mandatory blockers were resolved via authorized server-to-server transfer and package alignment, and **all 13 readiness checks now `PASS`** for MIMIC-CXR Phase 3A++ execution.

---

## 1. Repository, Hardware & Runtime Environment (Task A1)

| Dimension | Previous Server (`10.20.49.124`) | New Server (`10.20.49.122`) — Initial | New Server (`10.20.49.122`) — Post-Resolution | Compatibility Note |
|---|---|---|---|---|
| Hostname / Kernel | `10.20.49.124` | `nudt` (`5.4.0-216-generic`) | `nudt` (`5.4.0-216-generic`) | Verified via authorized SSH |
| Repository HEAD | `b1e904a` (`main`, clean) | `e00103f` (`main`, clean, 1 commit behind) | `b1e904a` (`main`, clean; isolated detached worktree) | Fast-forwarded via Git bundle; zero destructive ops |
| Machine config (`configs/paths.yaml`) | Present (gitignored) | `MISSING` | Created (gitignored; writable paths on `/data` volume) | Tracked `configs/paths.example.yaml` preserved |
| Disk free (`/` vs. data volume) | Large data volume | `/` `9.7 GB` free (**98% used**); `/data` **`7.3 TB` free** | All outputs, models, caches, worktree, `TMPDIR` under data volume | Avoids root disk exhaustion |
| GPUs | 8× RTX 4090 (24,564 MiB) | 8× RTX 4090 (24,564 MiB); **Cards 5, 6, 7 idle (`1 MiB`, `0%`)** | Cards 5, 6, 7 dedicated (1 task/GPU, max 2 concurrent); Cards 0–4 untouched | Same Ada Lovelace GPU architecture |
| NVIDIA Driver / Max CUDA | `580.95.05` / CUDA `13.0` | `550.135` / **CUDA `12.4`** | `550.135` / **CUDA `12.4`** | Driver caps native CUDA runtime at 12.4 |
| Conda `rg` Python | `3.10.20` | `3.10.20` (zero running processes using `rg`) | `3.10.20` | Exact match |
| PyTorch / CUDA build | `2.11.0+cu126` (`12.6`) | `2.6.0+cu124` (`12.4`) | `2.6.0+cu124` (`12.4`, bf16 & SDPA verified on Card 5) | Retained native `cu124` for driver `550.135`; cross-server numerical bounds verified in Task B |
| `transformers` / `tokenizers` | `5.8.0` / `0.22.2` | `4.30.0` / `0.13.3` (**INCOMPATIBLE** with Gemma 3) | **`5.8.0` / `0.22.2`** | Exact match to `10.20.49.124` |
| `peft` / `accelerate` / `safetensors` | `0.19.1` / `1.13.0` / `0.7.0` | `MISSING` / `MISSING` / `0.7.0` | **`0.19.1` / `1.13.0` / `0.7.0`** | Exact match to `10.20.49.124` |
| `numpy` / `scipy` / `sklearn` / `pytest` | `2.2.6` / `1.15.3` / `1.7.2` / `9.1.1` | `2.2.6` / `1.15.3` / `1.7.2` / `MISSING` | **`2.2.6` / `1.15.3` / `1.7.2` / `9.1.1`** | Exact match to `10.20.49.124` |

Other host Conda environments (`ecai`, `evodecomp_r5`, `otsurv`, `test1`, `toolsandbox`, `pytorch0`, `pytorch2`) were inspected read-only and left untouched. No other project's GPU or CPU process was affected.

---

## 2. Dataset Completeness Audit (Task A2)

### 2.1 MIMIC-CXR

- **Initial state on `10.20.49.122`:** `<mimic_root>/annotation.json` and `<mimic_root>/mimic_cxr_jpg` existed as **broken symlinks** pointing to a missing `<mimic_official_dir>` directory; zero MIMIC-CXR `.jpg` files and zero official `mimic-cxr-2.0.0-*.csv` tables were present on disk (`MISSING`).
- **Authorized resolution:** Transferred source annotations (`mimic_annotation.json`), official MIMIC-CXR tables (`mimic-cxr-2.0.0-{chexpert,split,metadata,negbio}.csv`, `SHA256SUMS.txt`, `LICENSE.txt`, `README`), and all **23,361 authorized MIMIC-CXR images (`41.36 GB`)** covering **100%** of the pilot (`20,000`), validation (`1,151`), and test (`2,210`, filesystem/manifest check only) populations from `10.20.49.124` via the authorized server-to-server SSH sync channel, healing both existing symlinks without modifying paths or source annotations. The remaining `125,471` non-pilot training images (not used in any authorized Phase 3A/3A+/3A++ run; full-dataset training is under Hard Stop) were intentionally not mirrored (~`222 GB` saved).
- **Fresh manifest generation & bit-exact reproducibility:** Executed `scripts/prepare_mimic.py` freshly on `10.20.49.122` (`exit 0`, `148,832` studies). Both `train.jsonl` (`5c724206f64be564…`) and `val.jsonl` (`d411a721e05e8a63…`) matched `10.20.49.124` **bit-for-bit**; `explicit-negative` coverage was `148,832 / 148,832` (`0` contradicting cells), official split agreement was `148,832 / 148,832` (`all_match = True`), and `patient_disjoint = True` (`0` patient overlap across `train`/`val`/`test`).

| Population / Split | Studies (Unique) | Unique Patients | Empty Reports | Image Files Checked | Missing / Empty | Total Size (GB) | Deterministic Decode Audit (`seed=2026`) |
|---|---:|---:|---:|---:|---:|---:|---|
| Full MIMIC-CXR `train` manifest | 145,471 (145,471) | 58,595 | 0 | — *(20k pilot mirrored)* | — | — | — |
| **Pilot train `20k` (`7cc29c00…`)** | **20,000** (20,000) | 8,094 | 0 | **20,000 / 20,000** | **0 / 0** | 35.403 | **200 / 200 passed (`0` failed)** |
| **`B1-Clean` manifest (`7db744ff…`)** | **19,842** (19,842) | 8,080 | 0 | **19,842 / 19,842** | **0 / 0** | 35.132 | Covered by pilot superset |
| **`B1-RandomDrop` manifest (`35310080…`)** | **19,842** (19,842) | 8,073 | 0 | **19,842 / 19,842** | **0 / 0** | 35.113 | Covered by pilot superset |
| **Full `val` (`d411a721…`)** | **1,151** (1,151) | 448 | 0 | **1,151 / 1,151** | **0 / 0** | 2.050 | **100 / 100 passed (`0` failed)** |
| **Val sheet (`ba794c35…`, 1,131 + 15 refs)** | **1,131** (+15 refs) | 448 (val) | 0 | **1,146 / 1,146** | **0 / 0** | 2.042 | Covered by full val |
| **Panel C1 (`3944f1cc…`, HO-96 + partners)** | **96** (53 pts) | 53 | 0 | **220 / 220** | **0 / 0** | 0.411 | Covered by full val |
| **Panel C2 (`7882b569…`, 52 pairs + nat err)** | **52 pairs** (74 pair pts) | 94 panel pts | 0 | **119 / 119** | **0 / 0** | 0.201 | Covered by full val |
| `test` *(filesystem/manifest integrity ONLY)* | 2,210 (2,210) | 285 | 0 | **2,210 / 2,210** | **0 / 0** | 3.906 | **50 / 50 passed (`0` failed)** *(zero model eval)* |

- **Patient-level split separation:** `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`.
- **Diagnostic panel separation:** `C1 (ho_96, 53 patients) ∩ C2 (52 matched pairs, 74 patients) = 0`.

### 2.2 IU X-Ray (Verified Separately)

IU X-ray was already present on `10.20.49.122` and required no transfer:
- **Source annotation SHA-256:** `df38b4f0eaad325edad010f78ac41de18ca45a2eb7d273de9c161a8d7df17ac5` (**bit-identical to `10.20.49.124`**).
- **Split counts & patients:** `train = 2,069 / 2,069`, `val = 296 / 296`, `test = 590 / 590` (`0` patient overlap across all split pairs).
- **Image integrity:** **`5,910 / 5,910` referenced images exist** (`0` missing, `0` empty, `1.084 GB`); deterministic decode sample (`seed = 2026`): **`50 / 50` passed (`0` failed)**.

---

## 3. Model & Historical Artifact Verification (Task A3)

| Artifact | Verification Hash (SHA-256 unless noted) | Initial on `122` | Post-Resolution on `122` |
|---|---|---|---|
| MedGemma 1.5-4B-IT `config.json` | SHA-1 `e7fd455ed9ac13bd8f081a11e6ff8ff2356f0fda`; SHA-256 `300c724c…` | `MISSING` | `PASS` (all 15 files match `124` `model_files_sha256.json`) |
| MedGemma safetensors shards (`1/2`, `2/2`) | `5e4c75b0ef1fb009…` (`4.96 GB`), `958e39df78c35ddb…` (`3.64 GB`) | `MISSING` | `PASS` (bit-identical) |
| CheXbert (`chexbert.pth` + `bert-base-uncased`) | `6550703c92d640e1…`, `7160e1553ad2ca51…`, `097417381d6c7230…` | `PASS` | `PASS` (already bit-identical) |
| B1-Raw `ckpt_step313` (`119,280,712 B`) | SHA-256 `6f47a9db66d5c31b…` (SHA-1 `fa43d1cfb8ee1c42`) | `MISSING` | `PASS` (transferred; NOT retrained) |
| B1-Raw `ckpt_step625` (`119,280,712 B`) | SHA-256 `d17ac3c86e646671…` (SHA-1 `f01f3883198065b2`) | `MISSING` | `PASS` (transferred; NOT retrained) |
| B1-Raw `ckpt_step938` (`119,280,712 B`) | SHA-256 `29cbbe06c3ab2f77…` (SHA-1 `46384e13635dde27`) | `MISSING` | `PASS` (transferred; NOT retrained) |
| B1-Raw `ckpt_final` / `step1250` (`119,280,712 B`) | SHA-256 `09b5e9e46380760b…` (SHA-1 `b022b3d120d9dadd`) | `MISSING` | `PASS` (transferred; NOT retrained) |
| MIMIC-CXR `annotation.json` | `0985980799369f91e9af8bc6137cb2be970f6fafe5aaa2b3106abf9168c6ba5f` | `MISSING` | `PASS` (bit-identical) |
| Official `mimic-cxr-2.0.0-{chexpert,split,metadata}.csv` | `efb1eac7…`, `1fb1d596…`, `bffbd01c…` | `MISSING` | `PASS` (bit-identical) |
| Validation sheet (`mimic_cxr_val_sheet.json`) | Canonical `sheet_sha256` `ba794c35d97c799c…5ee601` (raw `21738e1e…`) | `MISSING` | `PASS` (canonical & raw match `124`) |
| `pilot_train_20k_seed2026.jsonl` | `7cc29c0065b9a1f7393d64a0e30a9831a4524990ea1fb160fdbce8d0f943cda1` | `MISSING` | `PASS` (bit-identical) |
| `pilot_train_20k_b1_clean_seed2026.jsonl` | `7db744ff076850839e01d310fe403201a1e26187263bbaa14530da8ad347334f` | `MISSING` | `PASS` (bit-identical) |
| `pilot_train_20k_b1_randomdrop_seed2026.jsonl` | `353100805bd0597ec84345e1709cfb40122d66ed95c8b7d99f1354a2726e43a1` | `MISSING` | `PASS` (bit-identical) |
| `task_d1_ho96_panel.json` | `3944f1cc54c5a9529f8eb0b4f661d936096d492a10489740ebd4d28f77e7c69b` | `MISSING` | `PASS` (bit-identical) |
| `task_d2_indep_2x2_panel.json` | `7882b569b3efc763dd63da94025807e96953fe08f5049fb3f0c88674c4132844` | `MISSING` | `PASS` (bit-identical) |
| Historical Phase 3A/3A+/3A++ evals & cache | `phase3a/` (`63.3 MB`), `phase3a_plus/` (`0.8 MB`), `phase3a_pp/` (`7.3 MB`), `cache/` (`46.6 MB`) | `MISSING` | `PASS` (transferred verbatim) |

---

## 4. Preflight Readiness Table (Task A4)

| Component | Expected | Actual (Initial → Post-Resolution) | Status | Required action |
|---|---|---|---|---|
| Repository | Clean Git repo at `b1e904a` + `AGENTS.md` + local `configs/paths.yaml` | `e00103f`, no `paths.yaml` → **`b1e904a`, clean, `paths.yaml` set, isolated worktree created** | **PASS** *(was `INCOMPATIBLE`)* | Completed: bundle fast-forward + `paths.yaml` |
| Runtime environment | `rg` env (`py 3.10`, CUDA torch, `transformers 5.8.0`, `peft 0.19.1`, `pytest 9.1.1`) | `torch 2.6.0+cu124`, `tf 4.30.0`, `peft`/`pytest` missing → **`torch 2.6.0+cu124` + `tf 5.8.0`, `peft 0.19.1`, `accelerate 1.13.0`, `pytest 9.1.1`** | **PASS** *(was `INCOMPATIBLE`)* | Completed; document `cu124` vs `cu126` in Task B |
| GPU compatibility | Idle RTX 4090 24 GB GPUs (1 task/GPU, max 2 concurrent) | 8× RTX 4090 (driver `550.135`, CUDA `12.4`); **Cards 5, 6, 7 idle (`1 MiB`, `0%`)**; Cards 0–4 occupied | **PASS** | Check `nvidia-smi` before every launch; use idle Cards 5–6 only |
| MIMIC-CXR | Source annotations, official CSVs, and 100% images for pilot/val/panels (+ test integrity) | Broken symlinks, `0` images → **23,361/23,361 images (`41.36 GB`), `0` missing/empty, `350/350` decodes OK** | **PASS** *(was `MISSING`)* | Completed via authorized `124 → 122` sync |
| IU X-ray | Source annotation (`df38b4f0…`) + images (non-blocking if incomplete) | Present bit-identical (`df38b4f0…`), `5,910/5,910` images, `0` patient overlap, `50/50` decodes OK | **PASS** | None |
| Source annotations | MIMIC `09859807…`, official CheXpert/split/metadata CSVs, IU `df38b4f0…` | MIMIC broken symlink → **All 5 hashes verified bit-identical to `124`** | **PASS** *(was `MISSING`)* | Completed via authorized `124 → 122` sync |
| Pilot manifests | `pilot_20k` (`7cc29c00…`), `B1-Clean` (`7db744ff…`), `B1-RandomDrop` (`35310080…`) | Missing → **All 3 present, exact SHA-256 verified, 100% image existence** | **PASS** *(was `MISSING`)* | Completed via authorized `124 → 122` sync |
| Validation population | `val.jsonl` (`d411a721…`, 1,151) + `mimic_cxr_val_sheet.json` (`ba794c35…`, 1,131) | Missing → **Regenerated `val.jsonl` bit-identical (`d411a721…`); canonical sheet `ba794c35…` verified** | **PASS** *(was `MISSING`)* | Completed (`prepare_mimic.py` + sync) |
| Diagnostic panels | `task_d1_ho96_panel.json` (`3944f1cc…`) & `task_d2_indep_2x2_panel.json` (`7882b569…`) | Missing → **Exact SHA-256 verified, `0` patient overlap, 100% images on disk** | **PASS** *(was `MISSING`)* | Completed via authorized `124 → 122` sync |
| MedGemma | MedGemma 1.5-4B-IT (`config.json` SHA-1 `e7fd455e…`, shards `5e4c75b0…`, `958e39df…`) | Missing → **All 15 files (`8.64 GB`) verified bit-identical to `124`** | **PASS** *(was `MISSING`)* | Completed via authorized `124 → 122` sync |
| B1-Raw checkpoints | Steps `313, 625, 938, 1250` (`ckpt_final`) transferred without retraining | Missing → **All 4 adapters (`119,280,712 B` each) verified bit-identical (`fa43d1cf…`, `f01f3883…`, `46384e13…`, `b022b3d1…`)** | **PASS** *(was `MISSING`)* | Completed via authorized `124 → 122` sync |
| CheXbert | `chexbert.pth` (`6550703c…`) + `bert-base-uncased` (`7160e155…`, `09741738…`) | Already present on `122`, bit-identical to `124` | **PASS** | None |
| Historical artifacts | Phase 3A/3A+/3A++ evals (`step0000`–`step1250`), metrics, prediction caches | Missing → **All transferred (`118 MB`) and verified readable** | **PASS** *(was `MISSING`)* | Completed via authorized `124 → 122` sync |

**Preflight Decision:** **`PASS`** — authorized to proceed to Task B regression & cross-server equivalence verification, and subsequently Tasks C, D, and E.
