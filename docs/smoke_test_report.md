# Smoke test report — real commands, real logs, real numbers

All commands below were executed on the host (conda env `rg`) on 2026-11-24.
GPU discipline: smoke runs used free cards (3 and 7) only; other projects'
cards were never touched.

## 1. Environment audit

```
python scripts/check_env.py          # -> outputs/logs/environment.json
```
Result: **all 7 required assets OK** (MedGemma weights, MIMIC/IU annotations
+ images, CheXbert checkpoint, bert-base-uncased), pycocoevalcap available,
radgraph package available (integration NOT_RUN). GPUs: 8× RTX 4090 24 GB.

## 2. Tests

```
python -m pytest -m "not gpu and not real_tokenizer"   # 58 passed
python -m pytest -m real_tokenizer                      # 1 passed
CUDA_VISIBLE_DEVICES=3 python -m pytest -m gpu          # 1 passed
```
Total 60 passed / 0 failed / 0 not-run (of the implemented suite).
Two failures were found and FIXED during development (see §6).

## 3. Manifests + audit (full, not sampled)

```
python scripts/prepare_mimic.py     # 148,832 studies in 19.7 s
python scripts/prepare_iu.py        # 2,955 studies in 2.0 s
python scripts/audit_dataset.py --dataset mimic_cxr
```
MIMIC 145,471/1,151/2,210 studies (58,595/448/285 patients, **disjoint ✓**);
IU 2,069/296/590 (disjoint ✓). Source format fact: **exactly 1 image per
study** (image-count distribution {1: 148832}).

## 4. B0 zero-shot smoke (2 samples each)

```
CUDA_VISIBLE_DEVICES=3 python scripts/evaluate.py -c configs/baselines/b0_zero_shot.yaml --split test --max-samples 2
CUDA_VISIBLE_DEVICES=3 python scripts/evaluate.py -c configs/baselines/b0_zero_shot_iu.yaml --split test --max-samples 2
```
MIMIC: 4.2 s total (2.09 s/report). BLEU-4 0.0 / ROUGE-L 0.082 / CIDEr 0.013
(n=2 — plumbing check only, NOT a research number). Fact agreement: condition
F1 0.615, omission 0.429, unsupported 0.333. **METEOR: unavailable** — the
java stdio protocol errored (`Error: specify SCORE or EVAL or SING`);
recorded verbatim in final_metrics.json, NOT faked (works standalone;
in-script flakiness is a Phase-3 fix item). IU: completed, artifacts under
`outputs/iu_xray/b0_zero_shot/seed2026/`.

## 5. B1 tiny overfit (16 studies — plumbing proof, not research evidence)

```
CUDA_VISIBLE_DEVICES=7 python scripts/train.py -c configs/baselines/b1_report_sft.yaml --overfit 16
```
LoRA Setting A: **29,802,496 / 4,329,881,968 trainable (0.688%)**, vision
frozen (asserted at load). 48 optimizer steps in ~35 s, loss
**2.762 → 0.242–0.464**, peak GPU **10,236 MB**.
`ckpt_final/trainer_state.pt` verified: step 48 + optimizer + full RNG state
(cuda/numpy/python/torch). Resume-identity check (logits_fingerprint before
vs after resume on the 4B): **NOT_RUN** — smoke budget; command exists
(`factroute/training/checkpoint.py`), scheduled as Phase-3 item.

## 6. Failures found and fixed during this round

| symptom | root cause | fix |
|---|---|---|
| collator tests failed (boundary drift) | fake processor expanded image placeholders differently on the two tokenisation paths | both paths expand via `full_image_sequence` (mirrors real processor) |
| introspection RuntimeError after LoRA | `getattr(model, "model")` one level short after PEFT wrap | recursive `.model`-chain walk, direct module refs |
| `processor(images=...)` TypeError | Gemma3 processor requires `text` | pass `text=["<start_of_image>"]` |
| metrics hang (first B0 run, killed at 18 min — own process) | METEOR java stdio pipe died silently | per-metric alarm timeout + honest `unavailable` |
| M1 CSV KeyError | fieldnames from first row only | union of all keys |

## 7. M1 + M3 correctness runs (small-scale by design)

```
python scripts/extract_facts.py --dataset mimic_cxr --split train --limit 20
python scripts/run_motivation.py m1
CUDA_VISIBLE_DEVICES=3 python scripts/run_motivation.py m3-features --limit 60
python scripts/train_probe.py --features outputs/probes/features_mimic_cxr.npz --condition pleural_effusion --layer projected
```
M1 (20 studies): 280 label facts + 84 mention facts; **11/84 mentions are
prior_image/unavailable (13.1%)** — the H1 signal shape (full-set number is
a Phase-3 run). M3 (60/split): linear probes on frozen projected features —
pleural_effusion test acc 0.860 (OOF 0.883), cardiomegaly 0.746 (OOF 0.950,
val 0.797 — the OOF/val gap on cardiomegaly is exactly why OOF guards exist).
Smoke numbers only.
