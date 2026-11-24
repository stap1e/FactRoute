# FactRoute

**Evidence-Aware Supervision Routing for Medical Report Generation** —
research code for the project brief (Phase 0–2 scope: infrastructure +
small-scale correctness, no full-dataset training yet).

Backbone (fixed): `google/medgemma-1.5-4b-it` (Gemma3ForConditionalGeneration,
local weights). Datasets: MIMIC-CXR (main), IU X-Ray (external).

## Setup

```bash
conda activate rg            # host env — verified: torch 2.11.0+cu126,
                             # transformers 5.8.0, peft 0.19.1
cd /home/hongyu/FactRoute
pip install -e .            # or: pip install -r requirements.txt
python scripts/check_env.py # verifies weights/datasets/checkpoints; rc!=0 if missing
```

Machine-specific paths live only in `configs/paths.yaml`.

## Data preparation

```bash
python scripts/prepare_mimic.py          # full manifests (~20 s; official split)
python scripts/prepare_iu.py
python scripts/audit_dataset.py --dataset mimic_cxr
python scripts/extract_facts.py --dataset mimic_cxr --split train   # facts+provenance
python scripts/run_motivation.py m1      # evidence-availability statistics
```

## Baselines

```bash
# B0 zero-shot (frozen), 2-sample smoke:
CUDA_VISIBLE_DEVICES=3 python scripts/evaluate.py -c configs/baselines/b0_zero_shot.yaml \
    --split test --max-samples 2                 # add --clinical for CheXbert F1

# B1 report SFT — Phase-1 tiny overfit (16 studies, loss must drop):
CUDA_VISIBLE_DEVICES=7 python scripts/train.py -c configs/baselines/b1_report_sft.yaml \
    --overfit 16
# full B1 (Phase 3, user approval): drop --overfit; resume with --resume <ckpt_dir>

# B6 language-prior ceiling / B7 fact-only QA SFT: same entry, different -c
```

## Probes & motivation experiments

```bash
python scripts/run_motivation.py m3-features -g 3 --dataset mimic_cxr --limit 60
python scripts/train_probe.py --features outputs/probes/features_mimic_cxr.npz \
    --condition pleural_effusion --layer projected
python scripts/build_result_tables.py && python scripts/plot_results.py
```

## Tests

```bash
python -m pytest -m "not gpu and not real_tokenizer"   # fast CPU suite
python -m pytest -m real_tokenizer                      # chat-template contract
CUDA_VISIBLE_DEVICES=3 python -m pytest -m gpu          # 4B forward + LoRA roundtrip
```

## Layout

`factroute/{data,models,losses,training,evaluation,analysis,routing,utils}`
(package; `routing` is Phase-4-gated), `configs/` (baselines B0–B7,
motivations M1–M5, factroute PLANNED), `scripts/` (thin entries),
`docs/` (protocols, audits, reports), `tests/`, `outputs/` (gitignored).

Status of every module: `docs/go_no_go_report.md`.
Research hypotheses: `docs/research_hypotheses.md`.
Result ledger (frozen table structure, artifact-cited numbers only):
`experiments/RESULTS.md`.
