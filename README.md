# FactRoute

**Evidence-Aware Supervision Routing for Medical Report Generation** —
research code for the project brief (Phase 0–2 scope: infrastructure +
small-scale correctness, no full-dataset training yet).

Hypothesis-driven extension (2026-12-01): label semantics repaired from the
official CheXpert table (`docs/fact_label_semantics_audit.md`), M0 visual
dependency, layer-wise probes, generative fact supervision (B2/B4), shared-
backbone alignment (B3), fixed-weight multitask (B5), M2 evidence filtering,
matched-pair ranking (task F), fact-conditioned generation, the formal H3 gate
and a power plan. Status of every component: `docs/phase2_smoke_test_report.md`;
what may run next: `docs/phase3_experiment_plan.md`. Nothing scientific has
been established; no trainable router exists.

Backbone (fixed): `google/medgemma-1.5-4b-it` (Gemma3ForConditionalGeneration,
local weights). Datasets: MIMIC-CXR (main), IU X-Ray (external).

## Setup

```bash
conda activate rg            # host env — verified: torch 2.11.0+cu126,
                             # transformers 5.8.0, peft 0.19.1
cd FactRoute
cp configs/paths.example.yaml configs/paths.yaml   # machine-local and gitignored: set the host paths
pip install -e .            # or: pip install -r requirements.txt
python scripts/check_env.py # verifies weights/datasets/checkpoints AND that
                             # outputs_root is a big non-system disk; rc!=0 if missing
```

Machine-specific paths live only in `configs/paths.yaml` (gitignored; the
tracked template is `configs/paths.example.yaml`). **All outputs (weights,
checkpoints, caches, metrics, figures) go wherever `outputs_root` /
`figures_root` in that file point — a large data disk, never a nearly full
system disk.**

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

# B6 text-only control (language prior, NOT an upper bound) / B7 fact QA only:
CUDA_VISIBLE_DEVICES=<free> python scripts/train.py -c configs/baselines/b7_fact_only.yaml --overfit 16

# B2 report SFT + generative fact QA (interleaved through the LM):
CUDA_VISIBLE_DEVICES=<free> python scripts/train.py -c configs/baselines/b2_report_fact.yaml --overfit 16
# B4 report + generative verification: same entry, -c configs/baselines/b4_report_verify.yaml
# B3 / B5 / ranking arms declare `streams:` (see docs/supervision_baseline_implementation.md)

# each objective ALONE through forward + backward on the real 4B (gradient flow):
CUDA_VISIBLE_DEVICES=<free> python scripts/check_objectives.py -c configs/baselines/b2_report_fact.yaml --limit 16 --steps 1

# M2 evidence-aware report supervision (arms A-E; rule-based, UNAUDITED -> no science yet):
CUDA_VISIBLE_DEVICES=<free> python scripts/train.py -c configs/motivations/m2_b_evidence_removal.yaml --overfit 16
```

B7 evaluation uses whole-answer sequence scores. Every stream must pass its
isolated check before a multi-stream run. Full training of any baseline is
Phase 3 and needs approval.

## Probes & motivation experiments

```bash
python scripts/run_motivation.py m0 -g 3 --dataset mimic_cxr --split val --limit 4            # visual dependency (task B)
python scripts/run_motivation.py m3-layers -g 3 --dataset mimic_cxr --limit 2 --reports         # layer-wise features (task C)
python scripts/train_probe.py --condition pleural_effusion --feature lm_imageTokens@0.5          # + controls
python scripts/run_motivation.py factgen -g 3 --dataset mimic_cxr --split val --limit 2          # fact-conditioned generation (task G)
python scripts/audit_labels.py --dataset mimic_cxr --parser-audit 4000                           # label + parser audit
python scripts/prepare_parser_audit.py --dataset mimic_cxr --n 100                              # HUMAN audit sample (PENDING)
python scripts/build_result_tables.py && python scripts/plot_results.py
```

Probes report accuracy AND balanced accuracy / majority-class baseline /
ROC-AUC, with PATIENT-grouped out-of-fold predictions on train (MIMIC has
25,326 multi-study patients). M1 numbers carry the rule-parser validity caveat
(P=0.56 / R=0.49 vs the stored labeler for positive mentions).

## Tests

```bash
python -m pytest -m "not gpu and not real_tokenizer"   # CPU suite (see the smoke report for the count)
python -m pytest -m real_tokenizer                      # chat-template contract
CUDA_VISIBLE_DEVICES=<free> python -m pytest -m gpu     # 4B forward + LoRA roundtrip
```

`-g N` and `--gpu N` both pin one card before torch is imported; pick a FREE
card (`nvidia-smi --query-gpu=index,memory.used --format=csv,noheader`).

## Layout

`factroute/{data,models,losses,training,evaluation,analysis,routing,utils}`
(package; `routing` is Phase-4-gated), `configs/` (baselines B0–B7,
motivations M1–M5, factroute PLANNED), `scripts/` (thin entries),
`docs/` (protocols, audits, reports), `tests/`, `outputs/` (gitignored).

Status of every module: `docs/go_no_go_report.md`, and per component after the
hypothesis-driven task: `docs/phase2_smoke_test_report.md` (final status table).
Research hypotheses: `docs/research_hypotheses.md` (H0–H6, all open).
Label semantics: `docs/fact_label_semantics_audit.md`. Protocol documents:
`docs/visual_dependency_experiment.md`, `docs/layerwise_probe_protocol.md`,
`docs/supervision_baseline_implementation.md`, `docs/m2_evidence_filtering.md`,
`docs/counterfactual_supervision_protocol.md`,
`docs/independent_factuality_evaluation.md`,
`docs/repair_matrix_and_power_analysis.md`. Repository audit at handover:
`docs/phase2_repository_audit.md` (freeze audit of 2026-12-02 in §9). Exact
numbers of the 40-study probe plumbing run:
`docs/layerwise_probe_40study_smoke_results.md`.
Result ledger (frozen table structure, artifact-cited numbers only):
`experiments/RESULTS.md`.
Phase 3A pilot (2026-12-02; one seed, one epoch on 20,000 studies; PILOT_ONLY,
no hypothesis tested): `docs/phase3a_preregistration.md` (with addenda),
`docs/phase3a_manifest_audit.md`, `docs/phase3a_training_report.md`,
`docs/phase3a_visual_learning_dynamics.md`,
`docs/phase3a_layerwise_probe_report.md`,
`docs/phase3a_statistical_feasibility.md`; decision:
`docs/phase3a_final_decision.md`. Plans (nothing trained beyond the pilot):
`docs/phase3a_independent_visual_evaluation_plan.md`,
`docs/phase3b_proposed_experiments.md`.
