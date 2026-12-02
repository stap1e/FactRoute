# Phase-2 repository audit

Verified state of FactRoute at the start of the hypothesis-driven task
(2026-11-30), against task HEAD `30a6d1f`. Every statement below was checked by
reading the code or executing a command; statements taken from earlier documents
are marked as such. Section 8 lists what the present task changed.

## 1. Environment and repository state (verified)

* Git: `main` at `30a6d1f`, clean working tree, one worktree, no stashes
  (state at the start of the task; the freeze state is in §9).
* Environment (conda `rg`): python 3.10.20, torch 2.11.0+cu126,
  transformers 5.8.0, peft 0.19.1. Available: pycocoevalcap, radgraph, nltk,
  scikit-learn, scipy. Host: 8 x RTX 4090 24 GB shared with other projects;
  system disk 97 % full, outputs go to `/data`.
* Size: package ~4.3k lines, scripts ~1.2k, tests ~1.6k.
* Tests re-run on 2026-11-30 (before any change): 119 collected — CPU 117
  passed (35 s), real_tokenizer 1 passed, gpu 1 passed (idle card 0). The gpu
  tier covers a real-4B forward, LoRA injection and an adapter save/load
  round trip; it contains **no backward pass**.
* Outputs: the repository's `outputs/` holds pre-review artefacts of 2026-11-24
  (not evidence); the post-review artefacts are under the `outputs_root` of
  `configs/paths.yaml` (2026-11-25) and the review logs under its sibling
  `review/` directory (host paths live only in `configs/paths.yaml`).
* The research specification referenced throughout `docs/` as "spec §N" is not
  in the repository.

## 2. Module inventory at handover (verified by reading the code)

| module | state | evidence |
|---|---|---|
| manifests, split audit, report parser v2, fact extraction + provenance cache, verification candidates | implemented, exercised on real data | 2026-11-25 integration run |
| collator, prefix-verified label masks, `token_type_ids` | implemented, unit-tested | test_collator |
| MedGemma backbone, 7 interfaces, LoRA setting A | implemented, exercised on the real 4B | B0 / B1 smoke runs |
| LoRA settings B / C | code present | B had one real-4B gradient check (review §8.1); C never run |
| single-task trainer, bit-exact resume | implemented, exercised on the real 4B (16-study overfit + resume) | review §8.2 |
| `MultitaskTrainer` (B2/B3/B5) | class only: no run script; `scripts/train.py` refuses `tasks:` configs; no dataset or collator produces the batch keys it consumes (`txt_emb`, `fact_labels`, `fact_mask`, …) | grep |
| verify-head training (B4) | not implemented (raises at construction) | multitask_trainer.py |
| B6 text-only, B7 fact QA | code paths present, never executed | no artefacts |
| NLG + fact metrics | implemented, exercised | B0 n=2 |
| CheXbert clinical metrics | code present, never executed on real data | no artefact |
| RadGraph F1, GREEN | not integrated (package present / absent respectively) | grep |
| grounding metrics | stub that raises | grounding_metrics.py |
| M1, M3 feature extraction + probes | implemented, exercised on 20 studies | artefacts |
| M2, M4, M5 drivers | absent (`run_motivation.py` has `m1`, `m3-features`) | code |
| `analysis/*` (image / oracle interventions, learning dynamics, gradient analysis) | library code, no script calls it | grep |
| `routing/*` (trivial routers, H3 gate statistics) | library code, no script calls it; trainable router absent by design | code |
| `configs/factroute/*.yaml` | 2–3 line placeholders | files |

Scientific status at handover: H1–H4 all open; `experiments/RESULTS.md` empty
by design; only smoke-scale runs exist (B0 n=2, B1 overfit-16, M1 and probes on
20 studies; the probes predicted the majority class).

## 3. Previous fixes (from `docs/independent_code_review.md`, commit `30a6d1f`)

Nine Critical and sixteen Major defects were fixed on 2026-11-25 with 59
regression tests: training forward dropped `token_type_ids` (CR-01), resume
unusable (CR-02), `-1.0` read as negative (CR-03), parser line-wrap false
positives (CR-04), verification negatives (CR-05), multitask trainer could not
step (CR-06), fact/align losses had no gradient path (CR-07), invalid H3 gate
(CR-08), alignment loss identically zero (CR-09), and the Major/Minor items.
This audit did **not** re-execute those real-4B checks; it confirms the test
suite passes and that the fixes are present in the code.

## 4. Data verification (executed in this task)

**MIMIC-CXR** (148,832 studies, one frontal image each; AP 77,777 / PA 71,055):

* Stored labels are the official `mimic-cxr-2.0.0-chexpert.csv` with blanks
  replaced by `0.0`: all studies join, 0 contradicting cells.
* The manifest split is the official record split: train 145,471 / val 1,151 /
  test 2,210 all match `mimic-cxr-2.0.0-split.csv`.
* **Label-semantics defect found:** the code read every stored `0.0` as a
  clinical negative; 1,713,390 of 1,772,315 training zeros (96.7 %) carry no
  labeler polarity at all. A blank official cell is itself a mixture (unmentioned
  or an unrecognised negation). Fixed in task A —
  `docs/fact_label_semantics_audit.md`.

**IU X-ray** (2,955 studies, two images each):

* No explicit-negative label source exists on the host (stored domain
  `{1.0, 0.0}`); every `0.0` is unresolved and masked.
* The split is the de facto split shipped in the annotation (patient-disjoint,
  0 overlaps); it is not an official release and is no longer described as one.
* `views` is a row-level `ViewPosition` copied onto both images ("PA" for all
  5,910); it is not per-image truth.

**Rule parser** against the label sources (automatic check, 4,000 MIMIC train
reports): PRESENT mentions P=0.561 / R=0.485 (reproduces the review figure);
its negated mentions coincide with a labeler negation in 12.5 % of cases. The
human audit required before parser-derived supervision is **PENDING**.

## 5. Missing components and what blocks them

1. Multitask data path and run script (B2/B3/B5) — design decisions on the
   fact-head input, the alignment text side and the verify form.
2. Verify-head training (B4).
3. M2 / M4 / M5 drivers; `analysis/*` and `routing/*` entry points.
4. Trainable router (prohibited until the H3 gate passes).
5. RadGraph F1 and GREEN (two columns of the results table cannot be filled);
   CheXbert never run.
6. The H3 gate's default `min_n=20` is a smoke threshold, not a scientific
   sample size; M4 needs a power analysis.

## 6. Documentation traps at handover

* `docs/go_no_go_report.md`: the tables at the top are pre-review (60 tests,
  resume NOT_RUN, 13.1 %); the Decision section dated 2026-11-25 is current.
* `docs/research_hypotheses.md`: still cites the withdrawn 11/84 (13.1 %) M1
  figure (post-fix: 16/84 = 19.1 %, smoke scale) and the smoke gate parameters.
* `docs/smoke_test_report.md`, `docs/implementation_audit.md`: written before
  the review, carry correction notes.
* `docs/data_protocol.md`: describes the split of both datasets as "official";
  true for MIMIC-CXR (verified here), not for IU X-ray.

## 7. Task document vs repository

* "The handover reports that 119 tests currently pass" — confirmed.
* "Stored labels: 0.0 negative or unmentioned, merged at the source" —
  confirmed and refined: the official table recovers negated mentions, and a
  blank cell is not "unmentioned" (§4).
* "No trainable supervision router has been implemented" — confirmed.
* "The original research specification is reportedly absent" — confirmed; no
  requirement in this audit is reconstructed from it.

## 8. Changes made by this task

Executed commands and the final status table: `docs/phase2_smoke_test_report.md`.
The freeze audit of 2026-12-02: §9. The exact numbers of the 40-study probe
run: `docs/layerwise_probe_40study_smoke_results.md`. The staged Phase-3 plan:
`docs/phase3_experiment_plan.md`.
Protocols: `docs/fact_label_semantics_audit.md`,
`docs/visual_dependency_experiment.md`, `docs/layerwise_probe_protocol.md`,
`docs/supervision_baseline_implementation.md`,
`docs/counterfactual_supervision_protocol.md`,
`docs/independent_factuality_evaluation.md`,
`docs/repair_matrix_and_power_analysis.md`,
`docs/phase3_experiment_plan.md`.

| area | change |
|---|---|
| label semantics | `data.label_sources` + `data.label_semantics`; `ManifestEntry.explicit_labels` joined from the official CheXpert table; stored `0.0` no longer a negative anywhere (fact QA, oracle facts, matched pairs, probe markers, statistics) |
| data | standardized fact question; `data.fact_qa` (class-balanced interleaving), `data.verification`, `data.alignment`, `data.matched_pairs`, `data.streams`, `data.evidence_filter` (M2); `StreamDataset`; `RankCollator` / `AlignCollator` / `StreamCollator`; per-token `loss_weights` |
| models | `candidate_scoring`, `layer_features`, `probing`; backbone: `score_questions` / `answer_scores` / `pooled_embeddings` / `extract_hidden_states`; text-only generation fixed; frozen vision path under `no_grad` in setting A |
| losses | `fact_qa_loss`, `weighted_report_loss`, `ranking_loss`; rectangular `info_nce_loss` with a NaN-free masked sum |
| training | `Trainer(stream_objectives, stream_weights)`, per-stream loss logging, adapter-only snapshots, `training.objectives` |
| evaluation | `visual_dependency` (M0), `fact_conditioned`, `hallucination_taxonomy`, `independent_labels`; sequence-scored B7 readout |
| analysis / routing | `failure_states`, `repair_matrix_analysis` (formal gate, power), `strata`; the old gate's default `min_n = 20` removed (explicit `smoke_min_n`) |
| scripts | new `audit_labels.py`, `check_objectives.py`, `prepare_parser_audit.py`; `run_motivation.py` gained `m0`, `m3-layers`, `factgen`; `train.py` (B2/B4 task lists, `streams:`, M2 report source); `train_probe.py` generalised; `prepare_mimic.py` joins the official tables and writes `label_source_audit.json` |
| configs | `paths.yaml` (+`mimic_official_dir`); B2/B4/B7 rewritten; B3/B5 now `streams:`; new `cf_*`, `efb_*`, `m2_*`; M4/M5 placeholders updated |
| docs corrected | `data_protocol.md` (split provenance, label semantics, parser audit), `research_hypotheses.md` (withdrawn figure, formal gate, H0/H5/H6 added; status lines of H0, H3 and H5 aligned with the executed smokes on 2026-12-02), `README.md`, `architecture.md`, `go_no_go_report.md` |
| not touched | `experiments/RESULTS.md` (still empty by design), source annotation files, the repository's historical `outputs/` |
| freeze audit (2026-12-02) | new `docs/layerwise_probe_40study_smoke_results.md` (exact numbers of the 40-study probe run); `docs/phase2_smoke_test_report.md` §2.1 / §13, this document §9, `docs/phase3_experiment_plan.md` (staged A / B / C) rewritten; host paths removed from the Phase-2 reports; no code change |

## 9. Freeze audit (2026-12-02)

Read-only audit of the working tree; no commit, no push, no deletion.

### 9.1 Git state

| item | result |
|---|---|
| branch / HEAD | `main` at `30a6d1f` (2026-11-25); one worktree; no stash |
| `git status --short` | **95 paths**: 41 tracked files modified (` M`), 54 new (`??`); nothing staged |
| `git diff --stat` | 41 files changed, +2,006 / −313 |
| `git diff --check` | exit 0 — no whitespace errors, no conflict markers |
| new files | 54 text files (`.py` / `.md` / `.yaml`), largest 24,786 bytes: 21 package modules, 3 scripts, 8 tests, 10 configs, 12 docs |
| tests on this exact tree | 222 passed / 0 failed (`docs/phase2_smoke_test_report.md` §2.1) |

### 9.2 What a commit would contain

| area | tracked files modified | new files |
|---|---|---|
| `factroute/` | 20 (data 8, losses 3, training 3, analysis 2, models 1, evaluation 1, routing 1, `constants.py`) | 21 (data 8, evaluation 4, analysis 3, models 3, losses 2, training 1) |
| `scripts/` | 4 (`train.py`, `train_probe.py`, `run_motivation.py`, `prepare_mimic.py`) | 3 (`audit_labels.py`, `check_objectives.py`, `prepare_parser_audit.py`) |
| `tests/` | 3 | 8 |
| `configs/` | 9 (5 baselines, 3 motivations, `paths.yaml`) | 10 (5 baselines, 5 motivations) |
| `docs/` + `README.md` | 5 (4 docs + `README.md`) | 12 |
| **total** | **41** | **54** |

### 9.3 Files that should not be committed

* **None of the 95 paths holds a weight, a cache, clinical data, a
  credential or a binary** (scanned by extension and by pattern: credentials
  0 matches, MIMIC subject ids 0, study / image UUIDs 0).
* **Host paths.** `AGENTS.md` says machine-specific paths live only in
  `configs/paths.yaml`. Found in the change set:
  * `configs/paths.yaml` (tracked): 7 host paths, 6 of them already in HEAD;
    this task adds `mimic_official_dir`. A tracked file that carries host
    paths contradicts "never commit host paths" — a pre-existing condition.
    **Resolved in the Phase 2 freeze commit (2026-12-02):** the file is
    untracked and ignored, the tracked template `configs/paths.example.yaml`
    declares every key in use (`tests/test_config_paths.py`), a missing local
    file is an error naming the template, and the host paths of
    `README.md`, `docs/architecture.md`, `docs/independent_code_review.md`
    and `docs/smoke_test_report.md` were replaced by placeholders. The local
    file itself was not touched; earlier commits in the history still carry
    the old paths (no history rewrite).
  * `README.md` (lines 24, 31) and `docs/architecture.md` (lines 8, 70):
    host paths already in HEAD, not introduced by this task — replaced by
    placeholders in the same commit.
  * Removed during this audit: three host-path lines in
    `docs/phase2_smoke_test_report.md` and this document, and one working
    directory in the new GPU table; both now point at `configs/paths.yaml`.
* **Ignored paths present in the work tree** (not in the change set, not
  deleted): `outputs/` (historical artefacts of 2026-11-24, not evidence),
  `data/raw/`, `data/processed/` (regenerated manifests; gitignored),
  `data/cache/`, `data/manifests/`, `__pycache__/`, `.pytest_cache/`,
  `factroute.egg-info/`.
* `experiments/RESULTS.md`: unchanged, empty by design.

### 9.4 Source annotations are unchanged (READ-ONLY rule)

Every annotation and official table predates the task; no file in the image
or report trees was modified since 2026-11-30 (complete walk). Paths are the
`mimic_root`, `iu_root` and `mimic_official_dir` keys of `configs/paths.yaml`.

| file | bytes | mtime (UTC) | sha1 |
|---|---|---|---|
| Chen MIMIC `annotation.json` | 139,952,351 | 2026-04-23 06:29:15 | `7088d37e629d4d7e…` |
| Chen IU `annotation.json` | 3,351,054 | 2025-12-19 15:59:58 | `ae2153a8b2efee90…` |
| `mimic-cxr-2.0.0-chexpert.csv` | 9,335,780 | 2025-12-12 01:53:23 | `137ba70399eb0277…` |
| `mimic-cxr-2.0.0-split.csv` | 26,024,439 | 2025-12-12 01:52:48 | `301b07a0137ef6fe…` |
| `mimic-cxr-2.0.0-metadata.csv` | 58,052,372 | 2025-12-12 01:53:42 | `0dc289465922d51b…` |

The derived manifest that the label audit certified has sha1 `221efefe…`
(`label_semantics_audit_mimic_cxr.json`).

### 9.5 Commit readiness

* The change set is self-consistent: the 222 tests pass on exactly this
  tree and the 8 stored probes re-fit from their cache with 0 differing
  fields.
* Every Phase-2 artifact records `git_commit: 30a6d1f-dirty` — HEAD plus this
  uncommitted change set. The per-file SHA-256 list of the audited change set
  is `<outputs_root>/metrics/phase2_freeze_manifest_20261202.txt`; use it to
  confirm that what is committed is what was audited.
* Recommended before any Phase-3 run: commit the freeze, so that Phase-3
  `run_meta.json` files carry a clean commit hash instead of `-dirty`. The
  decision and the commit are the user's.
