# Independent factuality evaluation (task H)

Status: the three evaluation levels are separated and instrumented as far as
the local resources allow. **True image-level hallucination reduction is
UNVERIFIED**: no independent image-level annotation exists on this host.
Every fact-level number in this repository is agreement with report-derived
labels read through an unaudited rule parser.

## 1. Three levels

| level | instrument | status here | what it measures |
|---|---|---|---|
| 1 textual agreement | BLEU-1..4, METEOR, ROUGE-L, CIDEr (pycocoevalcap, PTB-tokenised) | available; secondary measure | overlap with the reference text |
| 2 clinical report agreement | CheXbert binarised micro / macro F1 (`--clinical`) | VALIDATED on a 4-study zero-shot run (2026-12-01: exit 0, finite metrics, provenance recorded; n = 4 is a plumbing check) | agreement of CheXbert labels of the generated and the reference report |
| | RadGraph F1 | package and Java on host, checkpoint directory present (`<ckpt_zoo_dir>/radgraph`): integration FEASIBLE with local resources; NOT integrated in this task → metric marked unavailable | entity / relation overlap with the reference report |
| | GREEN | BLOCKED: not installed (`fairy` / `green_score` absent); its evaluator model would be downloaded — not done without approval | LLM-judged clinical errors |
| 3 independent visual factuality | interface in `evaluation.independent_labels.py` | UNAVAILABLE: no independent annotation is declared in `configs/paths.yaml` | statements vs labels produced independently of the report |

Levels 1–2 are reference-based agreement metrics. They are not independent
image-truth metrics and are never reported as such.

## 2. Level 3 interface

`IndependentAnnotation(study_id, dataset, source, labels{observation:
present|absent|uncertain|unknown}, views, provenance)`; `load_independent_labels`
(JSON / JSONL); `view_compatible` — an annotation applies only when its views
equal the views of the images actually supplied, otherwise it is skipped and
counted; `evaluate_statements` / `evaluate_reports` — unknown and unannotated
observations are *unverifiable*, never correct or wrong; `assert_evaluation_only`
— these labels are never used for training. Adding an approved local file is a
`paths.yaml` key (`independent_labels_<dataset>`); until then
`availability()` reports UNAVAILABLE and that image-level hallucination
reduction remains unverified.

## 3. Hallucination taxonomy (`evaluation.hallucination_taxonomy`)

Reported separately, and only what the instrument can measure:

| category | operational definition | measurable here |
|---|---|---|
| false positive finding | asserted present, reference says explicitly absent | yes |
| incorrect negated finding | asserted absent, reference says present | yes |
| incorrect anatomical location | — | no (no location annotation) |
| incorrect laterality | — | no |
| incorrect severity / attribute | — | no |
| unsupported historical comparison | a generated sentence about change / comparison: the input holds no prior image | yes (keyword rule) |
| unsupported clinical-history claim | a generated sentence about history: the input holds no clinical context | yes (keyword rule) |
| unsupported diagnostic certainty | — | no |
| clinically relevant omission | present in the reference, not asserted | yes |

No single "hallucination rate" is produced. Statements about observations with
an unknown reference label are counted as `unverifiable`. Counts travel with
the number of generated statements: a model that says less hallucinates less
by construction.

## 4. Required safeguards

Every factuality number is reported together with finding recall, omission
rate, report length, abstention (fewer than 5 words or no stated finding) and
uncertainty behaviour (`fact_conditioned.safeguard_metrics`,
`visual_dependency.report_metrics`, `factqa_metrics.abstention_rate`). A shorter
or nearly empty report is never a better method because it contains fewer
false positives.

## 5. Instrument audit — the rule parser (PENDING human review)

Automatic check against the label sources on 4,000 MIMIC train reports
(`scripts/audit_labels.py --parser-audit 4000`):

| check | TP | FP | FN | precision | recall |
|---|---|---|---|---|---|
| PRESENT mentions vs positive labels | 3,084 | 2,410 | 3,273 | 0.561 | 0.485 |
| negated mentions vs explicit negatives | 985 | 6,917 | 572 | 0.125 | 0.633 |

These reproduce the review's P=0.56 / R=0.49 (positive mentions) and add that
the parser's negation cue and the labeler's negation rarely agree. Neither is a
human audit. The values are treated as a reported historical / automatic
check, not as independently verified validity.

**Audit sample prepared, not filled.** `scripts/prepare_parser_audit.py`
drew 100 mentions from 4,000 train reports, stratified by parser polarity ×
mention status (50 negated, 40 present, 10 uncertain; seed 2026), into
`<outputs_root>/parser_audit/parser_audit_sample_seed2026.csv` with EMPTY
reviewer columns (polarity, mention status, evidence required, span ok,
notes). Status: **PENDING**. `--score <csv>` computes the parser's precision
against the reviewer once filled; an unfinished sheet is reported as PENDING
and nothing is scored. No annotation was simulated. Until the audit is done,
scientific claims that rest on parser output (M1, M2, fact metrics, the
hallucination taxonomy, candidate failure states) are restricted accordingly.

## 6. Fact-level metrics in use

* `fact_metrics`: report-vs-reference agreement; the positive-scope rates
  (`positive_omission_rate`, `unsupported_positive_rate`,
  `contradicted_positive_rate`) are the recommended ones; the any-polarity
  rates count negations and are kept for continuity only.
* `fact_prediction_metrics` (B7): judgement-level P/R/F1 over YES / NO /
  UNCERTAIN on eligible cells, with the classes without support listed.
* MIMIC-CXR may be part of the backbone's pre-training data; IU X-ray is the
  external set (not listed publicly; proprietary exposure unknowable).

## 7. Reproduce

```bash
python scripts/audit_labels.py --dataset mimic_cxr --parser-audit 4000
python scripts/prepare_parser_audit.py --dataset mimic_cxr --studies 4000 --n 100
python scripts/prepare_parser_audit.py --score <filled csv>
python scripts/evaluate.py -c configs/baselines/b0_zero_shot.yaml --split val --max-samples 4 --clinical
```

## 7.1 CheXbert validation run

`evaluate.py -c configs/baselines/b0_zero_shot.yaml --split val --max-samples 4
--clinical`, card 7, exit 0 (artifact
`<outputs_root>/mimic_cxr/b0_zero_shot/seed2026/20261201-153913/`): 17
conditions present in generated or reference reports over the 4 studies;
macro F1 0.571, micro F1 0.941 (per-condition F1 from 0.0 to 1.0), provenance
`stanford/chexbert/chexbert.pth` + `bert-base-uncased`, vendored model
definition unchanged. NLG metrics complete (`unavailable: []`). The run also
exposed and fixed a regression in batched generation (batch size 4: the image
list must stay nested).

## 8. Not done

* CheXbert at scale (validation run only), RadGraph integration, GREEN (blocked).
* Any independent image-level evaluation.
* The human parser audit (the sample is waiting for a qualified reviewer).
