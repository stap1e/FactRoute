# M2 — evidence-aware report supervision (task E, H1)

Status: arms A–E IMPLEMENTED and unit-tested (`tests/test_evidence_filter.py`,
9 tests); a real-data survey of what the arms do is on record (§3); bounded
training smokes ran (§5.1). Scientific use is BLOCKED until the human audit
of the rule parser (sample drawn, PENDING). No result supports or refutes H1.

## 1. Hypothesis and arms

H1: supervising statements whose required evidence is unavailable may push the
model toward language priors; evidence-aware filtering should reduce
unsupported statements while keeping the information the input supports.

| arm | config | target text |
|---|---|---|
| A_raw | every report config without `report_source` (B1) | findings as stored (hard line breaks) |
| A_original | `motivations/m2_a_original.yaml` | all sentences re-joined with single spaces — the reference every removal arm is compared with, so whitespace normalisation is never confounded with filtering |
| B | `m2_b_evidence_removal.yaml` | COMPARISON-ONLY sentences removed |
| C | `m2_c_random_removal.yaml` | as many FACT-BEARING sentences removed at random (sentence budget of arm B, seed-drawn) |
| D | `m2_d_prior_only.yaml` | comparison-only sentences with a change / comparison cue removed (history cues kept) |
| E | `m2_e_token_masking.yaml` | text unchanged; tokens of the removed sentences get loss weight 0 — BLOCKED unless `--allow-unaudited-spans` |

Primary loss: `L_report = − Σ_t w_t log p(r_t | I, r_<t) / Σ_t w_t` with weights
available 1, clearly unavailable 0, unknown 1 (`losses.weighted_report_loss`;
weights are located by re-tokenising the target and verified against the
encoding).

## 2. Why removal stops at comparison-only sentences

A mention asserts something about a finding on the CURRENT image ("...are
unchanged", "...has improved", "known ..."): that claim's evidence is available
even when the same sentence adds a comparison or history claim whose evidence
is not. The keyword rules cannot split the two claims inside a sentence. A
first whole-sentence rule ("remove every sentence whose facts need prior /
clinical evidence") was surveyed on real data and rejected: on 4,000 train
reports it removed 2,704 sentences and with them 826 present support-device
mentions, 489 lung-opacity, 479 pleural-effusion, 288 atelectasis — available
clinical facts, which the task document requires to be preserved.

The implemented rule keeps every sentence that has an observation (`mixed` when
a cue is present) and removes only sentences with a cue and NO observation
(`comparison_only`). Consequence, stated plainly: **at sentence granularity the
evidence-aware arm cannot touch the comparison content of finding-bearing
sentences**; that needs clause-level token masking (arm E), which is blocked
until spans are reliable.

| sentence class | cue (change / history) | observations | arm B / D |
|---|---|---|---|
| `no_fact` | no | none | kept |
| `available_or_unknown` | no | ≥ 1 | kept |
| `comparison_only` | yes | none | removed (D: change cues only) |
| `mixed` | yes | ≥ 1 | kept, counted |

## 3. Real-data survey (4,000 MIMIC train reports, rule-based, unaudited)

Artifact `<outputs_root>/metrics/m2_transform_survey_4000_train.json`:

| quantity | value |
|---|---|
| sentences | 21,465: no_fact 8,589, available 8,316, comparison_only 1,856, mixed 2,704 |
| comparison-only cues | change / comparison 1,585; history 271 |
| arm B | removes 1,856 sentences (20,023 of 200,817 tokens) in 1,445 of 4,000 studies; 2,704 mixed sentences kept; **0 present mentions dropped** |
| arm D | removes 1,585 sentences (16,950 tokens); 0 present mentions dropped |
| arm C | same sentence budget (1,754 removable fact-bearing sentences available): 19,006 tokens; drops 476 support-device, 159 pleural-effusion, 155 lung-opacity, 141 atelectasis present mentions |

So arms B and C are not token-identical (20,023 vs 19,006 tokens here) and,
by construction, differ in what they remove (B removes no finding, C removes
only findings). Both counts are written to `report_source_audit.json` of every
run; a comparison must report them.

## 4. What every transformation records

`report_source_audit.json` next to the run: removed and retained sentences,
removed / retained token counts, the disease distribution before and after,
the evidence cue per removed sentence, the original and transformed target
identifiers, the parser version, and the flags of the arm. Arm E carries the
flag that masked text remains visible to later teacher-forced tokens.

## 5. Reproduce

```bash
python scripts/train.py -c configs/motivations/m2_b_evidence_removal.yaml --overfit 16   # smoke
python scripts/train.py -c configs/motivations/m2_e_token_masking.yaml --overfit 4 \
    --allow-unaudited-spans                                                             # plumbing only
```

The report stream of a counterfactual arm can use an M2 arm as well
(`streams.report.source: B`, `configs/baselines/efb_*.yaml`).

## 5.1 Executed (2026-12-01)

* Arm B, `--overfit 16` (card 2): 16 report instances, 48 steps, loss
  3.079 → 0.212; the audit records 9 comparison-only sentences removed in 7
  studies, 10 mixed sentences kept, 0 findings dropped.
* Arm E without the opt-in, `--overfit 4`: refused with the BLOCKED message
  before any step (as required).
* Arm E plumbing with the opt-in, `--overfit 8` (card 7): 24 steps, loss
  2.624 → 0.409; 1 study with 2 masked sentences (35 masked tokens) — the
  weights were located with the real tokenizer and trained. With the real
  tokenizer on 64 train studies every removable sentence round-trips (20
  studies, 344 masked tokens, 0 blocked).

## 6. Not done

* The human parser audit (blocks scientific use).
* Clause-level spans for masking the comparison part of mixed sentences.
* Any training run beyond the smoke.
