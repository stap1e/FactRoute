# Repair matrix and power analysis (task I, M4 / H3 gate)

Status: the analysis infrastructure is IMPLEMENTED and unit-tested
(`tests/test_repair_matrix_analysis.py`); a power planning table was computed
(`<outputs_root>/metrics/m4_power_plan.json`). No multi-arm training was run
(formal M4 is Phase 3). The formal gate is NOT evaluated on real transitions
and has not passed.

## 1. Design

* **One starting checkpoint for every arm**; the candidate state of each fact
  is assigned once on that checkpoint and kept fixed for the primary analysis.
  `check_common_pretreatment` refuses records whose pre-treatment state or
  outcome differs between arms, and facts not measured under every arm.
* Supervision types compared: report SFT, fact QA, image–fact alignment,
  fact verification, matched-pair ranking (each = one arm).
* Equivalent-budget comparison: every arm is compared with the report-SFT arm
  at the same optimizer updates / eligible facts / trainable scope
  (`evaluation.fairness`, `run_meta.json` exposure in instances and image units).

## 2. Estimands (per state s, arm a)

| quantity | definition | population |
|---|---|---|
| repair R(s,a) | P(correct_after \| wrong_before, s, a) | initially WRONG facts |
| damage D(s,a) | P(wrong_after \| right_before, s, a) | the SEPARATE initially-RIGHT population — never computed on the wrong one |
| utility U(s,a) | R − η·D (η = 0.5 by default) | both |
| NetRepair | (wrong→correct − correct→wrong) / eligible facts of the cell | all eligible facts of the cell |

Rates come with Wilson 95 % intervals and their counts.

## 3. Statistics (`analysis.repair_matrix_analysis`)

* **Paired patient-clustered bootstrap**: clusters are patients (study when no
  patient id exists); every draw resamples clusters once and weights every
  comparison with the same multiplicities, so both arms are always scored on
  the same resampled facts. Reported: point gap, 95 % interval, two-sided
  p-value.
* **Effective sample size**: ICC of the outcome over clusters (ANOVA-style),
  design effect 1 + (m − 1)·ICC, effective n.
* **Class balance and patients**: initially wrong / right counts, number of
  patients, facts per state.
* **Multiplicity**: Holm-adjusted p-values for every (arm pair × state ×
  metric), plus one **simultaneous paired permutation test** over all
  comparisons: arm labels are permuted at random inside each cluster (facts
  stay paired, a patient's facts keep their dependence) and the statistic is
  the largest |gap| over all arm pairs and states.
* **State × arm interaction**: the arm ranking by utility in each state; an
  identical ranking across states means no interaction.
* **Candidate-state uncertainty**: with `state_probability` on each record the
  matrix is re-weighted by the state probabilities (`matrix_soft_states`).
* **Measurement error** of the labels is not corrected: it is carried as a
  stated limitation (parser audit pending,
  `docs/independent_factuality_evaluation.md` §5).
* **Multiple seeds**: the analysis is per seed; the gate requires several.
* **Repair vs damage trade-off**: both are reported next to the utility;
  a gain in repair bought with damage is visible as such.

Recommendation rule (`recommend`): "single arm dominates" only when one arm
ranks first in every state AND separates from every other arm after Holm
correction — then the simpler fixed supervision is recommended. Everything
else is reported as "no state interaction", "one arm best but not
significant", or "state-dependent or inconclusive".

## 4. The formal gate vs the smoke threshold

The old function `routing.repair_matrix.matrix_has_stable_differences` had a
default `min_n = 20`. That default is removed: the threshold must be passed as
`smoke_min_n` and is labelled a plumbing threshold. The formal gate
(`formal_gate`) has **no default sample size at all** — `min_gap`,
`min_facts_per_cell`, `min_patients_per_cell` and `min_seeds` must be stated —
and returns one of:

| verdict | condition |
|---|---|
| INSUFFICIENT_SAMPLE | fewer seeds than required, or any state × arm cell below the minimum facts / patients |
| NO_STABLE_DIFFERENCE | enough sample, but no state has a utility gap whose patient-clustered 95 % LOWER bound reaches `min_gap` |
| PASS | enough sample and such a state exists |

A point estimate can never pass.

## 5. Power planning (references, not validated sample sizes)

Analytic approximation (`power_paired_cluster`) for a paired difference in
repair rates between two arms: only initially-wrong facts carry repair
information (baseline wrong rate), clustering through the design effect
(ICC, mean cluster size 4), pairing through the correlation of the two arms'
outcomes on a fact (ρ). The simulation check (`simulate_power`) agrees on the
direction: with 400 facts per arm and a 0.3 gap the rejection rate is 1.00,
with no gap 0.04 (nominal 0.05).

Facts per arm needed for 80 % power (repair rate of the reference arm 0.3;
values copied from the artifact):

| gap in repair rate | wrong 0.3, ICC 0.05, ρ 0 | wrong 0.3, ICC 0.05, ρ 0.5 | wrong 0.3, ICC 0.2, ρ 0.5 | wrong 0.5, ICC 0.05, ρ 0.5 | wrong 0.5, ICC 0.2, ρ 0.5 |
|---|---|---|---|---|---|
| 0.05 | 5,281 | 2,641 | 3,674 | 1,585 | 2,204 |
| 0.10 | 1,369 | 685 | 953 | 411 | 572 |
| 0.20 | 362 | 181 | 252 | 109 | 151 |

Power for a 0.10 gap with wrong rate 0.3 and ρ 0.5: ICC 0.05 → 0.67 / 0.92 /
1.00 at 500 / 1,000 / 2,000 facts per arm; ICC 0.2 → 0.53 / 0.82 / 0.98.

Reading: for a PAIRED two-arm comparison of repair rates under these
scenarios, a 0.10 gap needs roughly 400–1,400 facts per arm, and a 0.05 gap
roughly 1,600–5,300. The handover's "≈2,000 / ≈8,000 facts per cell" came
from a different estimand (net repaired fraction, a max-over-states lower
bound, up to four arms) and is not comparable one-to-one; both are planning
references. The real baseline wrong rate, the ICC and the pairing correlation
are unknown until Phase 3 pilot transitions exist, and the net-repair estimand
additionally needs enough initially-right facts for its damage term; the Phase
3 plan therefore starts with a pilot that estimates them on the calibration
split.

## 6. Generalization strata (`analysis.strata`)

Strata are defined from TRAIN statistics only and evaluation studies are
labelled with the train definitions: ordinary; normal (no_finding positive and
no other positive) vs abnormal; rare combination (a study with a positive
finding whose set of positives is rare in train or unseen; threshold from
train); matched disease-discordant pairs (from `data.matched_pairs`);
conflicting visual and textual information (produced at evaluation time by the
M0 misleading context); IU frontal-only (BLOCKED: the manifest carries one
row-level view value copied onto both images); independently annotated
evaluation subset (UNAVAILABLE). Each stratum records its confounders:
projection distribution, positive prevalence, images per study, patients.

## 7. Not done

* Any real transition table (no arm has been trained).
* Using the analysis on multiple seeds (no data yet).
