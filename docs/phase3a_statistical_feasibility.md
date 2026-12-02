# Phase 3A statistical feasibility of the H3 repair-matrix analysis (Task I) (PILOT_ONLY)

Status: **PILOT_OBSERVED inputs, planning arithmetic** — this document does
not test H3. It asks whether the existing validation population could support
the H3 analysis at all (a selective-repair claim: the repair rate of facts in
a failure state s under the matched supervision exceeds the reference arm by
at least the SESOI), using measured quantities wherever the pilot measures
them and explicit sensitivity ranges where it cannot. Source:
`<outputs_root>/phase3a/metrics/h3_feasibility.json` from
`scripts/phase3a_feasibility.py` (commit `b20e30a`).

Definitions fixed before the analysis: SESOI = **0.10** difference in repair
rate of initially-wrong facts; power **0.80** (0.90 as sensitivity); family-
wise error **0.05** (single contrast α = 0.05; Bonferroni over 4 contrasts
α = 0.0125); unit of independence = patient; the test split is never read.

## 1. Baseline error prevalence (pretrained model, correct image, validation)

| quantity | value |
|---|---|
| eligible (definite) facts | **2,198** (reference YES 1,751 / NO 447) in 433 patients, 1,106 studies |
| initially incorrect | **333** = 15.2 %, Wilson 95 % interval [13.7 %, 16.7 %] |
| by reference | YES 277 / 1,751 wrong (15.8 %); NO 56 / 447 (12.5 %) |
| answer classes | UNCERTAIN never chosen; confidence uncalibrated (ECE 0.130) |

| observation | definite | initially wrong | rate [Wilson 95 %] |
|---|---|---|---|
| edema | 198 | 56 | 0.283 [0.225, 0.349] |
| pneumonia | 158 | 47 | 0.297 [0.232, 0.373] |
| cardiomegaly | 176 | 39 | 0.222 [0.167, 0.289] |
| pleural_effusion | 270 | 37 | 0.137 [0.101, 0.183] |
| no_finding | 497 | 31 | 0.062 [0.044, 0.087] |
| pneumothorax | 143 | 27 | 0.189 [0.133, 0.261] |
| lung_lesion | 37 | 24 | 0.649 [0.488, 0.782] |
| lung_opacity | 209 | 20 | 0.096 [0.063, 0.143] |
| fracture | 17 | 13 | 0.765 [0.527, 0.905] |
| consolidation | 70 | 11 | 0.157 [0.090, 0.260] |
| enlarged_cardiomediastinum | 34 | 10 | 0.294 [0.168, 0.462] |
| support_devices | 212 | 12 | 0.057 [0.033, 0.096] |
| atelectasis | 174 | 3 | 0.017 [0.006, 0.050] |
| pleural_other | 3 | 3 | 1.000 [0.439, 1.000] |

An "error" is a disagreement with the report-derived reference; it is not an
established visual error (see the dynamics report, §1).

## 2. Patient clustering of the baseline error

One-way ICC of the per-fact correctness over patients, estimated on the
patients with ≥ 2 definite facts: **0.016** (design effect 1.106 on their mean
of 7.64 facts). Applied to the population mean of 5.08 facts per patient the
design effect is **1.065**, effective sample size 2,064 of 2,198 facts:
baseline errors are nearly independent across patients. The repair-rate
contrast between two arms is a paired contrast on the same facts, so the
pairing correlation ρ between the two arms' repair outcomes matters more than
the patient clustering.

## 3. Unknown and uncertain cells

Over all 16,114 study × observation cells of the validation split: positive
1,751 (10.9 %), explicit negative 447 (2.8 %), uncertain 321 (2.0 %),
**unknown 13,595 (84.4 %)**. The unknown cells carry no polarity and are
never used as negatives. The 321 uncertain-referenced facts are kept outside
the definite population.

## 4. What one B1 pilot cannot measure, and how it is handled

| quantity | status | treatment |
|---|---|---|
| cross-arm pairing correlation ρ of repair outcomes | NOT_MEASURED (one arm) | sensitivity range ρ ∈ {0, 0.3, 0.5, 0.7}; ρ = 0 is the independent-samples worst case |
| repair rate of the reference arm | measured only for the pilot arm (below) | the pilot's repair rate of initially-wrong facts is used; 0.3 before it existed |
| facts per candidate failure state | typed for two of fourteen observations (four of them reliably) by the two reliable instruments; the report instrument (rule parser) is unaudited | candidate counts read from `…/m3/step0000_states.json` and `…/m3/step1250_states.json` (`docs/phase3a_layerwise_probe_report.md`); expression failures stay Unknown |

## 5. Facts per arm the SESOI needs (analytic approximation, simulation-checked)

| SESOI | pairing ρ | α | facts per arm for 80 % power | for 90 % power | initially-wrong facts needed (80 %) | power with the 2,198 available facts |
|---|---|---|---|---|---|---|
| **0.10** | 0.0 | 0.05 | 2,448 | 3,278 | 371 | 0.756 |
| **0.10** | 0.0 | 0.0125 | 3,478 | 4,455 | 527 | 0.562 |
| **0.10** | 0.3 | 0.05 | 1,714 | 2,294 | 260 | 0.887 |
| **0.10** | 0.3 | 0.0125 | 2,435 | 3,119 | 369 | 0.750 |
| **0.10** | 0.5 | 0.05 | 1,224 | 1,639 | 185 | 0.964 |
| **0.10** | 0.5 | 0.0125 | 1,739 | 2,228 | 263 | 0.896 |
| **0.10** | 0.7 | 0.05 | 735 | 984 | 111 | 0.998 |
| **0.10** | 0.7 | 0.0125 | 1,044 | 1,337 | 158 | 0.991 |
| 0.05 | 0.0 – 0.7 | 0.05 | 2,819 – 9,395 | 3,773 – 12,576 | 427 – 1,423 | 0.27 – 0.70 |
| 0.20 | 0.0 – 0.7 | 0.05 | 196 – 652 | 262 – 872 | 30 – 99 | ≥ 0.999 |

Inputs: baseline error rate 0.152 (measured), patient ICC 0.016 (measured),
mean 5.08 facts per patient (measured), reference-arm repair rate **0.282**
(the pilot's repair rate of the 333 initially-wrong facts; before it existed
the table used an assumed 0.3). Analytic normal approximation
(`factroute.analysis.repair_matrix_analysis.facts_for_power`); a simulation
with the paired clustered bootstrap test (40 data sets) gives 0.68 at
ρ = 0 against 0.76 analytic — consistent within the Monte-Carlo error of 40
draws. A planning approximation, not a validated sample size.

Consequences of the SESOI 0.10 table:

* with **independent arms** (ρ = 0, the worst case) the validation population
  is 10 % too small for 80 % power at α = 0.05 and 37 % too small under the
  Bonferroni correction;
* with **moderate pairing** (ρ = 0.3) 80 % power is reached at α = 0.05 but
  not under Bonferroni; ρ ≥ 0.5 suffices in both cases;
* an effect half the SESOI (0.05) is out of reach under every assumption; an
  effect of 0.20 is detectable under every assumption.

## 6. Pilot transition (B0 → B1 pilot, same facts, one seed)

Paired by fact on the full validation population (2,198 facts, 433
patients; patient-clustered bootstrap, 2,000 draws), pretrained model → B1
pilot at 100 % — a transition of ONE arm, not a comparison of two supervision
arms:

| quantity | value |
|---|---|
| initially wrong (pretrained model) | 333 |
| repaired of the initially wrong | 94 → repair rate **0.282** [0.237, 0.333] |
| damaged of the initially right (1,865) | 88 → damage rate **0.047** [0.039, 0.058] |
| net repaired fraction of all facts | 0.0027 (+6 facts) |
| answers changed | 182 (8.3 %): YES→NO 82, NO→YES 100 |
| ICC of the repair outcome over patients | 0.045 (design effect 1.30 on the multi-fact patients) |

| observation | definite | wrong at 0 % | repaired | damaged | net right |
|---|---|---|---|---|---|
| lung_opacity | 209 | 20 | 3 | 33 | −30 |
| cardiomegaly | 176 | 39 | 19 | 4 | +15 |
| no_finding | 497 | 31 | 20 | 7 | +13 |
| lung_lesion | 37 | 24 | 15 | 3 | +12 |
| pleural_effusion | 270 | 37 | 14 | 11 | +3 |
| enlarged_cardiomediastinum | 34 | 10 | 4 | 2 | +2 |
| atelectasis / fracture / pleural_other | 174 / 17 / 3 | 3 / 13 / 3 | 1 / 1 / 1 | 0 / 0 / 0 | +1 / +1 / +1 |
| consolidation / pneumothorax | 70 / 143 | 11 / 27 | 2 / 3 | 2 / 3 | 0 / 0 |
| edema | 198 | 56 | 5 | 6 | −1 |
| pneumonia | 158 | 47 | 5 | 10 | −5 |
| support_devices | 212 | 12 | 1 | 7 | −6 |
| **all** | **2,198** | **333** | **94** | **88** | **+6** |

Standard SFT repairs 28 % of the initially-wrong facts and damages 4.7 % of
the initially-right ones; the two movements cancel (accuracy 0.848 → 0.851).
The churn is observation-specific (−30 on lung opacity, +15 cardiomegaly,
+12 lung lesion, +13 no finding), which is the kind of heterogeneity a
state-aware analysis would try to exploit — on cells far below any
detectable size (§7).

## 7. The five counts that must not be confused

| count | validation population |
|---|---|
| total eligible facts | 2,198 |
| initially incorrect facts | 333 |
| facts within a candidate failure state | on the monitoring subset: 349 facts in the four reliably probed observations, of which 73 initially wrong at 0 % (31 acquisition-failure and 42 utilization-failure candidates) and 71 at 100 % (36 and 35) |
| observations matched across arms | all of them — every arm is scored on the same fixed sheet; arms are paired, never independent |
| independent patient clusters | 433 (effective 2,064 facts after the design effect) |

## 8. Verdict and the prespecified fallback

**Overall supervision effect (all 333 initially-wrong facts as one
group): borderline.** 80 % power at SESOI 0.10 is reached on the validation
population only if the two arms' repair outcomes are paired with ρ ≥ 0.3 at
α = 0.05, or ρ ≥ 0.5 under the family-wise correction; under independent arms
the population is 10 % too small. ρ is NOT_MEASURED (it needs two trained
arms). A multi-seed design would raise the cost, not the fact count.

**State × supervision interaction (H3 proper): not feasible on this
population.** On the monitoring subset (953 definite facts) the two reliable
instruments type candidate states only for four observations (349 facts);
there, the initially-wrong facts split into 31 acquisition-failure and 42
utilization-failure candidates at 0 %, and into 36 and 35 at 100 % — one
epoch of SFT leaves the counts where they were
(`docs/phase3a_layerwise_probe_report.md`). The SESOI needs at least 185
initially-wrong facts per arm and state at ρ = 0.5, α = 0.05 — four to five
times more than any state holds; the other ten observations (604 facts) have
no reliable probe at all (too few explicit negatives in the 1,500 training
studies, or a probe at chance level) and stay Unknown. The label audit counts
5,233 definite facts on the test split, which would not close this gap
either and would need a separate authorisation.

**The prespecified fallback therefore applies:** no M4 treatment-arm
training, no lowered minimum sample threshold, no test-split access, no
router. Recommendation: **option 3** — an *overall* supervision-effect
analysis (repair, damage and net effect over all initially-wrong facts)
without a selective-repair claim — combined with **option 1** if a
selective-repair claim is still wanted later: a separately authorised,
patient-disjoint mechanism-evaluation cohort sized from the table above
(≥ 2,500 definite facts per arm for ρ = 0, more per state), or **option 2**, a
scientifically justified reduction of the failure-state taxonomy to a single
distinction that the reliable observations can support. Option 4
(prioritise H0 and H5 over the full routing method) follows from the pilot's
dynamics result in any case.

Status labels: inputs PILOT_OBSERVED; the feasibility verdict is a planning
conclusion, not a measurement; nothing here supports or refutes H3.
