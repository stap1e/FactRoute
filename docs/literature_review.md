# Literature review — verified entries + novelty audit

Verification legend: ✅ = verified via official/arXiv/CVF page this round;
📋 = well-known (venue/venue-page stable), spot-check pending; every entry
lists what was actually verified. No method details are guessed from titles.

## Verified recent works

| paper | venue | verified | what it does (as verified) |
|---|---|---|---|
| DART (Park, Heo et al.) | CVPR 2025, arXiv 2504.11786 | ✅ | disease-aware image-text alignment + self-correcting re-alignment for trustworthy RRG |
| The Double Dilemma in Multi-Task RRG (Zhang et al.) | arXiv 2605.22635 (ICML-track) | ✅ | gradient-dynamics analysis of task conflict (CAME-Grad) |
| Analyzing and Enhancing Visual Learning in LLM-based RRG (Chen et al., Wollongong) | CVPR 2026F, pp. 9328–9337 | ✅ | analyses visual learning in vision-encoder+LLM RRG and enhances it |
| VTASS (Zhou et al.) | ICCV 2021, pp. 3965–3974 | ✅ | multi-head self-attention + GCN visual/textual features, text auto-encoding consistency |
| DCL (Li et al.) | CVPR 2023, pp. 3334–3343 | ✅ | dynamic graph + contrastive learning for CXR reports |

## Classic backbones / infra (well-known; no method guessing needed here)

* BLIP (CVPR 2022), BLIP-2 (ICML 2023) — image-text alignment + Q-Former;
  FactRoute's align-loss negative-sampling honesty rules come from this line.
* MAIRA-2 (Microsoft, 2024) — strong grounding-capable RRG VL model.
* MedGemma 1.5 (Google; tech report per spec link) — our FIXED backbone;
  its official training includes MIMIC-CXR-derived data → exposure risk in
  docs/data_protocol.md; only downstream adaptation is claimed.
* Phrase-grounded Fact-checking for CXR reports (FCR) — fact verification
  with phrase grounding (ICCV 2021); grounding requires spatial annotation
  that our protocol avoids → closest neighbour of our verify task WITHOUT
  grounding.
* Learning with Counterfactual Explanations for RRG (Yan et al., ACL
  Findings 2022) 📋 — counterfactual regularisation; spot-check pending.
* CheXbert (Stanford, AAAI 2021) — report labeler, vendored checkpoint.

## Comparison matrix (ours = FactRoute)

| axis | DART | DCL | Double Dilemma | CVPR26 visual-learning | FCR | FactRoute |
|---|---|---|---|---|---|---|
| report generation | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| fact prediction | disease-aware | ✗ | multi-task | ✗ | ✓ | ✓ (masked categorical + generative) |
| image-text alignment | ✓ | ✓ (contrastive) | ✗ | ✗ | ✗ | ✓ (multi-positive, honest negatives) |
| fact verification | ✗ | ✗ | ✗ | ✗ | ✓ (grounded) | ✓ (3-class, insufficient≠contradicted) |
| gradient analysis | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ (per-task cosine, M4) |
| fact-level routing | ✗ | ✗ | ✗ | ✗ | ✗ | **research goal** (Phase 4, gated) |
| evidence-availability modelling | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ (H1, rule-based, Unknown-preserving) |
| acquisition-utilisation analysis | ✗ | ✗ | ✗ | ✓ (visual learning) | ✗ | ✓ (H2 instruments) |

## Novelty audit (spec §20 honesty rules)

* NOT claimable as novelty: combining four losses (DART/DCL-style),
  ordinary dynamic task weighting (Double Dilemma/CAME-Grad do deeper),
  plain image-text matching (BLIP line), report-vs-reference agreement
  metrics (everyone).
* Potentially novel IF experiments support it: (a) evidence-availability
  annotation of supervision (H1) with availability≠sufficiency discipline;
  (b) acquisition/utilisation/expression candidate typing with
  intervention-verified instruments; (c) repair-matrix-gated per-fact
  supervision ROUTING with matched-budget reverse-routing falsification.
* These remain hypotheses until M2/M3/M4 run (Phase 3); the repo enforces
  the gate in code (`routing/repair_matrix.py::matrix_has_stable_differences`).
