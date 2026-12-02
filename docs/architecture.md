# Architecture — what is actually implemented

> Status: Phase 0–2 infrastructure complete; smoke-tested. The trainable
> supervision ROUTER is deliberately absent (Phase-4 gate).

## Repository decision (spec §4 "如果当前已经存在相关仓库")

FactRoute is a NEW repo (`<repo>`), not an in-place extension
of the host's existing RGRSI project: RGRSI is mid-experiment (running GPU
chains, frozen files, benchmark-comparability invariants) and serves a
different research question. Verified MedGemma behaviours (chat-template
`<bos>` handling, `add_special_tokens=False`, generation eos `[1,106]`,
LM-only LoRA regex, prefix-matched label masks) were replicated into
FactRoute's own code — FactRoute imports nothing from RGRSI at runtime.
The vendored CheXbert model definition (`factroute/evaluation/vendor/
chexbert_tool.py`) is third-party code copied unchanged (provenance header).

## Data flow

```
Chen-format annotation.json (MIMIC / IU, official splits, CheXpert labels)
  -> factroute.data.{mimic_cxr, iu_xray}.load_source      [ManifestEntry]
  -> manifests.write_manifests  <processed_root>/<ds>/{train,val,test}.jsonl
                                 + split_audit.json + dataset_statistics.json + manifest.sha1
  -> pair_builder.build_instances   task instances (4 task types)
  -> TaskDataset -> TaskCollator    chat-template SFT batches + loss masks
                                    + token_type_ids (Gemma3 image attention)
  -> MedGemmaBackbone (7 spec §7 interfaces)
  -> losses.{report, fact, alignment, verification, multitask}
  -> training.Trainer / MultitaskTrainer (+ checkpoint resume, bit-exact)
  -> evaluation.{nlg (PTB-tokenised), fact, fact_prediction, clinical, fairness,
                  bootstrap} -> <outputs_root>/<dataset>/<method>/<seed>/<run_id>/
```

Side branches: `fact_extractor` (stored-label + rule-report facts with a
provenance-validated cache) -> `evidence_annotation` (rule table) -> M1
statistics; `verification_candidates` + `claim_text` (three-verdict-class
candidate construction for §9.4); `analysis.*` (image/oracle interventions,
per-task gradient cosine, learning dynamics); `routing.*` (trivial routers +
study-cluster-bootstrapped H3 smoke gate; trainable router absent by design).

Added by the hypothesis-driven task (2026-12-01), one-directional
data -> models -> losses -> training -> evaluation -> analysis:

* data: `label_sources` (official MIMIC tables, read-only), `label_semantics`
  (clinical polarity from stored + explicit labels, supervision eligibility),
  `fact_qa` (standard questions, class-balanced interleaving), `verification`
  (targets the label sources justify), `alignment` (42-statement vocabulary,
  truth-aware contrastive groups), `matched_pairs` (positive–negative pairs,
  three pairings), `streams` (arm composition + exposure), `evidence_filter`
  (M2 arms A–E); `StreamDataset`, `RankCollator` / `AlignCollator` /
  `StreamCollator`; per-token `loss_weights` in `TaskCollator`.
* models: `candidate_scoring` (whole-answer sequence log-likelihood),
  `layer_features` (depth mapping, pooling, feature-cache keys),
  `probing` (probe fitting with validation-only selection, controls, undefined
  metrics); `MedGemmaBackbone.score_questions` / `answer_scores` /
  `pooled_embeddings` / `extract_hidden_states`; the frozen vision path runs
  under `no_grad` in setting A.
* losses: `fact_qa_loss`, `weighted_report_loss`, `ranking_loss`; rectangular
  `info_nce_loss` with a NaN-free masked sum.
* training: `Trainer(stream_objectives=, stream_weights=)` for mixed streams,
  adapter-only snapshots, `training.objectives` (rank / align).
* evaluation: `visual_dependency` (M0), `fact_conditioned` (task G),
  `hallucination_taxonomy`, `independent_labels`; sequence-scored B7 readout.
* analysis: `failure_states` (three-instrument candidate states),
  `repair_matrix_analysis` (formal H3 gate, power), `strata` (train-defined
  generalization strata).

Outputs live under `outputs_root` / `figures_root` from configs/paths.yaml —
on this host `<data_root>/FactRoute/` (the system disk is full). Nothing
writes weights, caches or figures under `/home` anymore.

## Verified backbone behaviour (transformers 5.8.0, local weights)

* Chat template literally starts with `<bos>`; the tokenizer's default adds a
  SECOND bos → every call passes `add_special_tokens=False` (test:
  `tests/test_model_forward.py::test_chat_template_emits_bos`).
* Token ids: `<bos>`=2, `<eos>`=1, `<end_of_turn>`=106, pad=0. Generation
  stops on `[1, 106]`.
* Module graph: `Gemma3ForConditionalGeneration.model` =
  `{vision_tower (SigLIP), multi_modal_projector, language_model}`. After PEFT
  wrapping the depth changes, so modules are resolved by WALKING `.model`
  chains (`_introspect_modules`) — never by assumed paths.
* LoRA: default target regex `.*language_model.*(q|k|v|o|gate|up|down)_proj`
  excludes the SigLIP tower (which also has q/k/v_proj). peft 0.19 kwargs
  `lora_alpha`/`lora_dropout`. Setting A asserts vision frozen at load.
* Constrained readouts (`predict_fact` / `verify_fact`): one forward, softmax
  over the FIRST token id of each option word.

## Label masking & image attention (the correctness-critical pieces)

`factroute/data/collator.py::build_labels` requires the prompt-only encoding
to be a VERBATIM prefix of the full encoding; any drift raises instead of
mis-masking. `TaskCollator` right-pads SFT batches and **carries
`token_type_ids`**: Gemma3 only applies its bidirectional in-image attention
when they are passed (transformers 5.8.0), so dropping them silently trained
with a causal image block while generating with the bidirectional one
(independent review CR-01: max |logit diff| 5.3 on assistant tokens; after the
fix the two paths are bit-identical). Truncation keeps the `<end_of_turn>`
tail so long samples still learn to stop. Generation left-pads.

Resume: checkpoints store adapter (+ heads) + optimizer + scheduler + RNG +
data position; epoch sample order is f(seed, epoch), so a resumed run is
bit-identical to an uninterrupted one (tested on CPU with dropout; on the 4B
via logits identity).

## Known protocol facts

* MIMIC studies carry exactly ONE image (frontal-representative format;
  148,832 studies: 145,471/1,151/2,210, patient-disjoint — re-verified at
  build time). **IU X-Ray studies carry TWO images (frontal+lateral;
  {2: 2,955})**; probes pool a study's images.
* Clinical context fields are EMPTY in this source; the main protocol is
  `findings-only from current image(s)`, so `clinical_context`-required
  evidence is marked `unavailable` (never silently dropped).
* Stored labels are {1.0, 0.0, -1.0, None} — see data_protocol for semantics;
  `-1.0` (uncertain) is a first-class class, never folded into negative.

## What is NOT here (by design)

* Trainable/state-aware router (Phase 4; H3 gate first — and the gate now
  needs study-cluster bootstrap evidence, not point estimates).
* Verify-head inside the training graph (Phase 3; `MultitaskTrainer` raises
  with an explicit message).
* B2/B3/B5 run paths: `scripts/train.py` refuses `tasks:` configs, and
  `MultitaskTrainer` refuses fact/align under LoRA setting A (their loss
  cannot reach the report model) and align loaders with batch < 2. These need
  the design decisions listed in docs/independent_code_review.md §7.
* Grounding metrics (project uses no spatial annotations).
* Full-dataset training runs (Phase 3+ with user approval).
