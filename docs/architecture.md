# Architecture — what is actually implemented

> Status: Phase 0–2 infrastructure complete; smoke-tested. The trainable
> supervision ROUTER is deliberately absent (Phase-4 gate).

## Repository decision (spec §4 "如果当前已经存在相关仓库")

FactRoute is a NEW repo (`/home/hongyu/FactRoute`), not an in-place extension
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
  -> manifests.write_manifests  data/processed/<ds>/{train,val,test}.jsonl
                                 + split_audit.json + dataset_statistics.json
  -> pair_builder.build_instances   task instances (4 task types)
  -> TaskDataset -> TaskCollator    chat-template SFT batches + loss masks
  -> MedGemmaBackbone (7 spec §7 interfaces)
  -> losses.{report, fact, alignment, verification, multitask}
  -> training.Trainer / MultitaskTrainer (+ checkpoint resume)
  -> evaluation.{nlg, clinical, fact, bootstrap} -> outputs/<...>/final_metrics.json
```

Side branches: `fact_extractor` (stored-label + rule-report facts with
provenance+cache) -> `evidence_annotation` (rule table) -> M1 statistics;
`analysis.*` (image/oracle interventions, gradient analysis, learning
dynamics); `routing.*` (PLANNED stubs + counting).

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

## Label masking (the correctness-critical piece)

`factroute/data/collator.py::build_labels` requires the prompt-only encoding
to be a VERBATIM prefix of the full encoding; any drift raises instead of
mis-masking. `TaskCollator` right-pads SFT batches; generation left-pads.

## Known protocol facts

* The source manifests are STUDY-level with exactly ONE image per study
  (frontal-representative benchmark format; 148,832 MIMIC studies: 145,471 /
  1,151 / 2,210, patient-disjoint — re-verified at build time). The
  multi-image interface (`image_paths` list, per-image placeholders) is
  implemented but this data source supplies n=1 per study.
* Clinical context fields are EMPTY in this source; the main protocol is
  `findings-only from current image(s)`, so `clinical_context`-required
  evidence is marked `unavailable` (never silently dropped).

## What is NOT here (by design)

* Trainable/state-aware router (Phase 4; H3 gate first).
* Verify-head inside the training graph (Phase 3; `MultitaskTrainer` raises
  with an explicit message).
* Grounding metrics (project uses no spatial annotations).
* Full-dataset training runs (Phase 3+ with user approval).
