# Implementation audit — correctness, gradient propagation, known issues

## Role A: senior ML engineer review

**MedGemma interface usage (verified, not assumed)**
* Local `AutoProcessor` + `Gemma3ForConditionalGeneration`, `local_files_only`.
* Chat template starts with a literal `<bos>`; defaults DOUBLE-add bos
  (verified: `[2,2,...]` vs `[2,...]`) → all tokenisations pass
  `add_special_tokens=False`; regression-tested (`test_chat_template_emits_bos`).
* Generation eos `[1, 106]` (<eos>, <end_of_turn>), left-padded batched decode.
* Submodule graph resolved by WALKING `.model` chains after PEFT wrap
  (depth changes: PeftModel → CausalLM → Gemma3Model); recorded in
  `module_map` per run.

**Label leakage / masking**
* Assistant-only loss: prompt prefix must match the full encoding VERBATIM or
  the collator raises (`build_labels`); prompt/image/pad tokens carry
  IGNORE_INDEX; empty loss regions raise. Tested with a corrupted-logit
  invariance check.
* Report references never enter model input (`test_data_leakage`).

**Freezing / LoRA**
* Default regex `.*language_model.*(q|k|v|o|gate|up|down)_proj` — SigLIP tower
  (which also has q/k/v_proj) excluded; regex test pins this.
* Setting A asserts `assert_vision_frozen` at load; measured 0.688 %
  trainable (29.8 M / 4.33 B). Settings B (projector via `modules_to_save`)
  and C (vision LoRA opt-in) implemented, NOT_RUN on the 4B this round.

**Gradient propagation**
* Unit-level: CE flows only through supervised tokens/rows (tested);
  fact-head rows with mask=0 receive zero grad (tested).
* Trainer records `gradient_norm_by_module` per step into
  `training_log.jsonl`; task-gradient cosine tooling ready for M4.

**Contrastive honesty**
* `info_nce_loss` refuses to fabricate in-batch negatives: bs<2 or
  all-forbidden → loss 0.0 + `effective_negative_count=0` + warning;
  gradient accumulation is explicitly NOT counted as negative enlargement;
  multi-positive + same-study forbid masks supported and tested.

**Checkpointing**
* Full state (adapter + optimizer + scheduler + RNG[python/numpy/torch/cuda]
  + step); artifacts verified in the overfit run. **Resume-identity
  (logits_fingerprint) NOT_RUN on the 4B** — Phase-3 item, command exists.

**Loss normalisation**
* Report CE: mean over assistant tokens only (explicit shifted CE).
* Fact CE: mean over supervised cells; empty-mask → (0.0, n=0), no NaN.
* Multitask: per-task normalised, λ from config, report loss mandatory.

## Role B: critical reviewer review (open issues, honestly kept open)

1. **Probe ≠ understanding**: independent probes give CANDIDATE evidence;
   failure typing is labelled "candidate" everywhere; interventions with
   matched counterfactuals are required before any causal language.
2. **Reference correctness ≠ image correctness**: every fact metric payload
   carries the agreement-not-truth note; CheXbert clinical metrics measure
   generated-vs-reference labelling agreement.
3. **Pre-training exposure**: MedGemma saw MIMIC-derived data — no novelty
   claims on these datasets; documented in data_protocol.
4. **Routing vs weighting**: multitask_loss is a FIXED weighted objective;
   the repo prohibits calling it fact routing (routing module is Phase-4
   gated by the M4 difference gate).
5. **Synthetic-negative shortcuts**: laterality swap defaults to
   INSUFFICIENT (right-side present does not imply left absent); disease
   replacement only contradicted when the stored label refutes it; the
   text-only-verifier shortcut audit is specified (§9.4) and stubbed — the
   full audit runs with B4 in Phase 3.
6. **Budget fairness**: M4 branch protocol (same checkpoint/pool/updates)
   specified; not yet run.
7. **Metric availability**: METEOR marked unavailable with the raw java
   error (in-script flakiness; works standalone) — never approximated.
   RadGraph/GREEN: not integrated → unavailable.

## Known bugs fixed this round

See docs/smoke_test_report.md §6 (collator fake-processor drift, PEFT-depth
introspection, Gemma3 processor text requirement, METEOR hang, M1 CSV).
