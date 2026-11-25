# Implementation audit — correctness, gradient propagation, known issues

> **2026-11-25 更正**：本文写作于修复前。独立审查（docs/independent_code_review.md）
> 发现并修复了 9 个 Critical / 16 个 Major 工程问题；下列小节中已被推翻的结论以
> [REVIEWED] 标注，以审查文档为准。测试基线 60 → 119 通过。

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
* [REVIEWED] v1 的 fact/align 损失经 no_grad 特征提取，backbone 梯度恒为 0；
  MultitaskTrainer 在任何配置下完成不了一次优化器步。现 `projected_features`
  带梯度、trainer 拒绝 Setting A 下的 fact/align 任务与 batch<2 的 align
  loader；梯度累积按 micro 批均值正确平均（单测逐张量验证）。CE 只流经被监督
  token/行（tested）；trainer 在 zero_grad **之前**记录每步总梯度范数与分模块
  范数（v1 全为 `{}`）；任务间余弦用 `torch.autograd.grad` 逐任务计算。

**Checkpointing**
* [REVIEWED] v1 `--resume` 崩溃（numpy API）且不恢复权重。现 checkpoint 含
  adapter+heads+optimizer+scheduler+RNG+数据位置，epoch 样本序=f(seed,epoch)，
  CPU 中断-恢复与连续运行**逐位一致**，4B 上恢复后 logits 逐位相同（真实执行）。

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
7. **Metric availability**: [REVIEWED] METEOR "偶发失败"的根因是原始文本里的
   换行（MIMIC 146,956/148,832 份报告含换行）+ 未分词——现 NLG 指标先 PTB 分词
   并带超时/子进程清理，B0 冒烟中 METEOR 正常出分。RadGraph/GREEN：未接入 →
   unavailable（如实标注）。

## Known bugs fixed this round

See docs/smoke_test_report.md §6 (collator fake-processor drift, PEFT-depth
introspection, Gemma3 processor text requirement, METEOR hang, M1 CSV).
