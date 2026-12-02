# Go/No-Go report — engineering readiness vs unverified science

## Implemented AND tested modules

| module | tests | status |
|---|---|---|
| data schemas / manifests / split audit | test_dataset, test_data_leakage | DONE (full manifests built, patient-disjoint ✓) |
| report parser / evidence rules | test_metrics (parser) | DONE (rule-based, honest-Unknown) |
| fact extractors + provenance + cache | test_fact_schema | DONE (smoke: 20 studies) |
| negative sampler (verification) | (via pair builder) | DONE (conservative verdicts) |
| collator + label masking | test_collator (incl. corrupted-logit invariance) | DONE |
| MedGemma backbone (7 interfaces) | test_model_forward (gpu tier) | DONE on the real 4B |
| LoRA settings A/B/C | test_gradient_flow + gpu tier | A verified end-to-end; B/C code-ready NOT_RUN |
| losses (report/fact/align/verify/multitask) | test_losses | DONE |
| trainer + checkpoint resume state | overfit smoke + state inspection | DONE (resume-identity NOT_RUN) |
| NLG / fact metrics | test_metrics | DONE (METEOR→METEOR caveat below) |
| CheXbert clinical metrics | test_metrics (binarised math) | code DONE; labeled-run NOT_RUN this round |
| probes + OOF guard | train_probe smoke | DONE (n=60 correctness) |
| image/oracle interventions, learning dynamics | unit tests | code DONE; full runs Phase 3 |
| routing (trivial + counting + gate) | test_router | DONE as stubs; trainable router ABSENT by design |

## Passed / failed / not-run summary

* Tests: **60 passed, 0 failed** (58 CPU + 1 real_tokenizer + 1 gpu).
* Smoke: B0 (MIMIC + IU), B1-overfit, M1, M3-feature+probe — all completed
  with real artifacts.
* NOT_RUN (deliberate, Phase-3 gates): B2–B5 full runs, B6/B7 full runs,
  M2, M4, M5, verify-head-in-graph, resume-identity on 4B, CheXbert labeled
  metric run, RadGraph/GREEN integration, grounding metrics (needs spatial
  annotation — out of protocol).
* Known issue: METEOR java stdio flaky in-script → marked `unavailable` with
  the raw error; fix item for Phase 3.

## Blocking issues

None for the authorised scope. (Assets all present; GPUs available under
one-run-one-card discipline.)

## Unverified scientific hypotheses

H1/H2/H3/H4 are ALL open. Smoke-scale observations that MOTIVATE but do not
establish them: 13.1 % of mention-facts (20-study sample) are
prior-image/unavailable (H1 shape); zero-shot references visibly contain
comparison/unchanged supervision; probe-vs-OOF gap on cardiomegaly shows
learning-state estimation needs the OOF guard.

## Recommended next commands (Phase 3, requires user approval)

```bash
# 1. full M1 (all facts, minutes):
python scripts/extract_facts.py --dataset mimic_cxr --split train
python scripts/run_motivation.py m1
# 2. B1 full SFT (~needs GPU-hours; approve budget/card first):
CUDA_VISIBLE_DEVICES=<free> python scripts/train.py -c configs/baselines/b1_report_sft.yaml
# 3. M3 at scale (raise --limit; then probes per condition):
CUDA_VISIBLE_DEVICES=<free> python scripts/run_motivation.py m3-features --limit 2000
# 4. M4 repair-matrix branches (Go/No-Go for H3) — spec in experiment_protocol.md
```

## Decision

**2026-12-01（假设驱动任务后）：仍是 CONDITIONAL GO，仅限工程；科学证据仍为零。**
标签语义已从官方 CheXpert 表修复（存储 0.0 不再读作阴性）；M0、逐层探针、
生成式事实监督（B2/B4）、共享 backbone 对齐（B3）、固定权重多任务（B5）、
M2 基础设施、匹配对排序、事实条件生成、形式化 H3 门控与功效分析均已实现并
有单元测试。每个目标的真实模型隔离检查与有界冒烟见
`docs/phase2_smoke_test_report.md`。未做：任何全量训练、任何科学结论、
可训练路由（形式化 H3 门控从未在真实转移数据上评估）。解析器人工审核
PENDING；在审核前依赖规则解析器的结论受限。

**2026-11-25（独立审查后）：CONDITIONAL GO（工程，有明确限制）**
* 可执行：M1 全量（附解析器效度声明）、M3 正确性/小规模运行、B1 report-SFT
  （含中断恢复）、B0/B6/B7 评测（B7 已有判决级评测入口）。
* 不可执行：B2/B3/B5（等待设计决策，见 independent_code_review.md §7；trainer
  会显式拒绝而非静默降级）、M2（驱动未实现）、M4（需按功效分析重定样本量：
  2 臂检出 repair-rate 差 0.10 约 ~2,000 事实/格）、Phase-4 路由（H3 门控未
  通过；新门控下点估计永不放行）。
* 测试基线：119 passed / 0 failed（CPU 117 + real_tokenizer 1 + gpu 1），
  含 59 个针对审查缺陷的回归测试；4B 真机复验见审查文档 §8.2。

**Science: NO-GO claims so far** — nothing above is research evidence; H1–H4
remain OPEN. The H3 gate (`matrix_has_stable_differences`, now
cluster-bootstrapped) blocks FactRoute routing until M4.

---

（以下为 2026-11-24 修复前的原始评估，保留作历史记录；其中 "resume DONE"、
"gradient_norm_by_module per step"、"METEOR flakiness" 等结论已被独立审查推翻，
见 docs/independent_code_review.md。）
