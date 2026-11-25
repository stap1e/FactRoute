# 实验结果记录表

> 本文件是 FactRoute 的**人工可读主账**：主对比表 + 机制实验表。
> 结构一经冻结不得改动行列；数字只允许从产物文件誊录。

## 填写规约

1. 每个格子只能填**从产物文件誊录的真实数字**，并在提交说明里给出产物
   路径（`outputs/<dataset>/<method>/<seed>/<run_id>/final_metrics.json` 或
   `outputs/metrics/*.json`）。禁止手算/估填。
2. `—` = 该方法尚未运行；`N/A` = 方法已运行但该指标当前不可用
   （如 RadGraph F1 / GREEN 尚未接入 —— 见 docs/go_no_go_report.md）。
3. 单种子数字先入表并标注 `(1 seed)`；正式结论行必须是
   2026/1024/3407 三种子的 `mean ± std`（spec §17）。
4. 冒烟运行（n=2 采样、--overfit 微过拟合）**不入本表**，只记录在
   docs/smoke_test_report.md —— 它们是管线证据，不是科研结果。
5. 每列表头的 ↑/↓ 即优化方向；Hallucination/Omission 一律为
   **报告-参考一致性口径**（不是影像真实正确性，spec §16.3）。

## 主对比表（报告生成质量）

| Method | BLEU-4 ↑ | ROUGE-L ↑ | RadGraph F1 ↑ | CheXbert F1 ↑ | GREEN ↑ | Hallucination ↓ | Omission ↓ |
|---|---|---|---|---|---|---|---|
| MedGemma Zero-shot | — | — | — | — | — | — | — |
| MedGemma Report-SFT | — | — | — | — | — | — | — |
| + Fact | — | — | — | — | — | — | — |
| + Align | — | — | — | — | — | — | — |
| + Verify | — | — | — | — | — | — | — |
| Multi-task SFT | — | — | — | — | — | — | — |
| Fixed Multi-head | — | — | — | — | — | — | — |
| Random Routing | — | — | — | — | — | — | — |
| Reverse Routing | — | — | — | — | — | — | — |
| FactRoute (Ours) | — | — | — | — | — | — | — |

**列来源**：BLEU-4 / ROUGE-L ← `final_metrics.json:nlg.*`；
RadGraph F1 ← 未接入（接入前一律 N/A）；CheXbert F1 ←
`final_metrics.json:chexbert.macro_f1`（`--clinical` 产生）；
GREEN ← 未接入（同 N/A 规则）；Hallucination ← `fact.unsupported_fact_rate`；
Omission ← `fact.omission_rate`。

## 机制实验结果（单独记录）

| Method | Visual Probe ↑ | Fact Prediction ↑ | Acquisition Failure ↓ | Utilization Failure ↓ | Repair Rate ↑ | Damage Rate ↓ |
|---|---|---|---|---|---|---|
| Zero-shot | — | — | — | — | — | — |
| Report-SFT | — | — | — | — | — | — |
| + Fact | — | — | — | — | — | — |
| + Align | — | — | — | — | — | — |
| + Verify | — | — | — | — | — | — |
| Fixed Multi-task | — | — | — | — | — | — |
| FactRoute | — | — | — | — | — | — |

**列来源**：Visual Probe ← `outputs/probes/probe_<cond>_*.{json}`
（多种子/多条件取宏平均时须注明聚合口径）；Fact Prediction ←
判决级宏 F1（B7 生成式 YES/NO/UNCERTAIN 评测）；Acquisition /
Utilization Failure ← M3 候选失败类型率（`analysis/learning_dynamics.py`
口径，标注"候选"而非已确认因果）；Repair / Damage Rate ←
`outputs/metrics/repair_matrix.json`（M4，按状态宏平均 + 簇 bootstrap CI）。

## 方法名 ↔ 配置映射

| 表内方法 | config | 阶段门 |
|---|---|---|
| MedGemma Zero-shot | `configs/baselines/b0_zero_shot.yaml` | 可跑 |
| MedGemma Report-SFT | `configs/baselines/b1_report_sft.yaml` | Phase 3 全量 |
| + Fact / + Align / + Verify | `b2_ / b3_ / b4_report_*.yaml` | Phase 3 |
| Multi-task SFT | `configs/baselines/b5_multitask.yaml` | Phase 3 |
| Fixed Multi-head | B5 的固定等权变体（Phase 3 补 config，若与 B5 语义区分） | Phase 3 |
| Random Routing | `configs/factroute/random.yaml` | Phase 4（H3 门后） |
| Reverse Routing | `configs/factroute/reverse.yaml` | Phase 5（同预算反证） |
| FactRoute (Ours) | `configs/factroute/state_aware.yaml` | Phase 4+（禁止提前） |

## 当前状态（2026-11-25，独立审查后更新）

Phase 0–2 授权范围已关闭：全部格子保持 `—`。2026-11-24 的冒烟运行
（B0 两数据集 2 例、B1 overfit-16、M1/M3 小规模）按规约第 4 条不入表，且其中
M1 的 13.1% 等数字来自**修复前**代码，已被独立审查作废（见
docs/independent_code_review.md）。2026-11-25 修复后的冒烟（B0 n=2、
B1 overfit-16、M1 20 研究 19.1%、探针 n=20）同样只是管线证据，不入本表。

列口径更新（不改表结构）：Hallucination 一列填 `positive_unsupported`/
`unsupported_positive_rate`，Omission 一列填 `positive_omission_rate`
（阳性口径）；`unsupported_fact_rate`/`omission_rate` 为含否定的旧口径，
不得映射为幻觉/漏报。任何入表数字必须来自带 git_commit 与
resolved_config_hash 的 run_meta.json 所指运行。
