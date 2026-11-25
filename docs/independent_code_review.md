# FactRoute 独立代码审查（ICLR/ICML 审稿人口径）

> 审查对象：`FactRoute` 仓库，提交 `934ee04`（审查开始时工作区干净）。
> 审查者立场：独立审查员，不假定既有实现正确；**每一条结论都对应一次真实执行或一处可定位的源码**。
> 证据目录：`/data/lhy_data/FactRoute/review/`（`before/` 为修复前复现脚本与日志，`after/` 为修复后复验）。
> 环境：conda `rg`（python 3.10.20，torch 2.11.0+cu126，transformers 5.8.0，peft 0.19.1），GPU 为空闲卡 3（未触碰其他项目占用的 1/4/5/6）。
> 审查中没有启动任何完整训练；全部运行都是单元测试、前向/反向检查和小规模正确性运行。

---

## 0. 结论先行

| 维度 | 修复前 | 修复后（见 §8） |
|---|---|---|
| **Engineering Readiness**（工程就绪） | **NO-GO** | **CONDITIONAL GO**：仅 M1 / M3 / B1 管线可跑；B2–B5、verify、M4 仍被设计决策阻塞 |
| **Scientific Evidence**（科学证据） | **无**。H1–H4 全部 OPEN | **仍然无**。修复代码不产生任何科学证据 |

- 修复前的 60 个测试全部通过（本次复跑确认：58 CPU + 1 real_tokenizer + 1 GPU），但**没有任何一个测试覆盖到下面 9 个 Critical 缺陷**；GPU 测试里没有一次 backward。
- 文档中被当作"H1 信号形状"的 `13.1%（11/84）` **无效，应当撤回**：它同时受 CR-03（标签语义）和 CR-04（换行假阳性）污染。
- Smoke test 通过 ≠ H1/H2/H3 成立。本仓库到目前为止只有管线证据，没有研究证据。

---

## 1. 审查范围与方法

**读过的内容**：`docs/` 全部 8 份文档、`experiments/RESULTS.md`、`AGENTS.md`、`README.md`、`factroute/` 全部 57 个源文件、`scripts/` 全部 12 个脚本、`configs/` 全部 23 个配置、`tests/` 全部 10 个文件。

**对照的真实实现**（不凭记忆）：已安装的 `transformers/models/gemma3/{processing,modeling}_gemma3.py`、`transformers/generation/utils.py`、`peft/peft_model.py`、`peft/tuners/tuners_utils.py`，以及本地权重目录里的 `config.json` / `chat_template.jinja` / `preprocessor_config.json` / 模型卡 `README.md`。

**真实数据**：MIMIC-CXR 与 IU X-Ray 的源 `annotation.json`、已构建的 manifests、20 研究事实缓存、B1 overfit 的训练日志与 checkpoint。

**方法**：阅读 → 列疑点 → 在未修改的代码上逐条复现并留档。没有执行依据的结论一律不写。

---

## 2. Critical（会使结果错误或使实验无法得出结论）

### CR-01 训练路径丢弃 `token_type_ids`：图像 token 在训练时是因果注意力，推理时是双向注意力

- **位置**：`factroute/data/collator.py:107-119`（batch 只含 `input_ids / attention_mask / labels / pixel_values`）；`factroute/models/medgemma.py:127-130`（`forward_report` 只透传 batch 里存在的键）；`factroute/training/checkpoint.py:38`（`logits_fingerprint` 同样丢弃）。
- **机理**（已安装源码）：`Gemma3Model.forward` → `create_causal_mask_mapping(..., token_type_ids)`，**只有当 `token_type_ids is not None` 时**才加入 `token_type_ids_mask_function`，源码注释为 "Gemma3 uses a bidirectional mask for images"。不传则整段图像块按严格因果掩码处理。生成路径（`generate_report`、`_constrained_readout`）把 processor 的全部输出都传了进去，所以**训练和推理用的是两种不同的注意力掩码**，而且训练用的那种不是预训练时的那种。
- **证据**（真实 4B 权重，4 条 MIMIC train 样本，`review/before/checks_gpu.log` G1）：
  - assistant（被监督）位置最大 logit 差 **5.31**，均值 0.18；图像位置最大差 **54.41**；
  - teacher-forcing 下被监督位置的 argmax 不一致率 **5.68%**；
  - 冻结的预训练模型在官方（双向）掩码下损失更低：2.6446 vs 训练路径 2.6717。
- **影响**：B1、B7 以及之后所有 LoRA 微调分支都在错误的掩码下训练；resume 指纹比对也用了错误的掩码。
- **修复**：见 §8.1。

### CR-02 `--resume` 从未可用：崩溃、不恢复权重、不恢复数据位置

- **位置**：`factroute/utils/reproducibility.py:31`；`factroute/training/checkpoint.py:24-31`；`factroute/training/trainer.py:86-89, 101-135`。
- **证据**（`checks_gpu_2.log` G4）：
  1. `load_checkpoint` 直接抛 `AttributeError: module 'numpy.random' has no attribute 'setstate'`（当前 numpy 版本已无此别名）；
  2. 即使忽略崩溃：`load_checkpoint` 引起的权重变化为 **0**，恢复后权重与 checkpoint 相差 4.4e-2（优化器/调度器状态却被恢复了，等于把旧动量套在新初始化的 LoRA 上）；
  3. `fit()` 永远从 epoch 0、batch 0 重新开始（代码阅读），调度器却从保存的 step 续算。
- **影响**：任何长训练一旦中断并恢复，结果都不可信。文档中的 "resume-identity NOT_RUN" 恰好解释了为什么这个问题从未暴露。
- **修复**：见 §8.2。

### CR-03 存储标签语义与数据和代码都不符：`-1.0`（uncertain）被当作负例，`UNCERTAIN` 目标从未出现

- **位置**：`factroute/constants.py:21-25`；`factroute/data/manifests.py:45-46`；`factroute/data/pair_builder.py:73-79`；`factroute/data/fact_extractor.py:55-61`；`factroute/analysis/oracle_intervention.py:22-24`；`scripts/run_motivation.py:96`；`docs/data_protocol.md`。
- **证据**（源 `annotation.json` 直读 + `checks_cpu.log` C01）：MIMIC 标签取值只有 `{1.0, 0.0, -1.0}`，**不存在 NaN/None**；全划分 `-1.0` 共 41,864 格（train 40,652 格）。以 pneumonia 为例：uncertain 12,515 格 > positive 9,437 格。而代码里 `-1.0` → `fact_prediction` 目标 `NO`、事实极性 `absent`、oracle 事实 `absent`。前 2,000 个 train 研究的生成式事实任务目标分布为 `NO 24,938 / YES 3,062 / UNCERTAIN 0`。
- **与规格的冲突**：`report_parser.py` 文档声明 "UNCERTAIN polarity is preserved (never folded into absent)"，`data_protocol.md` 声明取值为 `{1.0, 0.0, None}`——两条都不成立。
- **影响**：事实层（H1 的 `mention_status`/`polarity`）、B7、FactHead 标签、oracle 干预全部带系统性错标。
- **修复**：见 §8.3。

### CR-04 规则解析器把报告里的硬换行当成句子边界：PRESENT 提及中 38% 是假阳性

- **位置**：`factroute/data/report_parser.py:9`（`SENT_SPLIT = ...|\n+`）。
- **证据**（`checks_cpu_2.log` C14，前 4,000 份 MIMIC train 报告）：3,951 份含换行，句中硬换行 16,174 处。把句中换行接回后，报告级 PRESENT 提及由 8,803 降到 5,495；**3,344 条（38.0%）只存在于原始解析中**。典型例子：`... well expanded without\n focal consolidation, pleural effusion or pneumothorax.`——第二行被切成独立"句子"，否定词丢失，三个病症全部被标成 PRESENT。
- **影响**：`ReportMentionExtractor` 的全部下游——**M1（H1 的测量工具）**、验证负样本、对参考报告的事实级指标。MIMIC 中 146,956/148,832 份报告含换行。
- **修复**：见 §8.4。

### CR-05 验证任务的负样本：没有 SUPPORTED 类，所有 CONTRADICTED 的 claim 文本其实是报告支持的肯定句

- **位置**：`factroute/data/negative_sampler.py:42-77`；`factroute/data/pair_builder.py:84-101`。
- **证据**（`checks_cpu.log` C02、`checks_cpu_2.log` C13，20 研究的真实事实）：
  - 52 个实例的 verdict 分布为 `contradicted 40 / insufficient_evidence 12 / supported 0`——**SUPPORTED 类样本数为 0**；
  - 40/40 个 CONTRADICTED 实例的 claim 文本都是 `The X-ray shows X`：`polarity_flip` 把极性翻成 absent，但 `pair_builder` 渲染 claim 时从不使用翻转后的极性，于是"报告明确说存在的发现"被贴上 CONTRADICTED；
  - 39 条被否定的提及（`mention_status == "absent"`）被 `sample_negatives` 第 52 行整体跳过，所以极性翻转只来自 PRESENT 事实；
  - 文本捷径：无侧别的 claim **28/28** 全是 CONTRADICTED；`text_only_detectable` 对全部实例恒为 `True`（`bool(f.source_sentence)`），该字段不携带任何信息；
  - 侧别 claim 直接拼接原始实体键：`The X-ray shows lung_opacity on the left`。
- **影响**：B4 一旦运行，训练信号是"报告支持的肯定句 → 否定"，或者模型只学 claim 的表面形式。`disease_replacement` 在文档字符串里声明但未实现。
- **修复**：见 §8.5。

### CR-06 `MultitaskTrainer.fit()` 在任何配置下都完不成一次优化器步

- **位置**：`factroute/training/multitask_trainer.py:30, 37, 64, 101-103, 113`。
- **证据**（`checks_cpu_2.log` C04，用假 backbone 调用真实 trainer 代码）：
  - `heads=None`（签名默认值）或按文档字符串传普通 dict → 构造即 `AttributeError: 'dict' object has no attribute 'parameters'`；
  - `accum=1` → 第一次步进 `NameError: name 'params' is not defined`（`params` 只是 `__init__` 的局部变量）；
  - `accum=2` 或 `16`（基础配置就是 16）→ `optimizer.step` 调用次数 **0**，`fit()` 正常返回 0（`global_step` 只在步进分支内自增，条件永假）；
  - 代码阅读：`zero_grad` 位于每个 micro-batch 开头（第 64 行），即便步进条件成立，已累积的梯度也会被丢弃；checkpoint 只保存适配器，**FactHead / ProjectionHead 权重不保存**；调度器总步数按 micro-batch 计。
- **影响**：这段代码从未被执行通过。B2/B3/B5 的"infrastructure built"没有执行依据。
- **修复**：见 §8.6。

### CR-07 fact / align 损失对 backbone 的梯度恒为 0：B2、B3 在构造上等价于 B1

- **位置**：`factroute/models/medgemma.py:101, 107, 117`（三个特征提取接口都带 `@torch.no_grad()`）；`factroute/training/multitask_trainer.py:75, 87`。
- **证据**（`checks_gpu_2.log` G3，真实 4B，LoRA Setting B——此时 projector 是可训练的）：
  - report CE 反传 → LoRA 238 个参数张量 + projector 2 个有非零梯度；
  - fact loss 经 `extract_projected_features`：`feats.requires_grad=False`、`grad_fn=None`，**backbone 有梯度的参数数为 0**，只有分类头自己的 2 个参数；
  - align loss 同样为 0；
  - 对照：手动打开梯度后，同一个 fact loss 能让 projector 产生非零梯度。
- **更深一层**：即使去掉 `no_grad`，B2/B3 配置用的是 Setting A（视觉塔与 projector 冻结）。 projected 特征位于语言模型**之前**，上游没有任何可训练参数，fact loss 仍然只会训练一个与生成模型无关的线性头。
- **附带发现**：`MultitaskTrainer` 消费的 `txt_emb / positive_mask / same_study_mask / fact_labels / fact_mask` 在仓库里**没有任何生产者**（`checks_cpu_2.log` C16）；同一个 `ProjectionHead` 也无法同时作用于图像与文本嵌入（2560→256 后再次输入维度不符）。
- **影响**：H3（"不同监督修复不同失败类型"）对 fact / align 两种信号在构造上不可观测。
- **修复**：见 §8.7（工程部分可修；"fact 头从哪里读特征"是需要你拍板的设计决策，见 §7）。

### CR-08 H3 门控在统计上无效：零效应下通过率 100%

- **位置**：`factroute/routing/repair_matrix.py:42-57`。
- **证据**（`checks_cpu.log` C07，4 个监督臂 × 2 个状态，所有臂真实修复率相同）：

  | 每格样本数 | 门控通过率（零效应） |
  |---|---|
  | 20（即门控自己的 `min_n`） | **100.0%** |
  | 200 | 92.2% |
  | 1000 | 14.2% |

- **与规格的冲突**：`research_hypotheses.md` 写的门控是 "damage rate + net repair, cluster bootstrap by study"；实现只比较修复率的点估计，不看 damage / net repair，没有 bootstrap，没有多重比较校正。
- **影响**：这是决定"是否允许进入 Phase 4"的闸门，而它几乎必然放行。
- **修复**：见 §8.8。

### CR-09 align loss 在基础配置下恒为 0；多任务配置被 `train.py` 静默降级

- **位置**：`configs/base.yaml:18`（`per_device_batch_size: 1`）；`factroute/losses/alignment_loss.py:31`；`scripts/train.py:41`。
- **证据**：B=1 时 `info_nce_loss` 返回 `loss=0.0, effective_negative_count=0`（`checks_gpu_2.log` G3 实测；函数文档也明确"梯度累积不扩大对比 batch"）。基础配置下每个 micro-batch 只有 1 个样本，InfoNCE **永远没有批内负样本**，B3 与 B1 只差随机数消耗。B2–B5 配置带 `tasks:` 键，但 `train.py` 只读单数 `task`，默认回落到 `report_sft`，结果却记在 `b2_report_fact` 名下。
- **修复**：见 §8.9。

---

## 3. Major（口径错误、静默失效、文档声明无执行支撑）

| ID | 问题 | 位置 | 证据 | 影响 |
|---|---|---|---|---|
| MJ-01 | NLG 指标在**未分词**的原始文本上计算；METEOR 失败是确定性的，却被诊断为"java stdio 偶发" | `evaluation/nlg_metrics.py` | `checks_cpu.log` C06：不含换行 → METEOR 1.0；含换行 → 同一条 `Error: specify SCORE or EVAL or SING`。仅大小写不同 → BLEU-4 0.669 | MIMIC 146,956/148,832 份报告含换行，METEOR 在 MIMIC 上必然不可用；BLEU/CIDEr 口径与文献（PTB 分词）不可比 |
| MJ-02 | `unsupported` / `omission` 把**否定提及**也算进去 | `evaluation/fact_metrics.py:16-23` | C10：`No pneumothorax.` vs `Clear lungs.` → unsupported 1.0；反过来 omission 1.0 | `RESULTS.md` 把 `unsupported_fact_rate` 映射为 "Hallucination"：多写阴性的模型会被判成更多幻觉 |
| MJ-03 | `learning_state_distribution` 把**成功**计为 expression 失败；与 `candidate_failure_types` 不一致；expression 类型在两输入下永远不可赋值 | `routing/learning_state.py:22-29`；`analysis/learning_dynamics.py` | C05：探针全对、报告全对 → expression 质量 0.85 | H2 的三类失败区分（acquisition / utilization / expression）实际只实现两类，且路由状态分布是错的 |
| MJ-04 | 事实缓存：第二次调用会**丢掉**之前的记录；只按 `study_id` 命中，不校验 extractor 版本 / 配置哈希 | `data/fact_extractor.py:110-138` | C03：先跑研究 0–9，再跑 20–29 → 旧 10 条全部丢失 | 解析器规则一改，旧缓存被静默复用 |
| MJ-05 | 训练日志的 `grad_norms` 恒为 `{}`：在 `zero_grad(set_to_none=True)` 之后才记录 | `training/trainer.py:119-121`；`training/callbacks.py:34-36` | B1 overfit 真实产物 `training_log.jsonl`：48 步全部 `"grad_norms": {}` | `implementation_audit.md` 声称"每步记录各模块梯度范数"不成立；M4 的梯度冲突分析没有数据 |
| MJ-06 | 探针 OOF 按 study 划分而非 patient | `models/visual_probe.py:61-71`；`scripts/run_motivation.py` | MIMIC 有 25,326 个患者多次检查；180 研究特征缓存里有 28 个；npz 不存 `patient_id` | OOF 准确率被同一患者的相似影像抬高；"OOF guard"名不副实 |
| MJ-07 | B7 没有评测入口：`evaluate.py` 把一切非 B6 的方法当 report 生成 | `scripts/evaluate.py:47` | 代码阅读 | `RESULTS.md` 引用的"判决级宏 F1"不存在 |
| MJ-08 | `task_gradient_cosine` 对共享参数不可用（每个参数只有一份 `.grad`） | `analysis/gradient_analysis.py:20-32` | 代码阅读；无测试 | "tooling ready for M4"不成立 |
| MJ-09 | router 的 "test 断言"是空操作；router 无法消费 `repair_matrix()` 的输出 | `routing/router.py:36` | C08：签名里没有 split 参数，任何来源的矩阵都被接受；传 `repair_matrix()` 输出 → `TypeError` | "calibration-split-only (asserted)"不成立 |
| MJ-10 | `weight_mode="frozen"` 不冻结任何参数（883/883 个张量 `requires_grad=True`）；Setting B 经 `adapter_path` 重载后 projector 被冻结；adapter 路径不恢复梯度检查点 | `models/medgemma.py:44-71` | G2、G6 | "Setting A asserts vision frozen"只在 LoRA 分支成立；Setting B resume 静默退化成 A |
| MJ-11 | LoRA 配置的 `rank` 与 `target_modules` 被静默忽略 | `models/lora.py:24-36` | 代码阅读：键名是 `rank`，代码读 `r` | 改配置不生效且无提示 |
| MJ-12 | 全部输出写在 `/home`（`outputs_root: outputs` 相对仓库；多处脚本硬编码 `outputs/...`；图写入 `docs/figures`） | `configs/paths.yaml:8`；`scripts/*.py` | `df -h`：`/` 已用 100%，余 4.3 G；`/data` 余 6.3 T | 与你的要求不符；大体积特征缓存 / checkpoint 会撑满系统盘 |
| MJ-13 | `fact_prediction` 把 blank 直接教成 `UNCERTAIN`；`no_finding` 极性反转 | `data/pair_builder.py:74-75`；`data/report_parser.py:82-84` | C15：`No acute cardiopulmonary abnormality.` → no_finding `absent`；`cannot be ruled out` → `absent` | unmentioned / uncertain / absent 的区分在监督层面被破坏 |
| MJ-14 | 多条文档声明没有执行支撑 | `docs/go_no_go_report.md`、`implementation_audit.md`、`smoke_test_report.md`、`data_protocol.md`、`architecture.md` | 见 §5 | 读者会把未验证的东西当成已完成 |
| MJ-15 | 预算公平性没有任何强制机制 | 全仓库 | B7 每研究 14 个实例（同等 epoch 下更新步数是 B1 的 14 倍）；`MultitaskTrainer` 每轮只取 `min(len(loader))` 个 batch；辅助头额外增加可训练参数 | "Fairness contract"只是文字 |
| MJ-16 | Oracle 干预的"仅诊断"没有任何强制 | `analysis/oracle_intervention.py:32-38` | 该函数对 test 只返回一个警告 dict，调用方可以忽略 | 目前没有驱动脚本所以未造成泄漏，但守卫是假的 |

---

## 4. Minor

1. `info_nce_loss`：某一行没有正样本且全部被 forbid 时会得到 NaN（`-inf - (-inf)`）；只做了 image→text 单向。
2. `multitask_loss`：report 的 λ=0 或 `(None, n)` 也能通过"report 必须存在"的检查。
3. 约束读出用各选项的首 token 做近似：`UNCERTAIN → [22843, 1089, 53847]`、`CONTRADICTED → 4 个 token`，首 token 覆盖所有同前缀词。评测时应在结果里标注这是近似。
4. 报告正文含硬换行，训练目标是带换行噪声的原文（`Pulmonary vasculature\n is normal.`）。建议对训练目标做空白归一化（未改，见 §7）。
5. 截断（`sft_max_length=896`）会切掉报告尾部的 `<end_of_turn>`，被截断的样本永远学不到停止；`n_trunc` 被返回但没人记录。
6. 梯度累积的归一化是"各 micro-batch 均值的均值"（每份报告等权，而非每个 token 等权）；每个 epoch 末尾不足一个窗口的梯度不会步进。这是合法选择，但未写明。
7. 调度器 warmup 第一步的学习率为 0（浪费一步），与 HF Trainer 行为一致。
8. `evaluate.py` 的 `summary.md` 在指标缺失时会 `KeyError`；评测 `batch_size` 未被记录——bf16 下 batch 形状会改变贪心输出（`check_g5b.log`：同一样本单独生成两次完全一致，但两条相同样本组批即不同；左填充本身不是原因，`generate()` 的位置编码处理是正确的）。
9. `plot_results.py`：fig1 只画 `keys[0]`（即 labels 文件，100% `current_image|available`），已提交的 `docs/figures/fig1_evidence_availability.png` 里根本没有 prior-image 的那一类；`except Exception` 吞掉所有错误；图上没有标注是 n=20 / n=60 的 smoke 数据。
10. `build_result_tables.py` 写出三份内容完全相同的 CSV。
11. `manifests.py`：`write_manifests` 的文件句柄未关闭；`0.0` 在本数据源里把 negative 与 blank 合并，无法区分。
12. `m3_features`：图片缺失时 `study_ids` 与特征错位；`--layer multimodal` 选项没有任何数据支持；该处 processor 调用没有传 `add_special_tokens=False`（只用了 `pixel_values`，无功能影响，但违反了 AGENTS.md 的不变量）；IU 每研究 2 张图，`len(image_paths) == 1` 过滤后为空。
13. 文档与事实不符的小项：`architecture.md` / `data_protocol.md` 称"每研究恰好 1 张图"（仅对 MIMIC 成立，IU 为 2 张）；`README.md` / `architecture.md` 硬编码 `/home/hongyu/FactRoute`；`test_verification_instances_restricted_to_split` 实际测的是 `fact_prediction`。
14. 死代码 / 空壳：`schemas._req`、`polarity_flip` 里的 `new`、`sample_negatives` 的 `random_rng`、`learning_state` 的 `import math; _ = math`、`clinical_metrics.label` 里等值的两行拷贝、`image_intervention` 里未使用的 `rng`。
15. `_gpu_pin.py` 只识别 `-g`，`--gpu 3` 不会生效且无提示；`run_meta.json` 没有记录 git commit、配置哈希和依赖版本；`load_rng_states` 用 `except Exception: pass` 吞掉 CUDA RNG 恢复失败；`get_logger` 复用 handler，同进程第二次训练会写进第一次的日志文件；`CSVLogger` 以 `"w"` 打开，resume 会截断已有日志。
16. HF processor 默认 `do_pan_and_scan=False`：非正方形的胸片被直接压成 896×896。各臂一致，不影响公平性，但与 Google 官方推理的做法可能不同。

---

## 5. 第 15 项专项：测试通过的结论是否有真实执行日志支持

| 声明 | 核实结果 |
|---|---|
| "60 passed, 0 failed（58 CPU + 1 real_tokenizer + 1 gpu）" | **属实**。本次在原始代码上复跑：`pytest_{cpu,real_tokenizer,gpu}_before.log` |
| B0（MIMIC + IU）、B1-overfit 的数值 | **属实**。`final_metrics.json` 与 `training_log.csv` 与报告一致 |
| "Trainer records `gradient_norm_by_module` per step" | **不成立**。48 步全部 `{}`（MJ-05） |
| "trainer + checkpoint resume state … DONE" | **不成立**。resume 崩溃（CR-02） |
| "losses (report/fact/align/verify/multitask) … DONE" | **部分不成立**。report loss 正确；verify loss 没有任何训练期生产者；multitask trainer 从未完成一次步进 |
| "image/oracle interventions, learning dynamics … unit tests" | **部分不成立**。oracle 与 `gradient_analysis` 没有任何测试 |
| "Chen-format … NaN labels → None" / "exactly ONE image per study" | **不成立**（CR-03、Minor 13） |
| "METEOR … in-script flakiness" | **不成立**（MJ-01） |
| "13.1% 的提及事实是 prior-image/unavailable（H1 信号形状）" | **无效**，应撤回（CR-03、CR-04） |

没有发现伪造的指标或数据：`RESULTS.md` 全部为 `—`，没有手填数字。问题在于**文档把未执行的东西写成了 DONE**。

---

## 6. 18 项检查逐条结论

| # | 检查项 | 结论 | 关联 |
|---|---|---|---|
| 1 | MedGemma processor / chat template / forward / 视觉 token | **chat template 与 `<bos>` 处理正确**（单一 bos、生成 eos `[1,106]` 与 `config.json` 一致）；**`extract_projected_features` 与 HF 官方 `get_image_features` 逐元素一致（差 0）**；**左填充生成的位置编码正确**；LoRA 正则确实排除了视觉塔。**但训练 forward 缺少 `token_type_ids`，图像注意力掩码错误** | CR-01 |
| 2 | 真实报告 / 医学事实 / 测试集标签泄漏 | **未发现实际泄漏**。参考报告不进输入（真实样本上验证：监督区恰好是 assistant 正文）；划分患者级无重叠（MIMIC 59,328 患者、IU 2,955，跨划分重叠为 0）；test 只在评测中出现。**但"结构化阻止 test 用于选择"并不存在**，只是目前没人这么用；oracle 守卫是假的 | MJ-16 |
| 3 | Report Loss 是否只监督 assistant token | **是**。真实样本解码：首个被监督 token 为 `There`，末尾为 `['.', '<end_of_turn>', '\n']`，区间连续；显式 `report_loss` 与 HF 内部损失完全相等（2.737016） | — |
| 4 | Fact Loss 是否更新预期视觉模块 | **否**。backbone 梯度参数数为 0；且 Setting A 下即使打开梯度也无模块可更新 | CR-07 |
| 5 | Alignment Loss 小 batch 下是否有有效负样本 | **否**。基础配置 batch=1，损失恒为 0、有效负样本 0 | CR-09 |
| 6 | Verify Loss 负样本是否有错标 / 文本捷径 | **两者都有**。无 SUPPORTED 类；全部 CONTRADICTED 为肯定句；无侧别 claim 100% CONTRADICTED | CR-05 |
| 7 | Unmentioned / Absent / Uncertain / Unknown 的区分 | **不成立**。`-1.0` 被并入 absent；blank 被教成 UNCERTAIN；`no_finding` 极性反转；`polarity=uncertain` 同时表示"存疑"和"未知" | CR-03、MJ-13 |
| 8 | 视觉探针的过拟合与目标文本泄漏 | 特征只来自图像，**没有直接的文本泄漏**；但 (a) OOF 未按患者分组；(b) 标签本身来自参考报告（CheXpert labeler），探针预测的是"报告说了什么"而非影像真值；(c) 特征来自见过 MIMIC 的 backbone | MJ-06、#17 |
| 9 | 是否把探针正确等同于模型理解 | 文档措辞谨慎（"CANDIDATE"）。**但工具本身有错**：成功被计为 expression，expression 无法赋值 | MJ-03 |
| 10 | Oracle Intervention 是否仅用于诊断 | 文档如此声明，且目前没有驱动脚本。**但没有强制机制** | MJ-16 |
| 11 | Repair Matrix 能否支持失败类型 × 监督类型的关联 | **目前不能**。(a) 门控统计无效；(b) fact / align 信号对模型无作用；(c) 状态估计与修复结果若用同一批测量，会有均值回归偏差；(d) 等预算分支没有驱动 | CR-07、CR-08、MJ-15 |
| 12 | 训练预算 / 数据量 / 可训练参数的不公平比较 | **没有强制机制**。B7 的更新步数是 B1 的 14 倍；多任务每轮取最短 loader；辅助头增加参数；B6 无图像 token | MJ-15 |
| 13 | Checkpoint 保存与恢复 | **保存基本完整**（适配器 + 优化器 + 调度器 + RNG，产物已核对），**但多任务不保存头，恢复完全不可用** | CR-02、CR-06 |
| 14 | 所有 loss 的梯度传播与归一化 | report / fact / InfoNCE 的纯函数正确；**多任务 trainer 的累积逻辑错误**；verify 无训练期生产者；累积归一化口径未写明 | CR-06、Minor 6 |
| 15 | 测试通过是否有真实日志支持 | 60 通过属实；多条 DONE 声明无执行支撑 | §5 |
| 16 | 虚构数据 / 空函数 / 未实现接口 / 静默异常 | **无虚构数据**；未实现接口：多任务运行路径（含 5 个无人生产的 batch 键）、verify 训练、B7 评测、M2/M4/M5 与干预驱动；静默处理见 Minor 15 | §4 |
| 17 | 是否把 MedGemma 预训练数据当成未见数据 | **MIMIC-CXR 已被正确声明为已见**（本地模型卡："trained on … MIMIC-CXR (chest X-rays and reports)"）。**未充分处理的后果**：MIMIC test 可能在预训练中出现，B0 与所有探针估计都落在可能已见的样本上。**IU X-Ray 未出现在模型卡的公开数据列表中**（专有数据集不可知），作为外部数据集是合理的，但应在文档里写明依据 | §6 补充 |
| 18 | 科研创新与已有论文的实质重叠 | **H1、H2 的核心前提都已有直接相关工作，仓库的 `literature_review.md` 均未提及** | §6 补充 |

### 第 17、18 项补充说明

**预训练暴露**（依据本地模型卡 `README.md`，第 483–489 行）：公开训练数据包括 MIMIC-CXR、MS-CXR-T、ChestX-ray14、SLAKE、VQA-RAD、Chest ImaGenome 等；另有未公开的专有数据集。含义：
- 不能声称 backbone 在 MIMIC 上"泛化"；探针在 MIMIC test 上的准确率可能部分反映预训练记忆；
- MIMIC 上 B6（纯文本）与各臂的差异仍然可以测量，但绝对水平不可外推。

**文献重叠**（均已核对原文摘要，不是搜索摘要）：
- **H2（获取—利用差距）**：
  - Tong et al., *Eyes Wide Shut? Exploring the Visual Shortcomings of Multimodal LLMs*, CVPR 2024（arXiv 2401.06209）：在 CLIP 特征上训练 MLP 探针，能正确分类 MLLM 失败的视觉模式——"编码器有信息而模型不用"的通用领域版本。
  - Wang, Zhang, Wang, Hamm, *How Medical VLMs Underutilize Their Vision Encoders: A Dermatology Perspective*（arXiv 2609.36557，2026-09）：在 **MedGemma** 上比较冻结编码器的线性探针与端到端诊断，编码器领先 10.26 个百分点。
  - 结论："独立探针 vs 模型自身输出"这个工具本身**不是新贡献**。FactRoute 可能新的部分只有：三路候选失败分型 + 匹配反事实的图像干预 + 与监督修复的联系——而这些恰好是当前实现有错或未实现的部分（MJ-03）。
- **H1（证据—监督不匹配）**：
  - Li et al., *Suppressing Prior-Comparison Hallucinations in Radiology Report Generation via Semantically Decoupled Latent Steering*（arXiv 2602.23676，2026-02）：把问题定义为"模型生成当前检查不支持的既往发现"，在 MIMIC-CXR 上评测并迁移到 IU-Xray。
  - 搜索结果还指向 Ramesh et al. 2022（去除对既往检查的幻觉引用）与 Banerjee et al. 2024（用 DPO 抑制对既往检查的幻觉，ReXPref-Prior）——**这两篇我只看到检索摘要，未核对原文**，列为待核。
  - 结论："比较性/既往陈述无法由当前影像支持"是**已知现象**。FactRoute 的 H1 需要把新意收窄到：把可用性做成显式的、Unknown 保持的事实级标注，并用于监督过滤（M2），而不是"发现这个现象"。

---

## 7. 需要你（或原 spec）决定、我没有擅自改动的事项

1. **FactHead 从哪里读特征**：projected 视觉特征（当前实现；Setting A 下与生成模型无关）还是语言模型内部的多模态隐状态？B2/B3 用 Setting A 还是 B/C？这决定 B2/B3 是否有意义。
2. **align loss 的文本侧从哪里来**：仓库里没有文本编码器，`txt_emb` 无人生产。
3. **verify 头的训练形态**：生成式 verdict SFT，还是 `verification_loss` 对应的分类头？
4. **`-1.0`（uncertain）的监督策略**：作为第三类训练（U-Train），还是从监督中剔除（U-Ignore）？本次修复选择"保留为第三类、不并入任何一类"，探针仍只用 {0, 1}。
5. **`RESULTS.md` 中 "Hallucination / Omission" 两列的口径**：是否改为只统计阳性提及。我只新增了字段，没有改冻结表。
6. **训练目标是否做空白归一化**（去掉报告中的硬换行）。
7. **M1 规则的效度**：`extraction_confidence=0.6` 只是声明。在报告任何 M1 数字之前，需要人工抽查一个子样本来估计规则的准确率。
8. **`docs/figures/` 里已提交的两张 smoke 图**（n=20 / n=60，图上无标注）是否移除。
9. **`/home/hongyu/FactRoute/outputs/` 下修复前的旧产物**（344 MB，含 B1 overfit checkpoint）：我没有删除或移动。它们来自带缺陷的代码，不应再作为证据引用。

---

## 8. 修复与复验

全部 Critical 与 Major 工程问题均已修复并验证；科学侧的设计决策（§7）保持开放，未擅自替用户决定。证据：`/data/lhy_data/FactRoute/review/after/`。

### 8.1 修复清单与验证方式

| 问题 | 修复 | 验证 |
|---|---|---|
| CR-01 训练缺 `token_type_ids` | `TaskCollator` 携带 `token_type_ids`（pad=0），`forward_report`/`logits_tensor` 一律透传 | 真实 4B：训练路径 vs 推理路径 logits **max\|diff\| = 0**，teacher-forced 损失 2.6446 = 官方掩码值（v1: 差 5.31、损失 2.6717）。测试 `test_collator_carries_token_type_ids` |
| CR-02 resume 不可用 | `np.random.set_state`；`load_checkpoint` 先恢复权重（`load_adapter`）再恢复优化器/调度器/RNG；保存数据位置；epoch 样本序 = f(seed, epoch)，恢复按位一致；原子写 checkpoint；CSV 追加；部分累积窗口拒绝恢复 | 真实 4B：2 步训练 → checkpoint → 全新 backbone 恢复，权重差 **0.0**，恢复前后 logits **逐位相同**；CPU 上中断-恢复与不中断运行**逐位一致**（dropout 开启）。测试 `test_resume_is_bit_identical_mid_epoch` 等 7 项 |
| CR-03 `-1.0` 被当负例 | `constants.label_state`（域校验，越界即抛错）+ `normalize_label` + 全部消费者改走状态映射；`UNCERTAIN` 成为真实第三类；`None` 不再被监督；oracle 事实同样修正 | MIMIC train 40,652 个 uncertain 单元 → `uncertain/UNCERTAIN`；provenance 记录 label 语义。测试 `test_label_state_domain` 等 8 项 |
| CR-04 换行假阳性 38% | 解析器 v2：句中硬换行 = 空白，仅空行/句读切句；`cannot be ruled out/not excluded` 归为 uncertain；`no_finding` 语义修正；`PARSER_VERSION` 进缓存 provenance | 以存储标注器为参照（4,000 报告）：PRESENT 提及 P 0.389→**0.561**、F1 0.452→**0.520**；残留噪声已在文档声明。测试 `test_hard_line_wrap_is_not_a_sentence_boundary` 等 6 项 |
| CR-05 验证负样本 | 新 `verification_candidates.py` + `claim_text.py`：claim 文本与被标注极性一致；SUPPORTED/CONTRADICTED/INSUFFICIENT 三类齐备（20 研究：75/75/44）；hedged 参考 → INSUFFICIENT；换侧仅同侧参考可判；`text_shortcut_audit` 输出文本捷径上限 | 测试 `test_claim_text_asserts_its_labelled_polarity` 等 6 项 |
| CR-06 多任务 trainer 不可用 | 重写：步进/累积正确（各 accum 下实测）；heads 支持普通 dict 并保存进 checkpoint；每 micro-batch 前不再清梯度 | 测试 `test_multitask_steps_per_accumulation`（1/2/4/16 → 4/2/1/0 步）、`test_multitask_accumulation_averages_micro_gradients`（梯度 = 各 micro 批均值）等 9 项 |
| CR-07 fact/align 无梯度 | `projected_features`（带梯度）与 `extract_projected_features`（no_grad 探针用）分离；trainer 在 Setting A 下**拒绝**启动 fact/align 任务（明确报错而非静默等价 B1） | 真实 4B Setting B：fact loss → projector 2 个张量非零梯度（v1: 0）。测试 `test_multitask_refuses_no_trainable_feature_path` |
| CR-08 门控无效 | 重写：净修复比例（damage 并入分子、单一分母）或 repair_rate；按 study 簇 bootstrap；取各状态最大间隔的 95% **下界** ≥ min_gap 才放行；点估计永不放行；test-split 转移记录直接拒绝 | 零效应通过率 **0%**（v1: 100%/92%/14%）；功效：n=2000 事实/格可 72% 检出 repair-rate 差 0.10，n=8000 达 100%（`gate_power.log`）。测试 `test_gate_*` 4 项 |
| CR-09 align 恒为 0 | batch<2 的 align loader 直接拒绝；连续 50 个 micro-step 无有效负样本即中止 | 测试 `test_multitask_refuses_align_batch_size_one`、`test_multitask_align_runs_with_negatives_and_logs_them` |
| MJ-01 NLG | PTB 分词后计算（含 fallback）；METEOR/ROUGE 子进程显式清理 + 超时 | 含换行文本 METEOR 正常（`unavailable: []`）；仅大小写/标点差异 BLEU-4=1.0。测试 2 项 |
| MJ-02 事实指标 | 新增 `positive_omission/unsupported_positive/contradicted_positive`；旧口径保留并显式更名 `*_any_polarity` | 测试 `test_fact_metrics_positive_scope_does_not_count_negations` |
| MJ-03 学习状态 | 单一类型定义（`learning_dynamics.candidate_type`），成功不再计为 expression；可选第三仪器（模型自身判定）才能区分 utilization/expression，否则显式 `expression_resolved=False` | 测试 2 项（逐组合与 learning_state 一致） |
| MJ-04 缓存 | 真合并；provenance sidecar（含解析器版本、规则哈希、manifest sha1）不匹配即重建；无 sidecar 的旧缓存拒绝读取 | 测试 `test_fact_cache.py` 4 项 |
| MJ-05 梯度范数日志 | `zero_grad` 之前记录；每步记总范数、每 N 步记分模块范数 | B1 真实训练日志 `grad_norm` 非零；测试 `test_trainer_steps_and_logs_grad_norms` |
| MJ-06 探针 | `patient_folds`（患者不跨折）；OOF 返回是否按患者分组；balanced accuracy / majority 基线 / ROC-AUC；特征缓存新增 `patient_ids_*` | 测试 `test_patient_folds_keep_patients_together` 等 3 项 |
| MJ-07 B7 评测 | `fact_prediction.py`：约束读出 + 判决级指标（macro-F1、逐类、混淆阵、多数类基线）；`evaluate.py` 按任务分流 | 测试 `test_fact_prediction_metrics` |
| MJ-08 梯度余弦 | `torch.autograd.grad` 逐任务取梯度再算余弦 | 测试 `test_task_gradient_cosine_uses_per_task_gradients`（正交任务余弦 0） |
| MJ-09 router 守卫 | `calibration_split` 必填且仅 train/val；`rates_from_matrix` 打通 matrix↔router；未知状态概率质量均匀路由（不再静默丢弃） | 测试 `test_router_refuses_*`、`test_router_composes_*` |
| MJ-10 冻结/重载 | `frozen` 真冻结（0/883）；`adapter_path`+lora cfg → 适配器（含 modules_to_save）保持可训练并恢复梯度检查点 | 真实 4B A3 节；测试 `test_multitask_saves_heads_and_restores_them` |
| MJ-11 LoRA 配置 | `rank/alpha/dropout` 与 peft 别名都接受；显式 `target_modules` 生效；Setting C 必须显式给 vision 目标；零匹配即报错 | 代码路径 + `apply_lora` 重写（GPU 套件覆盖 Setting A） |
| MJ-12 输出位置 | `outputs_root=/data/lhy_data/FactRoute/outputs`、`figures_root`、`processed_root` 全部走 paths.yaml；所有脚本改用 `output_dir/figures_dir/processed_dir`；`check_env` 检查输出盘剩余空间并警告与仓库同盘 | `check_env.py` 输出 `outputs.root=/data/...`、free 6.3T、same-filesystem=False；集成测试产物全部落在 /data |
| MJ-13 blank/no_finding | blank 不再被教成 UNCERTAIN（无标签→无实例）；`No acute abnormality` → no_finding **present** | 测试 `test_fact_prediction_targets_follow_label_states`、`test_no_finding_phrase_asserts_its_presence` |
| MJ-14 文档失实 | 本文件 + data_protocol/architecture/implementation_audit/smoke_test_report/go_no_go_report/README 全部按修复后事实重写或加更正注记 | 见各文件 |
| MJ-15 公平性 | `run_meta` 记录 optimizer_steps/train_instances/可训练参数/lora setting/base config sha；`build_result_tables` 输出 `budget_fairness.json`；`compare_budgets` 纯函数 | 测试 `test_compare_budgets_flags_every_kind_of_mismatch` |
| MJ-16 oracle 守卫 | test split 需显式 `allow_test_diagnostic=True`，否则抛错；`extract_facts --split test` 提及抽取需 `--allow-test` | 测试 `test_oracle_facts_keep_uncertain_and_guard_test` |
| Minor 1–16 | InfoNCE 全禁止行不再 NaN；report λ≤0 拒绝；截断保留 `<end_of_turn>`；批内生成差异记入评测配置；fig1 汇总全部 mention 文件且标注 smoke；图写入 figures_root；评测缺指标 exit 2；`--gpu` 长参数生效；`run_meta` 含 git commit/配置哈希/依赖版本；CUDA RNG 恢复失败不再静默；CSV resume 追加；`get_logger` 复用修正；死代码清理等 | 各对应测试 + 代码审阅 |

### 8.2 复验结果（全部真实执行）

* **测试**：CPU 117 passed（基线 58，新增 59 个回归测试）；real_tokenizer 1 passed；gpu 1 passed。合计 **119 passed / 0 failed**。日志：`review/after/`（pytest_*.log）。
* **模型 forward/backward（真实 4B，空闲卡 3）**：A1/A2/A3 全部通过（`checks_gpu.log`）——见上表 CR-01/CR-02/CR-07 各行数值。
* **小规模集成**（`review/after/integration.log`，全部 exit 0，产物均在 `/data/lhy_data/FactRoute/outputs`）：prepare 两数据集（患者级 disjoint ✓，IU 2,955 个多图研究如实入库）、extract_facts（provenance sidecar 落盘）、M1、dataset audit、check_env（输出盘 6,389 GiB、与系统盘分离）、B0（n=2：**METEOR 0.1051 在含换行真实参考上可用**，`unavailable: []`；positive 口径指标齐备）、B1 overfit-16（48 步，loss 3.31→0.34，**grad_norm 每步非零**，0 截断）+ `--resume ckpt_final`（正确续到 step 48、零多余步、`resumed_from` 入档）、M3 特征（含 `patient_ids_*`）+ 探针（患者分组 OOF + balanced 指标 + 完整 provenance）。
  * M1 数值变化：同一 20 研究样本上"需要当前影像以外证据"的提及比例由 v1 的 13.1% 变为 **19.1%**——解析器修复剔除了换行假阳性（其中很多恰在 prior/比较句里），两个数字都只是 smoke 规模，不是 H1 证据。
  * 探针诚实性：n=20 下新指标显示探针只预测多数类（balanced accuracy 0.5、阳性召回 0）——v1 同数据上报的 "test acc 0.86" 实为多数类基线（0.94）。M3 正式运行的样本量必须远大于此。
* 未执行（维持授权边界）：全量训练、B2–B5 运行、M2/M4/M5 驱动、verify 头训练。

### 8.3 遗留事项（修复后仍未决）

1. §7 的九个设计决策全部待定——**B2/B3/B5 在决策前不可运行**（trainer 会显式拒绝而非静默降级）。
2. `research_hypotheses.md` 的 H3 门控参数需按功效分析更新：`min n 20` 不足，2 臂比较检出 repair-rate 差 0.10 需 ~2,000 事实/格（4 臂更贵）；净修复比例口径需 ~8,000/格。M4 预算应据此申请。
3. M1 规则效度：解析器对标注器 P=0.56/R=0.49（阳性提及）。报告 M1 数字时必须附带；全量 M1 前建议人工抽检 ~100 条提及。
4. B0/B1 的 MIMIC 绝对水平受预训练暴露影响（模型卡：MIMIC-CXR 图文在训练数据中）；IU X-Ray 未列于公开训练数据，可作外部集，依据已写入 data_protocol。
5. 旧 `/home/hongyu/FactRoute/outputs/` 下修复前产物（含 B1 overfit checkpoint）不应再作为证据引用；建议确认后删除。

### 8.4 最终决策

**CONDITIONAL GO**（有明确限制的条件通过）——仅限工程层面；科学层面维持 **NO-GO claims**：

**可以执行**（管线已在本轮真实运行中验证）：
- M1 全量事实抽取与统计（附带解析器效度声明）；
- M3 特征/探针/干预的正确性运行与小规模扩展（患者分组 OOF、balanced 指标口径）；
- B1 report-SFT（含中断恢复）；B0/B6/B7 评测（B7 现有评测入口）。

**不可以执行**（阻塞项明确）：
- B2/B3/B5：等待 §7-1/2/3 的设计决策（fact 头读哪里、align 文本侧来源、verify 训练形态）与 Setting A→B/C 的取舍；
- M2：证据过滤重建训练序列的驱动未实现；
- M4：等预算分支驱动 + 按功效分析重定的样本量；H3 门控在新样本量下重跑零效应/功效校准；
- Phase 4 路由：维持原有禁止（H3 门控未通过——且按新门控，之前"通过"的任何结果都无效）。

**Engineering Readiness 与 Scientific Evidence 的区分**：本轮所有修复与测试只证明**测量与训练工具现在可信**；H1–H4 没有任何一条因此获得支持或反驳。Smoke / 小规模数字继续不得入 `experiments/RESULTS.md` 主表。
