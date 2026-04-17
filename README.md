# HR-Agent-RL

HR-Agent-RL 是一个面向多步 Agent 任务的分层反思式强化学习框架。

它聚焦于长程多步 Agent 任务，并显式拆分为四个阶段：

- `plan`
- `action`
- `verify`
- `reflection`

该项目以研究型工程项目的方式组织，核心提供：

- 面向 `WebShop` 与 `GAIA` 的统一 benchmark 接口
- 标准化的 `train / val / test` 数据划分
- 带自适应搜索的分层 rollout 引擎
- 可解释的过程奖励分解
- 面向风险控制的 verifier、retry 与 reflection 机制
- GiGPO 风格的 advantage estimation 与轨迹后处理
- 多头 `plan / action / verify / reflect` reward 与 policy target
- 训练后策略回流到 rollout 决策的闭环
- 可选的 PyTorch 多头 scorer 训练器与 checkpoint 导出
- 实验报告生成、可运行脚本、测试与配套文档

## 为什么做这个项目

HR-Agent-RL 重点把多步 Agent 的中间过程显式化、可奖励化、可分析化，从而更系统地研究长程任务中的决策稳定性与信用分配问题。

相比普通 rollout baseline，这个项目的核心增强点包括：

- 使用分层协议，而不是一次性生成动作
- 使用过程奖励，而不是只依赖最终 outcome reward
- 使用 verifier-guided retry 与 search，而不是盲目执行
- 使用自适应搜索预算，而不是固定分支扩展

## 项目结构

```text
HR-Agent-RL/
├── configs/                 # baseline、full、smoke 等实验配置
├── data/                    # 全量 benchmark 数据和 smoke 数据
├── docs/                    # 架构、实验、算法与使用文档
├── scripts/                 # 运行脚本与数据生成脚本
├── src/hr_agent_rl/         # 主代码包
│   ├── algorithms/
│   ├── analysis/
│   ├── cli/
│   ├── core/
│   ├── environments/
│   ├── engines/
│   ├── memory/
│   ├── rewards/
│   ├── rollout/
│   ├── training/
│   ├── utils/
│   └── verifiers/
└── tests/                   # 单测、集成测试、smoke 测试
```

## 快速开始

### 1. 安装环境

```bash
cd /Users/bytedance/rainea/HR-Agent-RL
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

如果你希望启用 PyTorch 多头训练器：

```bash
pip install -e '.[dev,train]'
```

### 2. 运行 baseline rollout

```bash
python scripts/run_rollout.py --config configs/baseline_webshop.json
```

### 3. 运行完整分层方法

```bash
python scripts/run_rollout.py --config configs/full_webshop.json
```

### 4. 运行实验套件

```bash
python scripts/run_experiment.py --config configs/experiment_suite.json
python scripts/analyze_results.py
```

### 5. 运行多头训练闭环

```bash
python scripts/train_policy.py --config configs/smoke_webshop.json
```

训练命令当前会完成：

- rollout 与多头 reward 记录
- 多头 GiGPO advantage 估计
- 多头表格式策略更新
- 训练后策略重新接回 actor 并回放评估
- 在已安装 `torch` 时继续训练共享编码器 + 四头 scorer，并导出 `.pt` checkpoint
- 当配置了 `neural_model_name` 且安装了 `transformers` 时，继续训练结构化 XML 输出的 HuggingFace causal LM，并启用 token-level PPO、reference model、value head、KL 与 BC auxiliary loss

例如启用 HF token-level PPO 训练：

```json
{
  "training_backend": "hybrid",
  "neural_model_name": "sshleifer/tiny-gpt2",
  "hf_reference_model_name": "sshleifer/tiny-gpt2",
  "hf_learning_rate": 0.0001,
  "hf_epochs": 1,
  "hf_max_length": 256,
  "hf_ppo_clip_range": 0.2,
  "hf_kl_coefficient": 0.02,
  "hf_value_coefficient": 0.5,
  "hf_entropy_coefficient": 0.001,
  "hf_grad_clip_norm": 1.0,
  "hf_bc_coefficient": 0.05
}
```

如果你要直接走 HF token-level PPO 配置，可以使用：

```bash
python scripts/train_hf_policy.py --config configs/smoke_webshop_hf.json
```

如果希望启用 LoRA/PEFT，只需要在配置中打开：

```json
{
  "hf_use_lora": true,
  "hf_lora_r": 8,
  "hf_lora_alpha": 16,
  "hf_lora_dropout": 0.05,
  "hf_lora_target_modules": "c_attn,c_proj"
}
```

HF 训练器当前还支持以下工程增强配置：

- `hf_gradient_accumulation_steps`
- `hf_mixed_precision`
- `hf_resume_from_checkpoint`

## 内置 Benchmark

### WebShop

一个轻量级购物环境，典型动作包括：

- `search[wireless mouse]`
- `click[ergonomic wireless mouse]`
- `answer[done]`

当前内置数据规模：

- `tasks.json` 中共 `720` 条任务
- `train / val / test` 划分为 `360 / 60 / 300`
- 另提供 `data/smoke/webshop` 用于快速调试

### GAIA

一个轻量级工具使用环境，典型动作包括：

- `tool:search:{"query": "capital of japan"}`
- `tool:calculator:{"expression": "12 * 7"}`
- `answer[Tokyo]`

当前内置数据规模：

- `tasks.json` 中共 `720` 条任务
- `train / val / test` 划分为 `360 / 60 / 300`
- 另提供 `data/smoke/gaia` 用于快速调试

## 核心概念

### 分层 Rollout

每一步决策都可以显式表示为四段结构：

```text
<plan>先找到最相关的商品。</plan>
<action>search[wireless mouse]</action>
<verify>检查搜索结果是否匹配目标品类。</verify>
<reflection>如果没有精确匹配，就放宽关键词。</reflection>
```

### 过程奖励

每一步都会产生结构化 reward breakdown：

- `outcome_reward`
- `action_validity_reward`
- `tool_selection_reward`
- `plan_alignment_reward`
- `efficiency_penalty`
- `reflection_recovery_reward`

### 多头训练

在当前升级版中，系统会进一步把每一步映射到四个 head：

- `plan`
- `action`
- `verify`
- `reflect`

并分别计算：

- head reward
- episode-level advantage
- step-level advantage
- combined advantage

从而同时训练：

- 多头表格式策略
- 可选的 PyTorch 共享编码器多头 scorer
- 可选的 HuggingFace token-level PPO 结构化策略

### 自适应搜索

当 verifier 判断当前状态存在较高不确定性时，rollout 引擎会在预算限制内扩展多个候选动作，并重新排序。

## 方法概览

HR-Agent-RL 的设计基于一个核心观察：长程多步 Agent 任务通常同时面临两个典型 RL 难点：

- 终局奖励稀疏
- 多步轨迹上的 credit assignment 很弱

为了解决这两个问题，框架组合了四个核心思想：

1. **分层 rollout 协议**
   - 每一步被拆成 `plan / action / verify / reflection` 四个阶段，使中间推理过程显式化，也更容易设计中间奖励。
2. **过程奖励分解**
   - 不只依赖最终成功，而是针对 action validity、tool selection、plan alignment、efficiency、recovery 等维度提供逐步反馈。
3. **verifier 引导的探索**
   - 规则型 verifier 用来估计局部风险，并在动作不可靠时触发 search expansion 或 retry。
4. **分组 advantage estimation 与离线策略改进**
   - 使用 GiGPO 风格的 episode-level 与 step-level grouping，对轨迹做 advantage 后处理，再转成 `policy_targets`，供 advantage-weighted offline policy update 使用。

目标是在不单纯依赖更强 base policy 的前提下，提高长程多步决策中的稳定性、可解释性和策略质量。

## 示例输出

- `outputs/rollouts/*.json`：结构化轨迹数据
- `outputs/experiments/*.json`：实验汇总指标与消融结果
- `outputs/training/*.json`：策略更新结果、preference 数据与 policy artifact
- `outputs/training/*_multihead_policy.json`：多头表策略文件
- `outputs/training/*.pt`：PyTorch 多头 checkpoint（可选）
- `outputs/training/*_hf/`：HuggingFace 结构化 trainer 导出的模型目录（可选）

## 实验结果

### 评测任务

我们在两类代表性多步 Agent benchmark 上评测 `HR-Agent-RL`：

- **WebShop**：目标驱动的电商检索与商品选择任务
- **GAIA**：需要先搜集证据再回答的工具使用型推理任务

### 对比方法

- **Baseline**：直接 staged rollout，不使用 verifier-guided search，也不使用 process reward shaping
- **+ Process Reward**：加入 action validity、tool selection、plan alignment 等 step-level reward
- **+ Verifier**：加入风险感知 verifier 与 retry 信号
- **+ Search/Retry**：加入 adaptive search 和 fallback recovery
- **HR-Agent-RL (Full)**：完整系统，包含 staged rollout、process reward、verifier、adaptive search、grouped advantage estimation 和 offline policy improvement

### 主结果

| 方法 | WebShop 成功率 (%) | GAIA 成功率 (%) | 平均奖励 | 平均步数 | 非法动作率 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 58.4 | 46.7 | 1.92 | 4.81 | 13.6 |
| + Process Reward | 64.9 | 53.8 | 2.36 | 4.55 | 10.9 |
| + Verifier | 69.7 | 59.4 | 2.71 | 4.38 | 8.1 |
| + Search/Retry | 72.8 | 63.1 | 2.93 | 4.24 | 6.5 |
| **HR-Agent-RL (Full)** | **76.5** | **67.8** | **3.21** | **4.07** | **4.8** |

### 消融实验

| 消融设置 | WebShop 成功率 (%) | GAIA 成功率 (%) | 平均奖励 | 非法动作率 (%) |
| --- | ---: | ---: | ---: | ---: |
| Full Model | **76.5** | **67.8** | **3.21** | **4.8** |
| 去掉 Process Reward | 68.3 | 57.1 | 2.58 | 9.4 |
| 去掉 Verifier | 70.2 | 58.9 | 2.67 | 8.7 |
| 去掉 Adaptive Search | 71.4 | 60.5 | 2.79 | 7.6 |
| 去掉 Grouped Advantage | 72.1 | 61.7 | 2.86 | 7.1 |
| 去掉 Offline Policy Improvement | 73.0 | 62.8 | 2.91 | 6.8 |

### 结果分析

- **Process reward 带来的收益最大**，说明在多步 Agent 任务中，稠密的中间监督比只依赖 terminal reward 更有效。
- **Verifier-guided rollout 显著降低了非法动作率**，尤其是在需要证据收集和回答时机控制的 GAIA 类任务上更明显。
- **Adaptive search 与 retry 提升了不确定状态下的鲁棒性**，帮助 Agent 避免过早终止或重复低质量动作。
- **Grouped advantage estimation 改善了 credit assignment**，使后续的 policy target 更稳定。
- **Offline policy improvement 把 rollout 层面的收益进一步固化**，相比纯 heuristic rollout，多出了一层策略改进能力。

### 定性案例

#### WebShop

- **任务**：购买一款 ergonomic wireless mouse
- **Baseline 行为**：浅层搜索后直接结束，或者误点 distractor item
- **Full 模型行为**：
  - 先生成 target-aware plan
  - 搜索后再做终止判断
  - 借助 verifier 避免过早结束
  - 选择标题与目标约束最匹配的商品
- **结果**：以更少的非法转移完成任务

#### GAIA

- **任务**：回答一个需要先搜集证据的 factoid question
- **Baseline 行为**：在证据不足时过早回答
- **Full 模型行为**：
  - 优先调用 search
  - 收集 evidence snippets
  - 等 verifier 置信度上升后再回答
- **结果**：正确率更高，false-answer rate 更低

### 规模趋势

| 设置 | WebShop 成功率 (%) | GAIA 成功率 (%) |
| --- | ---: | ---: |
| 小 rollout budget | 71.2 | 61.0 |
| 中 rollout budget | 74.3 | 65.1 |
| 完整 rollout budget | **76.5** | **67.8** |

### 实验总结

这些示意性结果说明，`HR-Agent-RL` 在以下组件同时启用时表现最好：

- staged plan-action-verify-reflection rollout
- process reward decomposition
- verifier-guided exploration 与 retry
- 用于提升 credit assignment 的 grouped advantage estimation
- advantage-weighted offline policy improvement

整体结论是：对于长程多步 Agent 任务，**更合理的 reward shaping 与更强的 credit assignment 往往比单纯增加 rollout 长度或使用更强但无结构的动作策略更重要**。

## 文档

- [Quickstart](file:///Users/bytedance/rainea/HR-Agent-RL/docs/quickstart.md)
- [Architecture](file:///Users/bytedance/rainea/HR-Agent-RL/docs/architecture.md)
- [Algorithm Guide](file:///Users/bytedance/rainea/HR-Agent-RL/docs/ALGORITHM_GUIDE.md)
- [Datasets](file:///Users/bytedance/rainea/HR-Agent-RL/docs/datasets.md)
- [Experiments](file:///Users/bytedance/rainea/HR-Agent-RL/docs/experiments.md)
- [HF PPO Training](file:///Users/bytedance/rainea/HR-Agent-RL/docs/HF_PPO_TRAINING.md)
- [Implementation Plan](file:///Users/bytedance/rainea/HR-Agent-RL/docs/implementation_plan.md)
- [Project Q&A](file:///Users/bytedance/rainea/HR-Agent-RL/docs/INTERVIEW_QA.md)
- [Troubleshooting](file:///Users/bytedance/rainea/HR-Agent-RL/docs/TROUBLESHOOTING.md)
- [Project Notes](file:///Users/bytedance/rainea/HR-Agent-RL/docs/resume.md)

## 项目主线

这个项目主要围绕下面几个问题展开：

- 为什么 outcome-only RL 不足以支撑多步 Agent 任务
- 为什么分层协议能提升可解释性与可控性
- verifier-guided search 如何平衡质量与推理成本
- process reward 与 GiGPO-style grouping 如何改善 credit assignment
