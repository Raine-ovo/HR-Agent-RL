# 架构说明

## 总览

HR-Agent-RL 采用一个受 OpenManus-RL 启发、但更偏算法研究的三层结构：

1. benchmark 环境抽象层
2. 分层 rollout 与决策执行层
3. reward、advantage、training、analysis 算法层

项目核心关注的问题不是纯 agent orchestration，而是多步 Agent 任务中的：

- reward sparsity
- credit assignment
- verifier-guided exploration
- offline policy improvement

## 核心流程

```text
Task
 -> Environment Observation
 -> Plan Stage
 -> Candidate Action Generation
 -> Verifier
 -> Adaptive Search / Retry
 -> Environment Step
 -> Process Reward Composer
 -> Trajectory / Memory / Logger
 -> Grouped Advantage Estimation
 -> Offline Policy Improvement
 -> Experiment Report
```

## 模块拆分

### `environments/`

负责统一 `WebShopEnvironment` 与 `GaiaEnvironment` 的接口。

主要职责：

- benchmark 数据加载与 split 管理
- `reset()` / `step()` / `available_actions()`
- observation 格式构造
- 环境元信息与动作合法性管理

### `rollout/`

负责分层协议与多步执行循环。

核心组件：

- `HierarchicalActor`：生成 `plan / action / verify / reflection`
- `AdaptiveBeamSearcher`：在不确定状态下扩展候选动作
- `HierarchicalRolloutEngine`：串联环境、奖励、校验器、搜索和日志
- `TrajectoryStore`：保存 rollout artifact
- `RolloutLogger`：记录 step 级日志
- `retry.py`：处理 fallback 与 recovery 策略

### `rewards/`

负责过程奖励建模。

核心思路是把单一的终局 reward 拆成多个可解释分量：

- `outcome_reward`
- `action_validity_reward`
- `tool_selection_reward`
- `plan_alignment_reward`
- `efficiency_penalty`
- `reflection_recovery_reward`

### `verifiers/`

负责局部风险估计。

`RuleBasedVerifier` 会检测：

- 非法动作
- 重复动作
- tool misuse
- plan-action mismatch
- 高风险状态是否应触发 search 或 retry

### `algorithms/`

负责 rollout 后处理与 advantage estimation。

核心包括：

- trajectory filtering
- grouped episode rewards
- grouped step rewards
- discounted returns
- GiGPO 风格 grouped advantage estimation
- policy target 构造

### `training/`

负责离线策略改进。

当前训练层不是传统大模型 PPO，而是一个更轻量、更适合研究原型的 offline policy improvement 流程：

- 从 rollout 提取 `policy_targets`
- 根据 combined advantage 计算 weighted action score
- 用 advantage-weighted update 更新 policy table
- 输出 objective breakdown、policy summary、top policy actions

### `analysis/`

负责把原始实验结果转成更适合阅读和展示的报告。

主要包括：

- `ExperimentReportBuilder`
- leaderboard
- compare
- casebook
- visualize

## 数据流说明

### 1. 环境到轨迹

环境层产生 observation 和 available actions，rollout 层基于 staged protocol 生成动作并执行，形成 step record 与 trajectory。

### 2. 轨迹到奖励

每一步动作都会经过 process reward composer，得到结构化 reward breakdown。

### 3. 轨迹到 advantage

rollout 结束后，算法层会：

- 聚合 episode-level reward
- 聚合 step-level reward
- 计算 grouped advantage
- 构造 `policy_targets`

### 4. advantage 到训练

训练层使用 `policy_targets` 执行 advantage-weighted offline policy update，并输出：

- `training.json`
- `preferences.json`
- `policy.json`

### 5. 结果到分析

analysis 层把实验输出转成 Markdown 报告、排行榜、对比结果和案例分析。

## 设计取舍

- 使用轻量 benchmark 和离线环境，使项目本地可运行、可面试展示。
- 使用 rule-based verifier，降低依赖真实 LLM backend 的调试成本。
- 使用 grouped advantage + offline policy improvement，突出算法方向而不是纯工程编排。
- 使用 smoke/full 双层 benchmark，兼顾快速开发与完整实验展示。
