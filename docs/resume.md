# 简历说明

## 项目名称

HR-Agent-RL：面向多步 Agent 任务的分层强化学习研究框架

## 一句话介绍

受 OpenManus-RL 启发，独立实现分层 `plan-action-verify-reflection` rollout、过程奖励建模、verifier 引导搜索与 advantage-weighted offline policy improvement，用于研究长程 Agent 任务中的奖励稀疏与信用分配问题。

## 简历版描述

- 独立实现面向 `WebShop` 与 `GAIA` 的多步 Agent RL 框架，统一环境接口、数据划分、rollout、训练与实验分析链路。
- 将 agent 决策拆分为 `plan / action / verify / reflection` 四阶段协议，并引入 verifier-guided retry 与 adaptive search 提升复杂状态下的决策稳定性。
- 设计过程奖励分解机制，将终局奖励扩展为 `action validity / tool selection / plan alignment / efficiency / recovery` 等 step-level 反馈，缓解 long-horizon 任务中的 reward sparsity。
- 实现 GiGPO 风格 grouped advantage estimation 与 advantage-weighted offline policy update，构建从 trajectory 到 policy target 的轻量策略改进流程。
- 搭建 benchmark、smoke/full 双层评测、实验报告、policy artifact 与测试体系，支持算法消融与面试展示。

## 可量化卖点

- 内置 `WebShop` 与 `GAIA` 两类 benchmark，各 `720` 条任务，支持 `360 / 60 / 300` 的 `train / val / test` 划分。
- 当前仓库包含完整 rollout、training、analysis、report、memory、tools、verifiers、algorithms 多层模块。
- 已补齐自动化测试、实验脚本与训练产物导出，适合用于秋招算法岗项目展示。

## 面试时建议强调的点

- 为什么多步 Agent 任务不能只靠 outcome-only reward。
- 为什么要把 rollout 显式拆成四阶段，而不是直接输出动作。
- verifier、search、retry 如何进入 RL 闭环。
- grouped advantage 与 offline policy improvement 如何改善 credit assignment。
- 这个项目为什么偏算法，而不是纯 agent 工程项目。
