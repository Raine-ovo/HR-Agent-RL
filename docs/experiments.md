# 实验说明

## 实验目标

本项目围绕四类实验问题来组织：

1. baseline rollout 是否足够
2. 分层协议本身是否能提升行为一致性
3. 过程奖励是否能改善 long-horizon task 的学习信号
4. verifier、search、retry、grouped advantage 与 offline policy improvement 是否真的带来收益

## 默认实验套件

当前默认实验配置包括：

- `baseline_webshop`
- `full_webshop`
- `ablation_no_reflection_webshop`
- `ablation_low_alignment_webshop`
- `baseline_gaia`
- `full_gaia`

此外还有 smoke 套件：

- `smoke_webshop`
- `smoke_gaia`

## 核心指标

项目当前主要输出以下指标：

- `success_rate`
- `average_reward`
- `average_steps`
- `invalid_action_rate`
- `verifier_trigger_count`
- `advantage_summary`
- `multihead_advantage_summary`
- `buffer_summary`
- `policy_summary`
- `multihead_policy_summary`
- `objective_breakdown`
- `improved_rollout_metrics`
- `neural_training`
- `hf_training`

如果启用了 HuggingFace 训练后端，`hf_training` 会进一步记录：

- `training_type = token_level_ppo`
- `reference_model_name`
- `ppo_loss_curve`
- `value_loss_curve`
- `kl_loss_curve`
- `entropy_curve`
- `bc_loss_curve`
- `head_loss_curves`

## 推荐消融项

如果继续往算法方向做，最有价值的消融包括：

- 去掉 verifier
- 去掉 process reward 中的 plan alignment term
- 关闭 adaptive beam search
- 关闭 reflection recovery reward
- 去掉 grouped advantage estimation
- 去掉 offline policy improvement

## 输出结果

运行实验后会产生：

- `outputs/experiments/suite_results.json`
- `outputs/experiments/suite_results.md`
- `outputs/training/*_training.json`
- `outputs/training/*_multihead_policy.json`
- `outputs/training/*.pt`
- `outputs/rollouts/*.json`

这些结果可以直接用于：

- 结果对比
- 简历展示
- 面试讲解
- 后续补充 ablation report

## 结果叙事模板

一个比较标准的实验结论可以按下面方式来讲：

- Baseline 往往更贪心，容易在局部状态中犯错且缺少恢复能力。
- 分层协议让动作更一致，也更方便做中间监督。
- Process reward 能显著降低非法动作率，并改善路径质量。
- Verifier-guided branching 在相同预算下通常优于 naive beam expansion。
- Grouped advantage 和 offline policy improvement 能把 rollout 的局部收益更稳定地转成策略层面的改进。
- 多头 reward 与多头 GiGPO 可以把 `plan / action / verify / reflect` 四阶段都转成独立的训练信号。
- 训练后策略如果能回流到 actor，实验里应额外关注 `improved_rollout_metrics`，而不是只看离线训练报告。

## 当前实验定位

这个项目的实验体系更适合被定位为：

- research prototype benchmark
- 算法机制验证平台
- 面向秋招算法岗的可展示 RL 项目

而不是：

- 真实生产平台的线上 A/B 系统
- 大模型分布式训练基础设施
