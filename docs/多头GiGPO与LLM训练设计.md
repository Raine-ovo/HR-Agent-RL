# 多头 GiGPO 与 LLM 训练设计

## 1. 文档目标

本文档给出一个面向 `HR-Agent-RL` 的升级方案：将当前的单标量 reward、单一 advantage、表格式 policy update，升级为：

- 面向 `plan / action / verify / reflection` 四阶段决策的多头 reward 建模
- 面向四个 head 的 GiGPO 风格双层 credit assignment
- 面向 LLM 的多头 policy loss、value loss 与一致性约束

本文档是设计说明，不代表当前仓库已经实现该方案。当前仓库仍以规则/启发式 rollout 和表格式偏好更新为主。

## 2. 当前实现的局限

当前版本的主链路是：

```text
rollout
 -> process reward
 -> grouped advantage estimation
 -> policy_targets
 -> table-based preference update
```

当前版本存在三个关键限制：

1. `plan / verify / reflection` 只是中间结构化文本，不直接参与训练。
2. reward 虽然被拆成多个分量，但最终通过 `RewardBreakdown.total` 压缩为单一 scalar reward。
3. 训练层更新的是 `preference_table`，而不是 LLM 参数，因此训练结果不会直接通过反向传播影响 LLM。

因此，当前系统更准确地说是一个研究型原型，而不是端到端的 LLM-RL 训练框架。

## 3. 升级目标

升级后的系统目标如下：

1. 将四阶段决策都纳入训练，而不仅仅训练 `action`。
2. 保留 GiGPO 的双层 credit assignment 思想，但改成 per-head 版本。
3. 将训练对象从表格式偏好更新，升级为真正的 LLM 参数优化。
4. 保留结构化 reward 的可解释性，同时避免训练阶段被压缩成单一黑盒标量。

## 4. 核心思想

### 4.1 四个决策 head

定义四个决策 head：

- `h = plan`
- `h = action`
- `h = verify`
- `h = reflect`

对每一个时间步 `t`，LLM 生成一个结构化输出：

```xml
<plan>...</plan>
<action>...</action>
<verify>...</verify>
<reflection>...</reflection>
```

于是每一步的输出可以拆成四段：

- `y_t^plan`
- `y_t^action`
- `y_t^verify`
- `y_t^reflect`

### 4.2 每个 head 各自拥有 reward 与 advantage

每个 head 对应一个 head-specific reward：

```text
r_t^plan
r_t^action
r_t^verify
r_t^reflect
```

每个 head 再分别进入 GiGPO 的双层 advantage 计算，得到：

```text
A_epi^plan(t),    A_step^plan(t)
A_epi^action(t),  A_step^action(t)
A_epi^verify(t),  A_step^verify(t)
A_epi^reflect(t), A_step^reflect(t)
```

这意味着：

- 不是 `4 * 2 = 8` 条轨迹
- 而是 `4 个 head * 2 类 credit signal = 8 组 advantage 分量`

训练时，每个 head 会先把自己的两类 advantage 合成一个最终训练信号：

```text
A_t^h = lambda_epi^h * A_epi^h(t) + lambda_step^h * A_step^h(t) + lambda_local^h * r_t^h
```

其中 `h in {plan, action, verify, reflect}`。

## 5. 状态表示与输出形式

### 5.1 状态输入

每一步的状态输入定义为：

```text
x_t = Encode(observation_t, memory_t, previous_actions_t, task_metadata_t)
```

其中：

- `observation_t`：当前环境 observation
- `memory_t`：短期工作记忆或历史摘要
- `previous_actions_t`：最近若干步动作历史
- `task_metadata_t`：任务环境元信息

### 5.2 结构化输出

建议所有 LLM 输出采用明确的 XML 风格边界，方便切 token span：

```xml
<plan>...</plan>
<action>...</action>
<verify>...</verify>
<reflection>...</reflection>
```

这样训练时可以准确切分：

- `log p(y_t^plan | x_t)`
- `log p(y_t^action | x_t, y_t^plan)`
- `log p(y_t^verify | x_t, y_t^plan, y_t^action)`
- `log p(y_t^reflect | x_t, y_t^plan, y_t^action, y_t^verify)`

## 6. Reward 设计

这里的 reward 不是当前仓库中的 6 个基础项的简单复制，而是由基础 reward component 重新组合，形成四个 head-specific reward。

### 6.1 基础 reward component

当前系统已具备的基础分量包括：

- `outcome_reward`
- `action_validity_reward`
- `tool_selection_reward`
- `plan_alignment_reward`
- `efficiency_penalty`
- `reflection_recovery_reward`

此外，为了支撑 `verify` 与 `reflect` 的训练，需要增加若干额外指标：

- `search_gain`
- `retry_gain`
- `false_safe_penalty`
- `false_alarm_penalty`
- `novelty_reward`
- `repeated_failure_penalty`

### 6.2 Plan 头奖励

`plan` 头训练的目标是让 plan 更能指导后续动作并减少错误路径。

定义：

```text
r_t^plan
= alpha1 * align(plan_t, action_t)
+ alpha2 * valid(action_t)
+ alpha3 * future_success_t
- alpha4 * premature_terminal_t
- alpha5 * repeated_bad_plan_t
```

解释：

- `align(plan_t, action_t)`：plan 与 action 是否一致
- `valid(action_t)`：该 plan 导致的 action 是否合法
- `future_success_t`：该 plan 是否把轨迹带向更高回报后缀
- `premature_terminal_t`：是否引导过早结束
- `repeated_bad_plan_t`：是否重复失败 plan

建议初始权重：

```text
alpha1 = 0.35
alpha2 = 0.20
alpha3 = 0.30
alpha4 = 0.10
alpha5 = 0.05
```

### 6.3 Action 头奖励

`action` 头训练的目标是学习真正改善环境状态的动作。

定义：

```text
r_t^action
= beta1 * env_reward_t
+ beta2 * action_valid_t
+ beta3 * tool_bonus_t
+ beta4 * target_progress_t
- beta5 * repeat_action_penalty_t
- beta6 * efficiency_cost_t
```

解释：

- `env_reward_t`：环境原始奖励
- `action_valid_t`：动作是否合法
- `tool_bonus_t`：工具选择是否合理
- `target_progress_t`：动作是否让状态更接近目标
- `repeat_action_penalty_t`：是否重复无效动作
- `efficiency_cost_t`：步数成本

建议初始权重：

```text
beta1 = 0.35
beta2 = 0.20
beta3 = 0.10
beta4 = 0.20
beta5 = 0.10
beta6 = 0.05
```

### 6.4 Verify 头奖励

`verify` 头训练的目标不是生成好看的验证文本，而是学习局部风险判断能力。

定义：

```text
r_t^verify
= gamma1 * calibration_t
+ gamma2 * search_gain_t
+ gamma3 * retry_gain_t
- gamma4 * false_safe_t
- gamma5 * false_alarm_t
```

解释：

- `calibration_t`：风险判断是否和真实结果匹配
- `search_gain_t`：触发 search 后是否提升行为质量
- `retry_gain_t`：触发 retry 后是否改善结果
- `false_safe_t`：高风险却判断安全
- `false_alarm_t`：低风险却错误报警

建议初始权重：

```text
gamma1 = 0.45
gamma2 = 0.20
gamma3 = 0.15
gamma4 = 0.15
gamma5 = 0.05
```

### 6.5 Reflect 头奖励

`reflect` 头训练的目标是学习失败恢复策略。

定义：

```text
r_t^reflect
= delta1 * recovery_success_t
+ delta2 * novelty_t
+ delta3 * next_step_gain_t
- delta4 * repeated_failure_t
- delta5 * delay_cost_t
```

解释：

- `recovery_success_t`：反思后是否帮助恢复成功
- `novelty_t`：下一步是否避免重复旧错误
- `next_step_gain_t`：反思后下一步是否更优
- `repeated_failure_t`：反思后是否仍走相同失败路径
- `delay_cost_t`：拖延成本

建议初始权重：

```text
delta1 = 0.40
delta2 = 0.20
delta3 = 0.20
delta4 = 0.15
delta5 = 0.05
```

### 6.6 保留总标量用于日志

为了和现有指标兼容，可以保留一个总标量 reward：

```text
R_t_scalar
= rho_plan * r_t^plan
+ rho_action * r_t^action
+ rho_verify * r_t^verify
+ rho_reflect * r_t^reflect
```

建议：

```text
rho_plan = 0.20
rho_action = 0.40
rho_verify = 0.20
rho_reflect = 0.20
```

注意：

- `R_t_scalar` 只用于日志、评估、回归现有实验指标
- 真正训练时应保留四个 head reward，而不是只训练这个总分

## 7. 多头 GiGPO 设计

### 7.1 单头 GiGPO 的当前思路

当前仓库中的 GiGPO 思路是：

1. 对 trajectory 做 episode-level grouping
2. 对 step 做 observation anchor 级 grouping
3. 分别算 episode advantage 和 step advantage
4. 再合成单一 `combined_advantage`

### 7.2 多头 GiGPO 的升级版

升级后，不再只对一个 scalar reward 做 grouping，而是对每个 head 的 reward 分别做 grouping。

对每个 head `h`：

#### Episode grouping

```text
G_epi^h(group) = grouped episode returns for head h
A_epi^h(t) = G_epi^h(t) - baseline_epi^h(group_t)
```

#### Step grouping

```text
G_step^h(anchor) = grouped step rewards for head h
A_step^h(t) = r_t^h - baseline_step^h(anchor_t)
```

#### 合成最终 head advantage

```text
A_t^h
= lambda_epi^h * A_epi^h(t)
+ lambda_step^h * A_step^h(t)
+ lambda_local^h * r_t^h
```

推荐初始值：

```text
lambda_epi^h = 0.35
lambda_step^h = 0.45
lambda_local^h = 0.20
```

### 7.3 结果结构

`MultiHeadGiGPOPlusAdvantageEstimator` 建议输出：

```json
{
  "plan": {
    "episode_advantage": "...",
    "step_advantage": "...",
    "combined_advantage": "..."
  },
  "action": {
    "episode_advantage": "...",
    "step_advantage": "...",
    "combined_advantage": "..."
  },
  "verify": {
    "episode_advantage": "...",
    "step_advantage": "...",
    "combined_advantage": "..."
  },
  "reflect": {
    "episode_advantage": "...",
    "step_advantage": "...",
    "combined_advantage": "..."
  }
}
```

## 8. LLM 训练损失函数

### 8.1 基本思想

如果训练对象是 LLM，那么更新对象不再是 `preference_table`，而是 LLM 参数 `theta`。

每个 head 对应一段生成文本，于是每个 head 都可以定义自己的 policy loss。

### 8.2 Per-head policy gradient loss

对 head `h`，定义：

```text
L_policy^h
= - E_t [ A_t^h * log pi_theta(y_t^h | x_t, y_t^{<h}) ]
```

更具体地：

```text
L_plan
= - E_t [ A_t^plan * log pi_theta(y_t^plan | x_t) ]

L_action
= - E_t [ A_t^action * log pi_theta(y_t^action | x_t, y_t^plan) ]

L_verify
= - E_t [ A_t^verify * log pi_theta(y_t^verify | x_t, y_t^plan, y_t^action) ]

L_reflect
= - E_t [ A_t^reflect * log pi_theta(y_t^reflect | x_t, y_t^plan, y_t^action, y_t^verify) ]
```

### 8.3 PPO 版本

如果采用 PPO 风格训练，可定义每个 head 的 ratio：

```text
r_t^h(theta)
= exp(
    log pi_theta(y_t^h | context_t^h)
    - log pi_theta_old(y_t^h | context_t^h)
)
```

则每个 head 的 PPO loss：

```text
L_ppo^h
= - E_t [
    min(
      r_t^h(theta) * A_t^h,
      clip(r_t^h(theta), 1 - epsilon, 1 + epsilon) * A_t^h
    )
]
```

### 8.4 Value loss

每个 head 可以带一个 value 分支：

```text
L_value^h
= 1/2 * E_t [ (V_h(x_t) - G_t^h)^2 ]
```

其中：

- `V_h(x_t)`：head-specific value
- `G_t^h`：该 head 的 return

### 8.5 KL 正则

为了让训练不偏离 reference model 太远：

```text
L_kl^h
= E_t [ KL( pi_theta^h(.|x_t) || pi_ref^h(.|x_t) ) ]
```

在实现上也可使用 logprob 差的近似形式。

### 8.6 一致性损失

为了避免四个 head 各学各的，建议加入一致性项：

#### Plan-Action 一致性

```text
L_plan_action
= E_t [ 1 - align(plan_t, action_t) ]
```

#### Verify-Reflect 一致性

```text
L_verify_reflect
= E_t [ BCE(reflect_supports_recovery_t, high_risk_label_t) ]
```

总一致性损失：

```text
L_consistency
= kappa_pa * L_plan_action
+ kappa_vr * L_verify_reflect
```

### 8.7 总损失

推荐的总损失：

```text
L_total
= eta_plan * L_policy^plan
+ eta_action * L_policy^action
+ eta_verify * L_policy^verify
+ eta_reflect * L_policy^reflect
+ beta_value * (L_value^plan + L_value^action + L_value^verify + L_value^reflect)
+ beta_kl * (L_kl^plan + L_kl^action + L_kl^verify + L_kl^reflect)
+ beta_consistency * L_consistency
```

建议初始权重：

```text
eta_plan = 0.20
eta_action = 0.40
eta_verify = 0.20
eta_reflect = 0.20

beta_value = 0.25
beta_kl = 0.05
beta_consistency = 0.10
```

## 9. 候选化与生成式训练的关系

本设计支持两条路线：

### 路线 A：生成式 RL

- 直接对自由文本输出做 LLM RL
- 不要求 `plan / verify / reflect` 候选化
- 需要 token-level logprob、PPO/GRPO loss、reference model

### 路线 B：候选化 + 排序式训练

- 先把 `plan / verify / reflect` 做模板化或候选化
- 然后每个 head 做打分排序或 pairwise preference 学习
- 更适合作为当前仓库的最小升级版

本文档重点描述生成式 LLM-RL 设计，但也认可候选化路线作为工程可落地的过渡方案。

## 10. 数据记录格式建议

每个 `StepRecord` 建议增加：

```json
{
  "head_rewards": {
    "plan": 0.0,
    "action": 0.0,
    "verify": 0.0,
    "reflect": 0.0
  },
  "head_advantages": {
    "plan": {
      "episode": 0.0,
      "step": 0.0,
      "combined": 0.0
    },
    "action": {
      "episode": 0.0,
      "step": 0.0,
      "combined": 0.0
    },
    "verify": {
      "episode": 0.0,
      "step": 0.0,
      "combined": 0.0
    },
    "reflect": {
      "episode": 0.0,
      "step": 0.0,
      "combined": 0.0
    }
  },
  "token_spans": {
    "plan": [0, 18],
    "action": [19, 31],
    "verify": [32, 51],
    "reflect": [52, 67]
  }
}
```

其中 `token_spans` 用于训练时对不同 head 的 token span 做 logprob 切分。

## 11. 代码结构升级建议

### 11.1 `core/schema.py`

新增：

- `HeadRewardRecord`
- `HeadAdvantageRecord`
- `StructuredTokenSpan`

扩展：

- `StepRecord`
- `Trajectory`

### 11.2 `rewards/`

新增：

- `rewards/head_rewards.py`
- `rewards/verify_metrics.py`
- `rewards/reflection_metrics.py`

### 11.3 `algorithms/`

新增：

- `algorithms/multihead_grouping.py`
- `algorithms/multihead_gigpo_plus.py`

作用：

- 对四个 head 分别做 grouping
- 输出 per-head advantage

### 11.4 `training/`

新增：

- `training/llm_policy.py`
- `training/llm_objective.py`
- `training/llm_trainer.py`
- `training/reference_model.py`

作用：

- 管理 LLM forward
- 计算 old logprob 和 current logprob
- 计算 PPO / policy gradient / KL / value loss

### 11.5 `rollout/`

扩展：

- `rollout/protocol.py`
- `rollout/collector.py`

需要新增：

- 记录四段结构的 token span
- 记录 per-head reward 的中间量
- 记录 verifier 触发 search/retry 的收益统计

## 12. 最小落地路径

为了降低工程复杂度，建议分三阶段实施。

### 阶段 1：多头 reward + 多头 GiGPO

目标：

- 不改 LLM，不改生成逻辑
- 先把 `plan/action/verify/reflect` 四个 head reward 和 advantage 跑通

产出：

- `head_rewards`
- `head_advantages`
- `multihead_policy_targets`

### 阶段 2：多头表格式策略

目标：

- 不训练 LLM
- 先用四个表格式 head 验证多头 reward 是否合理

产出：

- `plan_preference_table`
- `action_preference_table`
- `verify_preference_table`
- `reflect_preference_table`

### 阶段 3：真正 LLM-RL

目标：

- 将训练对象切换成 LLM 参数
- 用 per-head advantage 驱动 PPO 或 GRPO 训练

产出：

- checkpoint
- per-head reward report
- per-head loss report

## 13. 设计收益

相较当前单头、单标量训练，这套多头设计有四个收益：

1. `plan` 从辅助文本升级为真正受监督的决策变量。
2. `verify` 不再只是解释性结构，而是风险感知策略。
3. `reflection` 不再只是日志，而是恢复策略的一部分。
4. GiGPO 从单一 credit assignment 升级成多头 credit assignment，更适合长程多步 Agent。

## 14. 风险与难点

这套设计也会带来明确复杂度：

1. reward 设计更难，需要避免四头互相冲突。
2. token span 切分必须稳定，否则 head-specific logprob 不准确。
3. verify 与 reflect 的 reward 会比 action 更噪声。
4. 多头 PPO 的训练稳定性要求更高。

因此建议先按“三阶段落地路径”推进，而不是一步到位改成完整 LLM-RL 系统。

## 15. 总结

当前仓库的单头设计更像：

```text
结构化 reward shaping + grouped advantage + 表格式 policy update
```

升级后的目标则是：

```text
四阶段决策建模
+ per-head reward
+ per-head GiGPO advantage
+ per-head policy loss
+ LLM parameter update
```

这意味着项目将从“研究型原型”进一步升级为“真正训练多阶段决策 LLM 的 RL 框架”。
