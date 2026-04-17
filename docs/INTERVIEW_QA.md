# 面试问答

## 1. 这个项目为什么比普通 agent demo 更强？

因为它不是只展示“能不能调工具”，而是覆盖了完整的 Agent RL 闭环：

- benchmark 环境设计
- staged rollout 协议
- 过程奖励建模
- verifier 风险估计
- grouped advantage estimation
- training 与 policy improvement
- evaluation 与 reporting

它更像一个研究型 RL 框架，而不是单纯的 agent orchestration demo。

## 2. 为什么仓库要拆成这么多模块？

因为这个项目想强调“分层可扩展性”，而不是把所有逻辑堆在一个脚本里。

例如：

- `core`：schema、配置校验、基础序列化
- `engines`：推理后端抽象
- `environments`：benchmark 环境包装
- `memory`：工作记忆与中间状态
- `tools`：环境工具与调用接口
- `rollout`：多步执行与编排
- `algorithms`：RL 后处理、advantage 与 returns
- `training`：离线策略改进
- `analysis`：实验报告、排行榜、案例分析

## 3. 这个项目的核心算法点是什么？

核心不是单纯做 agent，而是研究多步 Agent 任务中的 RL 机制：

- process reward
- verifier-guided exploration
- grouped advantage estimation
- advantage-weighted offline policy improvement

也就是说，这个项目更偏“算法机制设计”，而不是“产品型 agent 系统”。

## 4. 为什么 final reward 不够？

因为长程任务 reward 太稀疏，很难把最终成败分配回具体步骤。

例如在 WebShop 中，失败可能来自：

- 搜索词不对
- 误点 distractor 商品
- 找到目标后过早结束

所以我把 reward 分解成多个 step-level 分量，而不是只看 terminal success。

## 5. verifier 是怎么改变探索行为的？

verifier 用来做局部风险估计。

它会结合 observation、动作历史和阶段输出，判断：

- 当前动作是否无效
- 是否在重复之前的失败动作
- 是否存在 plan-action mismatch
- 是否应触发 search 或 retry

这样 rollout 就不是盲目执行，而是带风险感知的探索。

## 6. grouped advantage estimation 的意义是什么？

它主要解决 credit assignment 问题。

我这里同时做了：

- episode-level grouping
- step-level grouping

episode-level advantage 反映整条轨迹的表现，step-level advantage 反映局部状态和动作价值，两者组合后可以形成更稳定的 policy target。

## 7. 为什么 training 这里说的是 offline policy improvement？

因为当前训练层重点不是做大模型 PPO，而是：

- 从 rollout 提取 `policy_targets`
- 根据 combined advantage 计算 weighted score
- 执行 advantage-weighted update
- 生成 policy table、objective breakdown 和 top policy actions

这个设计更适合展示 reward design、credit assignment 和策略改进逻辑。

## 8. 这个项目的后续升级路径是什么？

- 接入真实 LLM backend，把 heuristic actor 替换成真实 policy serving
- 引入更真实的数据与 benchmark 切片，提升评测可信度
- 增加 reward model、preference optimization 或更保守的 offline RL 目标
