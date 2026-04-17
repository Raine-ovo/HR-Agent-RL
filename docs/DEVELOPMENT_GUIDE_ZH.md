# 开发指南

## 主阅读路径

建议按下面顺序看代码：

1. `src/hr_agent_rl/rollout/collector.py`
2. `src/hr_agent_rl/rollout/protocol.py`
3. `src/hr_agent_rl/rewards/composer.py`
4. `src/hr_agent_rl/verifiers/rule_based.py`
5. `src/hr_agent_rl/training/trainer.py`

## 如何增加新 Benchmark

1. 在 `data/<benchmark>/` 下补数据和 split
2. 在 `src/hr_agent_rl/environments/` 下实现环境包装
3. 注册 prompt、动作空间和评测逻辑
4. 增加配置、脚本和测试
