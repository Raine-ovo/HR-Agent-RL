# 文档总览

HR-Agent-RL 的文档按照“从上手到方法，再到实验和面试输出”的路径组织。

项目整体链路可以概括为：

1. benchmark 数据集准备
2. 分层 rollout 生成
3. verifier 与过程奖励打分
4. grouped advantage estimation
5. offline policy improvement
6. 实验报告与结果分析

建议阅读顺序：

- 根目录 `README.md`：先理解项目定位、方法概览和结果展示
- `quickstart.md`：快速运行 rollout、experiment 和 training
- `architecture.md`：理解模块分层和数据流
- `ALGORITHM_GUIDE.md`：理解 grouped advantage 与算法设计
- `experiments.md`：理解 benchmark、指标和消融设计
- `resume.md` 与 `INTERVIEW_QA.md`：用于简历和面试表达

英文版本文档会保留在 `*_EN.md` 文件中，便于对外展示或双语切换。
