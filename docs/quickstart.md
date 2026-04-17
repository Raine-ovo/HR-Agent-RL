# 快速开始

## 目标

在本地快速运行 baseline 或完整分层 Agent rollout，并生成实验、训练与分析产物。

## 环境准备

```bash
cd /Users/bytedance/rainea/HR-Agent-RL
python3 -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

如果你要启用 PyTorch 多头训练器：

```bash
pip install -e .[dev,train]
```

## 运行 Baseline Rollout

```bash
python scripts/run_rollout.py --config configs/baseline_webshop.json
```

## 运行完整分层 Rollout

```bash
python scripts/run_rollout.py --config configs/full_webshop.json
python scripts/run_rollout.py --config configs/full_gaia.json
```

## 运行 Smoke 实验套件

```bash
python scripts/run_experiment.py --config configs/experiment_suite_smoke.json
```

## 运行完整实验套件

```bash
python scripts/run_experiment.py --config configs/experiment_suite.json
python scripts/analyze_results.py
```

## 训练轻量策略改进器

```bash
python scripts/train_policy.py --config configs/smoke_webshop.json
```

如果你要直接走 HuggingFace token-level PPO 配置：

```bash
python scripts/train_hf_policy.py --config configs/smoke_webshop_hf.json
```

当前 `smoke_webshop_hf.json` 已默认启用 LoRA/PEFT；如果你想跑更完整的数据规模，可以直接使用：

```bash
python scripts/train_hf_policy.py --config configs/full_webshop_hf.json
```

如果你希望把 HF 训练作为后台长作业运行：

```bash
bash scripts/run_hf_long_job.sh configs/smoke_webshop_distilgpt2_hf.json
bash scripts/run_hf_long_job.sh configs/smoke_webshop_tinyllama_hf.json
```

也可以直接用包装脚本：

```bash
bash scripts/run_smoke_distilgpt2_bg.sh
bash scripts/run_smoke_tinyllama_bg.sh
bash scripts/run_full_tinyllama_bg.sh
```

日志和 PID 会写到：

- `outputs/long_jobs/*.log`
- `outputs/long_jobs/*.pid`
- `outputs/long_jobs/*.meta`

当前训练命令会执行三件事：

- 运行 rollout 并生成多头 advantage
- 训练多头表格式策略，并将产物写入 `outputs/training/*_multihead_policy.json`
- 如果环境中安装了 `torch`，则继续训练 PyTorch 多头 scorer，并写出 `.pt` checkpoint
- 如果配置里填入 `neural_model_name`，且环境中安装了 `transformers`，则继续训练一个结构化 XML 输出的 HuggingFace causal LM，并启用 token-level PPO、reference model、value head、KL 和 BC auxiliary loss

训练后的表格式策略会被重新接回 rollout actor，训练结果中会额外包含一份 `improved_rollout_metrics`，用于比较策略回流后的指标变化。

如果你想跑全量 benchmark：

```bash
python scripts/train_policy.py --config configs/full_webshop.json
```

## 生成 benchmark 数据

```bash
python scripts/generate_benchmark_data.py
```

该脚本会生成：

- `data/webshop`
- `data/gaia`
- `data/hard/webshop`
- `data/hard/gaia`
- `data/smoke/webshop`
- `data/smoke/gaia`
- `data/hard/smoke/webshop`
- `data/hard/smoke/gaia`

## Hard TinyLlama 长作业

如果你要在后台跑 `TinyLlama` 的 `hard webshop full`：

```bash
bash scripts/run_full_hard_tinyllama_bg.sh
```

如果你要从已有 checkpoint 续跑：

```bash
bash scripts/run_full_hard_tinyllama_resume_bg.sh
```

对应配置文件：

- `configs/full_hard_webshop_tinyllama_hf.json`
- `configs/full_hard_webshop_tinyllama_hf_resume.json`

续跑配置默认会读取这个 checkpoint 目录：

- `outputs/training/full_hard_webshop_tinyllama_hf_multihead_policy_hf`

后台长作业文件：

- `outputs/long_jobs/full_hard_webshop_tinyllama_hf.log`
- `outputs/long_jobs/full_hard_webshop_tinyllama_hf.meta`
- `outputs/long_jobs/full_hard_webshop_tinyllama_hf.pid`
- `outputs/long_jobs/full_hard_webshop_tinyllama_hf_resume.log`
- `outputs/long_jobs/full_hard_webshop_tinyllama_hf_resume.meta`
- `outputs/long_jobs/full_hard_webshop_tinyllama_hf_resume.pid`

## 输出文件

所有运行结果都会写入 `outputs/`：

- `outputs/rollouts/*.json`：轨迹与 rollout 结果
- `outputs/experiments/*.json`：实验汇总指标与对比结果
- `outputs/experiments/*.md`：Markdown 报告
- `outputs/training/*_training.json`：训练汇总
- `outputs/training/*_preferences.json`：偏好样本导出
- `outputs/training/*_multihead_policy.json`：多头策略更新结果与 policy table
- `outputs/training/*.pt`：PyTorch 多头训练 checkpoint（当安装 `torch` 时生成）
- `outputs/training/*_hf/`：HuggingFace token-level PPO trainer 导出的模型目录（当安装 `transformers` 且配置 `neural_model_name` 时生成）
- `outputs/logs/*.log`：运行日志
- `outputs/memory/*.tsv`：memory 持久化记录
