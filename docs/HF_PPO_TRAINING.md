# HF PPO 训练说明

## 目标

本文档说明 `HR-Agent-RL` 中基于 HuggingFace causal LM 的结构化 token-level PPO 训练实现如何工作、如何配置、如何运行，以及训练产物会输出什么。

当前实现聚焦于四阶段结构化输出：

- `plan`
- `action`
- `verify`
- `reflect`

模型被要求输出：

```xml
<plan>...</plan>
<action>...</action>
<verify>...</verify>
<reflection>...</reflection>
```

然后训练器会利用 rollout 阶段产生的多头 advantage，把四段结构映射到 token-level PPO 信号。

## 训练结构

HF 训练器的入口在 [hf_trainer.py](file:///Users/bytedance/rainea/HR-Agent-RL/src/hr_agent_rl/training/hf_trainer.py)。

完整训练栈包含：

- 当前策略模型 `policy_model`
- 旧策略快照 `old_policy`
- 参考模型 `reference_model`
- LM backbone 上方附加的 `value_head`
- token-level PPO clip objective
- KL 惩罚
- value regression
- entropy bonus
- 行为克隆辅助损失 `BC auxiliary loss`

## 数据流

### 1. rollout 产生结构化轨迹

rollout 阶段会记录：

- `plan / action / verify / reflection`
- `head_rewards`
- `head_advantages`

### 2. 构造结构化 target

训练前，每一步会被转换为：

```xml
<plan>...</plan>
<action>...</action>
<verify>...</verify>
<reflection>...</reflection>
```

训练器会记录每个 head 对应的字符 span，再通过 tokenizer 的 `offset_mapping` 映射到 token span。

### 3. 生成 token 级监督信号

对于每个 token：

- 计算是否落在某个 head 的 span 内
- 读取对应 head 的 `combined_advantage`
- 生成：
  - `ppo_weights`
  - `token_advantages`
  - `token_returns`
  - `head_weights`
  - `head_advantages`

### 4. 计算训练损失

训练时同时计算：

- `ppo_loss`
- `value_loss`
- `kl_loss`
- `entropy_bonus`
- `bc_loss`

以及每个 head 的：

- `head_policy_losses[plan]`
- `head_policy_losses[action]`
- `head_policy_losses[verify]`
- `head_policy_losses[reflect]`

总损失为：

```text
total_loss
= ppo_loss
+ value_coefficient * value_loss
+ kl_coefficient * kl_loss
- entropy_coefficient * entropy_bonus
+ bc_coefficient * bc_loss
```

## 配置字段

HF PPO 使用下列配置：

- `neural_model_name`
- `hf_reference_model_name`
- `hf_learning_rate`
- `hf_epochs`
- `hf_max_length`
- `hf_ppo_clip_range`
- `hf_kl_coefficient`
- `hf_value_coefficient`
- `hf_entropy_coefficient`
- `hf_grad_clip_norm`
- `hf_bc_coefficient`
- `hf_use_lora`
- `hf_lora_r`
- `hf_lora_alpha`
- `hf_lora_dropout`
- `hf_lora_target_modules`
- `hf_gradient_accumulation_steps`
- `hf_mixed_precision`
- `hf_resume_from_checkpoint`

示例配置文件：

- [smoke_webshop_hf.json](file:///Users/bytedance/rainea/HR-Agent-RL/configs/smoke_webshop_hf.json)
- [full_webshop_hf.json](file:///Users/bytedance/rainea/HR-Agent-RL/configs/full_webshop_hf.json)
- [smoke_webshop_distilgpt2_hf.json](file:///Users/bytedance/rainea/HR-Agent-RL/configs/smoke_webshop_distilgpt2_hf.json)
- [smoke_webshop_tinyllama_hf.json](file:///Users/bytedance/rainea/HR-Agent-RL/configs/smoke_webshop_tinyllama_hf.json)
- [full_webshop_distilgpt2_hf.json](file:///Users/bytedance/rainea/HR-Agent-RL/configs/full_webshop_distilgpt2_hf.json)

## 如何运行

### 1. 安装依赖

```bash
cd /Users/bytedance/rainea/HR-Agent-RL
source .venv/bin/activate
pip install -e '.[dev,train]'
```

### 2. 运行 HF 训练

```bash
python scripts/train_hf_policy.py --config configs/smoke_webshop_hf.json
```

如果本地没有 `torch` 或 `transformers`，训练器会返回：

- `hf_status = unavailable`

如果配置里没有填写 `neural_model_name`，训练器会返回：

- `hf_status = disabled`

如果启用了 `hf_use_lora = true`，训练器会将 backbone 包装为 PEFT LoRA 模型，并在训练结果中额外输出：

- `lora_enabled`
- `trainable_parameters`
- `total_parameters`

如果启用了训练工程增强，训练结果中还会记录：

- `gradient_accumulation_steps`
- `effective_batch_size`
- `mixed_precision`
- `start_epoch`
- `resumed_from_checkpoint`
- `resume_checkpoint_path`
- `training_state_path`

## 输出产物

HF PPO 训练会在 `outputs/training/` 下输出：

- `*_training.json`
- `*_preferences.json`
- `*_multihead_policy.json`
- `*_hf/`

其中 `*_hf/` 目录中会保存：

- HF backbone 权重
- tokenizer
- `value_head.pt`

## 训练结果字段

`hf_training` 中会包含：

- `status`
- `num_samples`
- `checkpoint_dir`
- `model_name`
- `reference_model_name`
- `training_type`
- `loss_curve`
- `ppo_loss_curve`
- `value_loss_curve`
- `kl_loss_curve`
- `entropy_curve`
- `bc_loss_curve`
- `head_loss_curves`
- `samples_by_head`

## 当前边界

这套实现已经是完整的 token-level PPO 训练代码，而不再只是 weighted CE skeleton。

但要注意两点：

1. 当前项目默认环境里未必安装了 `torch` 与 `transformers`。
2. 如果本地无法下载 `neural_model_name` 对应的模型权重，HF 训练状态会变成 `load_failed`。

因此：

- 代码已经完整接入
- 实际训练是否能跑，取决于你本地的依赖和模型可获取性

## 本机验证建议

基于当前这台使用 `MPS` 的机器，建议优先顺序如下：

1. `smoke_webshop_hf.json`
2. `smoke_webshop_distilgpt2_hf.json`
3. `smoke_webshop_tinyllama_hf.json`
4. `full_webshop_hf.json`
5. `full_webshop_distilgpt2_hf.json`

其中：

- `distilgpt2` 在 smoke 规模下更适合做稳定验证
- `TinyLlama` 可以成功下载和加载，但在当前机器上训练启动成本更高
- `full + 更大模型` 更适合作为离线长作业，而不是交互式快速验证
