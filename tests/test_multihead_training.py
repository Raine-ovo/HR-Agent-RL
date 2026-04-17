from hr_agent_rl.cli.commands import run_train_command
from hr_agent_rl.core.config import load_rollout_config
from hr_agent_rl.rollout.collector import HierarchicalRolloutEngine
from hr_agent_rl.training.hf_trainer import build_structured_generation_samples, build_structured_target
from hr_agent_rl.training.policy import MultiHeadPreferencePolicy
from hr_agent_rl.training.trainer import PolicyTrainer
from hr_agent_rl.training.torch_trainer import build_pairwise_samples


def test_rollout_emits_multihead_outputs():
    rollout = HierarchicalRolloutEngine(load_rollout_config("configs/smoke_webshop.json")).run()
    multihead = rollout["algorithm_outputs"]["multihead"]
    assert "heads" in multihead
    assert set(multihead["heads"].keys()) == {"plan", "action", "verify", "reflect"}
    assert multihead["policy_targets"]


def test_multihead_policy_updates_all_heads():
    policy = MultiHeadPreferencePolicy()
    fit_result = policy.fit(
        [
            {
                "state_key": "webshop::task::1::plan",
                "task_id": "task",
                "environment": "webshop",
                "step_index": 1.0,
                "head": "plan",
                "candidate": "search first",
                "candidates": ["search first", "finish now"],
                "combined_advantage": 0.9,
                "success": "true",
            },
            {
                "state_key": "webshop::task::1::action",
                "task_id": "task",
                "environment": "webshop",
                "step_index": 1.0,
                "head": "action",
                "candidate": "search[item]",
                "candidates": ["search[item]", "answer[done]"],
                "combined_advantage": 1.1,
                "success": "true",
            },
        ]
    )
    assert fit_result["num_updates"] == 2
    assert policy.summary()["heads"]["plan"]["num_state_candidates"] == 1
    assert policy.summary()["heads"]["action"]["num_state_candidates"] == 1


def test_policy_trainer_reports_multihead_and_feedback_metrics():
    result = PolicyTrainer(load_rollout_config("configs/smoke_webshop.json")).train()
    assert "multihead_policy_update" in result
    assert "improved_rollout_metrics" in result
    assert "policy_artifact_path" in result
    assert result["neural_training"]["status"] in {"trained", "skipped", "unavailable", "disabled"}


def test_pairwise_samples_include_value_targets():
    rollout = HierarchicalRolloutEngine(load_rollout_config("configs/smoke_webshop.json")).run()
    samples = build_pairwise_samples(rollout)
    assert samples
    sample = samples[0]
    assert "value_target" in sample
    assert "episode_target" in sample
    assert "step_target" in sample
    assert "local_target" in sample


def test_train_command_reports_multihead_summary():
    summary = run_train_command("configs/smoke_webshop.json")
    assert "multihead_targets" in summary
    assert "neural_status" in summary
    assert "hf_status" in summary


def test_hf_structured_samples_use_xml_targets():
    rollout = HierarchicalRolloutEngine(load_rollout_config("configs/smoke_webshop.json")).run()
    samples = build_structured_generation_samples(rollout)
    assert samples
    sample = samples[0]
    assert "<plan>" in sample["target"]
    assert "<action>" in sample["target"]
    assert "plan" in sample["spans"]
    assert set(sample["head_advantages"].keys()) == {"plan", "action", "verify", "reflect"}
    assert "sequence_advantage" in sample


def test_build_structured_target_tracks_spans():
    step = {
        "stages": {
            "plan": "search first",
            "action": "search[item]",
            "verify": "check relevance",
            "reflection": "retry broader query",
        }
    }
    target, spans = build_structured_target(step)
    assert target.startswith("<plan>")
    plan_start, plan_end = spans["plan"]
    assert target[plan_start:plan_end] == "search first"


def test_config_includes_hf_ppo_fields():
    config = load_rollout_config("configs/smoke_webshop.json")
    assert config.hf_ppo_clip_range > 0
    assert config.hf_kl_coefficient >= 0
    assert config.hf_value_coefficient >= 0
    assert config.hf_entropy_coefficient >= 0
    assert config.hf_grad_clip_norm > 0
    assert config.hf_bc_coefficient >= 0
    assert config.hf_gradient_accumulation_steps > 0
    assert config.hf_mixed_precision in {"no", "fp16", "bf16", "auto"}


def test_hf_config_file_loads():
    config = load_rollout_config("configs/smoke_webshop_hf.json")
    assert config.neural_model_name
    assert config.hf_reference_model_name
    assert config.training_backend == "hybrid"
    assert config.hf_use_lora is True
    assert config.hf_lora_r > 0
    assert config.hf_gradient_accumulation_steps == 1


def test_full_hf_config_file_loads():
    config = load_rollout_config("configs/full_webshop_hf.json")
    assert config.neural_model_name
    assert config.hf_use_lora is True
    assert config.hf_gradient_accumulation_steps == 2


def test_distilgpt2_and_tinyllama_configs_load():
    distil = load_rollout_config("configs/smoke_webshop_distilgpt2_hf.json")
    tiny = load_rollout_config("configs/smoke_webshop_tinyllama_hf.json")
    assert distil.neural_model_name == "distilgpt2"
    assert tiny.neural_model_name == "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    assert tiny.hf_gradient_accumulation_steps == 4


def test_full_distilgpt2_config_loads():
    config = load_rollout_config("configs/full_webshop_distilgpt2_hf.json")
    assert config.neural_model_name == "distilgpt2"
    assert config.hf_gradient_accumulation_steps == 4


def test_full_tinyllama_config_loads():
    config = load_rollout_config("configs/full_webshop_tinyllama_hf.json")
    assert config.neural_model_name == "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    assert config.hf_use_lora is True
    assert config.hf_gradient_accumulation_steps == 8
