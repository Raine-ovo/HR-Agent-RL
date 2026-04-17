from hr_agent_rl.environments.factory import build_environments


def test_environment_factory_builds_benchmarks():
    webshop_envs = build_environments("webshop", "data/smoke/webshop/tasks.json")
    gaia_envs = build_environments("gaia", "data/smoke/gaia/tasks.json")
    assert len(webshop_envs) == 10
    assert len(gaia_envs) == 10
