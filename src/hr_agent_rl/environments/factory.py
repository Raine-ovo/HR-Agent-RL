from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
import json

from hr_agent_rl.environments.env_manager import EnvironmentBundle
from hr_agent_rl.environments.webshop_env import WebShopEnvironment
from hr_agent_rl.environments.gaia_env import GaiaEnvironment


def load_tasks(path: str | Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def build_environments(name: str, dataset_path: str | Path):
    tasks = load_tasks(dataset_path)
    if name == "webshop":
        return [WebShopEnvironment(task) for task in tasks]
    if name == "gaia":
        return [GaiaEnvironment(task) for task in tasks]
    raise ValueError(f"Unsupported environment: {name}")


def build_environment_bundle(name: str, root: str | Path) -> EnvironmentBundle:
    root = Path(root)
    return EnvironmentBundle(
        train=build_environments(name, root / "train.json"),
        val=build_environments(name, root / "val.json"),
        test=build_environments(name, root / "test.json"),
    )
