from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def outputs_root() -> Path:
    return project_root() / "outputs"


def data_root() -> Path:
    return project_root() / "data"


def docs_root() -> Path:
    return project_root() / "docs"


def src_root() -> Path:
    return project_root() / "src"


def tests_root() -> Path:
    return project_root() / "tests"


def configs_root() -> Path:
    return project_root() / "configs"


def scripts_root() -> Path:
    return project_root() / "scripts"
