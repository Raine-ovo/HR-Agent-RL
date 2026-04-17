from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
from typing import Any


def serialize_dataclass(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, list):
        return [serialize_dataclass(item) for item in value]
    if isinstance(value, dict):
        return {key: serialize_dataclass(item) for key, item in value.items()}
    return value


def dumps_pretty(value: Any) -> str:
    return json.dumps(serialize_dataclass(value), ensure_ascii=False, indent=2)


def clone_serialized(value: Any) -> Any:
    return json.loads(json.dumps(serialize_dataclass(value), ensure_ascii=False))


def serialize_many(values: list[Any]) -> list[Any]:
    return [serialize_dataclass(value) for value in values]


def serialize_mapping(mapping: dict[str, Any]) -> dict[str, Any]:
    return {key: serialize_dataclass(value) for key, value in mapping.items()}


def as_json_bytes(value: Any) -> bytes:
    return dumps_pretty(value).encode("utf-8")
