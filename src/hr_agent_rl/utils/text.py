from __future__ import annotations


def normalize_text(value: str) -> str:
    return " ".join(value.strip().lower().split())


def contains_any(text: str, keywords: list[str]) -> bool:
    normalized = normalize_text(text)
    return any(keyword.lower() in normalized for keyword in keywords)


def truncate_text(value: str, limit: int = 120) -> str:
    return value if len(value) <= limit else value[:limit] + "..."


def keyword_overlap(text: str, reference: str) -> int:
    source_tokens = set(normalize_text(text).split())
    reference_tokens = set(normalize_text(reference).split())
    return len(source_tokens & reference_tokens)


def bullet_list(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def text_report(text: str, keywords: list[str]) -> dict[str, object]:
    return {
        "normalized": normalize_text(text),
        "overlap": [keyword for keyword in keywords if keyword.lower() in normalize_text(text)],
        "preview": truncate_text(text, 80),
    }
