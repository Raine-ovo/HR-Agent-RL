from __future__ import annotations

from hr_agent_rl.memory.base import MemoryRecord


class SummaryMemory:
    def summarize(self, records: list[MemoryRecord]) -> str:
        if not records:
            return ""
        return " | ".join(f"step={item.step}: {item.action}" for item in records[-5:])

    def summarize_reflections(self, records: list[MemoryRecord]) -> str:
        reflections = [item.reflection for item in records if item.reflection]
        return " ; ".join(reflections[-3:])

    def build_context_block(self, records: list[MemoryRecord]) -> str:
        action_summary = self.summarize(records)
        reflection_summary = self.summarize_reflections(records)
        return f"actions={action_summary}\nreflections={reflection_summary}".strip()

    def keyword_summary(self, records: list[MemoryRecord]) -> list[str]:
        counts: dict[str, int] = {}
        for record in records:
            for token in record.action.lower().replace("[", " ").replace("]", " ").split():
                if len(token) <= 3:
                    continue
                counts[token] = counts.get(token, 0) + 1
        ranked = sorted(counts.items(), key=lambda item: item[1], reverse=True)
        return [token for token, _ in ranked[:5]]

    def as_payload(self, records: list[MemoryRecord]) -> dict[str, object]:
        return {
            "summary": self.summarize(records),
            "reflections": self.summarize_reflections(records),
            "keywords": self.keyword_summary(records),
        }
