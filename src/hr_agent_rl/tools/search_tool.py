from __future__ import annotations

from hr_agent_rl.tools.base import ToolMetadata


class SearchTool:
    metadata = ToolMetadata(name="search", description="Return canned search results from task context.", category="retrieval")

    def execute(self, query: str = "", context: dict[str, str] | None = None) -> str:
        context = context or {}
        normalized = query.lower().strip()
        return context.get(normalized, "No useful result.")

    def rank_candidates(self, query: str, candidates: list[str]) -> list[str]:
        tokens = query.lower().split()
        return sorted(candidates, key=lambda item: sum(token in item.lower() for token in tokens), reverse=True)

    def describe(self) -> dict[str, object]:
        return self.metadata.to_dict()

    def top_hit(self, query: str, candidates: list[str]) -> str | None:
        ranked = self.rank_candidates(query, candidates)
        return ranked[0] if ranked else None

    def search_payload(self, query: str, candidates: list[str]) -> dict[str, object]:
        ranked = self.rank_candidates(query, candidates)
        return {"query": query, "num_candidates": len(candidates), "ranked": ranked}

    def fallback_message(self, query: str) -> str:
        return f"No useful result for query: {query}"
