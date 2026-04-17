from __future__ import annotations

from hr_agent_rl.tools.base import ToolMetadata


class CatalogTool:
    metadata = ToolMetadata(name="catalog_lookup", description="Retrieve product candidates from a local catalog.", category="shopping")

    def execute(self, query: str = "", catalog: list[str] | None = None) -> str:
        catalog = catalog or []
        hits = self.search(query=query, catalog=catalog)
        return ", ".join(hits) if hits else "No matching product."

    def search(self, query: str, catalog: list[str]) -> list[str]:
        tokens = query.lower().split()
        return [item for item in catalog if any(token in item.lower() for token in tokens)]

    def describe(self) -> dict[str, object]:
        return self.metadata.to_dict()

    def top_match(self, query: str, catalog: list[str]) -> str | None:
        results = self.search(query, catalog)
        return results[0] if results else None

    def result_payload(self, query: str, catalog: list[str]) -> dict[str, object]:
        results = self.search(query, catalog)
        return {"query": query, "num_results": len(results), "results": results}

    def miss_reason(self, query: str, catalog: list[str]) -> str:
        return "matched" if self.search(query, catalog) else "no catalog entries matched query tokens"
