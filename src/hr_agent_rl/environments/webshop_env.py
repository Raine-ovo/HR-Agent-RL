from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from hr_agent_rl.core.schema import StepObservation
from hr_agent_rl.environments.base import StepResult


@dataclass(slots=True)
class WebShopTask:
    task_id: str
    goal: str
    query: str
    target_item: str
    catalog: List[Any]
    search_queries: List[str] = field(default_factory=list)
    constraints: Dict[str, Any] = field(default_factory=dict)


class WebShopEnvironment:
    name = "webshop"

    def __init__(self, task: Dict[str, Any]):
        self.task = WebShopTask(**task)
        self.catalog = [self._normalize_catalog_item(item) for item in self.task.catalog]
        self.history: List[str] = []
        self.search_history: List[str] = []
        self.last_results: List[str] = []
        self.selected_item: str | None = None
        self.cart_item: str | None = None
        self.completed = False

    def reset(self) -> StepObservation:
        self.history.clear()
        self.search_history.clear()
        self.last_results = []
        self.selected_item = None
        self.cart_item = None
        self.completed = False
        return self._build_observation("Task started.")

    def available_actions(self) -> List[str]:
        actions = [f"search[{query}]" for query in self._search_queries()]
        if self.last_results:
            actions.extend([f"click[{item}]" for item in self.last_results])
        if self.selected_item is not None:
            actions.append(f"add_to_cart[{self.selected_item}]")
        if self.cart_item is not None:
            actions.append("answer[done]")
        elif not self.task.constraints:
            actions.append("answer[done]")
        return list(dict.fromkeys(actions))

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "task_id": self.task.task_id,
            "goal": self.task.goal,
            "catalog_size": len(self.catalog),
            "query": self.task.query,
            "search_options": len(self._search_queries()),
            "constraint_count": len(self.task.constraints),
        }

    def step(self, action: str) -> StepResult:
        self.history.append(action)
        action_valid = True
        won = False
        env_reward = 0.0
        status = "progress"

        if action.startswith("search["):
            query = action[len("search["):-1].strip().lower()
            self.search_history.append(query)
            self.last_results = self._search_catalog(query)
            target_visible = self.task.target_item in self.last_results
            query_quality = 0.1 if target_visible else -0.05
            refinement_bonus = 0.05 if query != self.task.query.lower() else 0.0
            status = f"Search returned {len(self.last_results)} ranked results."
            env_reward = query_quality + refinement_bonus if self.last_results else -0.15
        elif action.startswith("click["):
            item = action[len("click["):-1]
            if item in self.last_results:
                self.selected_item = item
                details = self._catalog_by_title().get(item, {})
                constraint_match = self._matches_constraints(details)
                status = f"Inspected item: {item}."
                if item == self.task.target_item:
                    env_reward = 0.35
                elif constraint_match:
                    env_reward = 0.05
                else:
                    env_reward = -0.2
            else:
                action_valid = False
                status = f"Invalid click target: {item}."
                env_reward = -0.35
        elif action.startswith("add_to_cart["):
            item = action[len("add_to_cart["):-1]
            if self.selected_item == item:
                self.cart_item = item
                details = self._catalog_by_title().get(item, {})
                valid_purchase = item == self.task.target_item and self._matches_constraints(details)
                status = f"Added item to cart: {item}."
                env_reward = 0.5 if valid_purchase else -0.25
            else:
                action_valid = False
                status = "Cannot add item that is not currently selected."
                env_reward = -0.4
        elif action == "answer[done]":
            self.completed = True
            details = self._catalog_by_title().get(self.cart_item or "", {})
            won = (
                self.cart_item == self.task.target_item
                and bool(self.search_history)
                and self._matches_constraints(details)
            )
            status = "Checkout finished." if won else "Checkout failed."
            env_reward = 1.0 if won else -0.6
        else:
            action_valid = False
            status = "Unknown action."
            env_reward = -0.4

        observation = self._build_observation(status)
        return StepResult(
            observation=observation,
            reward=env_reward,
            done=self.completed,
            info={
                "won": won,
                "action_valid": action_valid,
                "selected_item": self.selected_item,
                "cart_item": self.cart_item,
                "target_item": self.task.target_item,
                "search_history": list(self.search_history),
            },
        )

    def _search_queries(self) -> List[str]:
        return list(dict.fromkeys([self.task.query] + list(self.task.search_queries)))

    def _catalog_by_title(self) -> Dict[str, Dict[str, Any]]:
        return {item["title"]: item for item in self.catalog}

    def _normalize_catalog_item(self, item: Any) -> Dict[str, Any]:
        if isinstance(item, dict):
            normalized = dict(item)
            normalized.setdefault("title", str(item.get("title", "unknown item")))
            normalized.setdefault("brand", "")
            normalized.setdefault("color", "")
            normalized.setdefault("price", 0)
            normalized.setdefault("rating", 0.0)
            normalized.setdefault("shipping_days", 99)
            normalized.setdefault("condition", "new")
            normalized.setdefault("features", [])
            return normalized
        return {
            "title": str(item),
            "brand": "",
            "color": "",
            "price": 0,
            "rating": 0.0,
            "shipping_days": 99,
            "condition": "new",
            "features": [],
        }

    def _search_catalog(self, query: str) -> List[str]:
        tokens = [token for token in query.lower().replace("-", " ").split() if token]
        ranked: List[tuple[int, int, str]] = []
        for item in self.catalog:
            haystack = " ".join(
                [
                    item["title"],
                    item.get("brand", ""),
                    item.get("color", ""),
                    item.get("condition", ""),
                    " ".join(str(feature) for feature in item.get("features", [])),
                ]
            ).lower()
            token_hits = sum(token in haystack for token in tokens)
            if token_hits:
                ranked.append((token_hits, -int(item.get("shipping_days", 99)), item["title"]))
        ranked.sort(reverse=True)
        return [title for _, _, title in ranked[:5]]

    def _matches_constraints(self, item: Dict[str, Any]) -> bool:
        constraints = self.task.constraints
        if not constraints:
            return True
        required_color = str(constraints.get("required_color", "")).lower()
        required_brand = str(constraints.get("required_brand", "")).lower()
        max_price = constraints.get("max_price")
        min_rating = constraints.get("min_rating")
        max_shipping_days = constraints.get("max_shipping_days")
        forbidden_condition = str(constraints.get("forbidden_condition", "")).lower()
        if required_color and str(item.get("color", "")).lower() != required_color:
            return False
        if required_brand and str(item.get("brand", "")).lower() != required_brand:
            return False
        if max_price is not None and float(item.get("price", 0)) > float(max_price):
            return False
        if min_rating is not None and float(item.get("rating", 0.0)) < float(min_rating):
            return False
        if max_shipping_days is not None and int(item.get("shipping_days", 99)) > int(max_shipping_days):
            return False
        if forbidden_condition and str(item.get("condition", "")).lower() == forbidden_condition:
            return False
        return True

    def _selected_details(self) -> Dict[str, Any] | None:
        if self.selected_item is None:
            return None
        return self._catalog_by_title().get(self.selected_item)

    def _constraints_summary(self) -> str:
        if not self.task.constraints:
            return "none"
        parts = []
        for key, value in self.task.constraints.items():
            parts.append(f"{key}={value}")
        return ", ".join(parts)

    def _build_observation(self, status: str) -> StepObservation:
        text = (
            f"Goal: {self.task.goal}\n"
            f"Status: {status}\n"
            f"Constraints: {self._constraints_summary()}\n"
            f"Search History: {self.search_history}\n"
            f"Search Results: {self.last_results}\n"
            f"Selected: {self.selected_item}\n"
            f"Selected Details: {self._selected_details()}\n"
            f"Cart: {self.cart_item}\n"
        )
        return StepObservation(
            task_id=self.task.task_id,
            text=text,
            available_actions=self.available_actions(),
            metadata={
                "query": self.task.query,
                "target_item": self.task.target_item,
                "search_queries": self._search_queries(),
                "constraints": dict(self.task.constraints),
                "selected_item": self.selected_item,
                "cart_item": self.cart_item,
            },
        )
