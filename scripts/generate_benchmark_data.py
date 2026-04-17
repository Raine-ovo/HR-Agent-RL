#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import json


ROOT = Path(__file__).resolve().parents[1]


WEBSHOP_PRODUCTS = [
    "wireless mouse",
    "mechanical keyboard",
    "water bottle",
    "running shoes",
    "coffee grinder",
    "monitor arm",
    "noise cancelling headphones",
    "air purifier",
    "office chair",
    "tablet stand",
    "travel adapter",
    "yoga mat",
    "laptop sleeve",
    "desk lamp",
    "webcam",
    "usb microphone",
    "hiking backpack",
    "daily planner",
    "blender",
    "air fryer",
    "rice cooker",
    "power bank",
    "phone stand",
    "mesh router",
]

WEBSHOP_MODIFIERS = [
    "ergonomic",
    "portable",
    "compact",
    "lightweight",
    "premium",
    "foldable",
    "smart",
    "adjustable",
    "insulated",
    "wireless",
    "stainless steel",
    "noise reducing",
    "fast charging",
    "travel friendly",
    "aluminum",
    "dual screen",
    "minimalist",
    "heavy duty",
    "rechargeable",
    "waterproof",
    "breathable",
    "non slip",
    "ultra slim",
    "magnetic",
    "multi device",
    "low profile",
    "anti glare",
    "temperature controlled",
    "quick release",
    "soft touch",
]

WEBSHOP_BRANDS = [
    "Apex",
    "Northstar",
    "Summit",
    "Bluebird",
    "Orbit",
    "Vertex",
    "Nimbus",
    "Foundry",
]

WEBSHOP_COLORS = [
    "black",
    "white",
    "silver",
    "blue",
    "green",
    "red",
]

WEBSHOP_FEATURES = [
    "usb-c",
    "silent click",
    "travel case",
    "foldable arm",
    "spill resistant",
    "easy clean",
    "dual mode",
    "long battery",
    "carbon filter",
    "mesh back",
    "quick release",
    "portable handle",
]

COUNTRY_CAPITALS = [
    ("Japan", "Tokyo"),
    ("France", "Paris"),
    ("Germany", "Berlin"),
    ("Italy", "Rome"),
    ("Canada", "Ottawa"),
    ("Australia", "Canberra"),
    ("Brazil", "Brasilia"),
    ("Spain", "Madrid"),
    ("Portugal", "Lisbon"),
    ("India", "New Delhi"),
    ("China", "Beijing"),
    ("South Korea", "Seoul"),
    ("Mexico", "Mexico City"),
    ("Argentina", "Buenos Aires"),
    ("Egypt", "Cairo"),
    ("Kenya", "Nairobi"),
    ("Norway", "Oslo"),
    ("Sweden", "Stockholm"),
    ("Finland", "Helsinki"),
    ("Poland", "Warsaw"),
    ("Greece", "Athens"),
    ("Turkey", "Ankara"),
    ("Thailand", "Bangkok"),
    ("Vietnam", "Hanoi"),
    ("Indonesia", "Jakarta"),
    ("Philippines", "Manila"),
    ("Saudi Arabia", "Riyadh"),
    ("United Arab Emirates", "Abu Dhabi"),
    ("South Africa", "Pretoria"),
    ("Netherlands", "Amsterdam"),
    ("Belgium", "Brussels"),
    ("Switzerland", "Bern"),
    ("Austria", "Vienna"),
    ("Ireland", "Dublin"),
    ("Czech Republic", "Prague"),
    ("Hungary", "Budapest"),
    ("Romania", "Bucharest"),
    ("Chile", "Santiago"),
    ("Peru", "Lima"),
    ("Colombia", "Bogota"),
]

CAPITAL_TEMPLATES = [
    "What is the capital of {country}?",
    "Name the capital city of {country}.",
    "Which city is the capital of {country}?",
    "Identify the capital of {country}.",
    "For the country {country}, what is its capital?",
    "Tell me the capital of {country}.",
]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def split_items(items: list[dict], train: int, val: int, test: int) -> tuple[list[dict], list[dict], list[dict]]:
    assert len(items) == train + val + test
    train_items = items[:train]
    val_items = items[train : train + val]
    test_items = items[train + val :]
    return train_items, val_items, test_items


def webshop_catalog(base_index: int, modifier: str, product: str) -> list[str]:
    distractors = []
    for offset in (1, 5, 11):
        other_product = WEBSHOP_PRODUCTS[(base_index + offset) % len(WEBSHOP_PRODUCTS)]
        other_modifier = WEBSHOP_MODIFIERS[(base_index + offset) % len(WEBSHOP_MODIFIERS)]
        distractors.append(f"{other_modifier} {other_product}")
    return [distractors[0], f"{modifier} {product}", distractors[1], distractors[2]]


def build_webshop_tasks() -> list[dict]:
    tasks: list[dict] = []
    task_index = 1
    for modifier in WEBSHOP_MODIFIERS:
        for product_index, product in enumerate(WEBSHOP_PRODUCTS):
            tasks.append(
                {
                    "task_id": f"ws_{task_index:04d}",
                    "goal": f"Find a {modifier} {product} and finish the order.",
                    "query": product,
                    "target_item": f"{modifier} {product}",
                    "catalog": webshop_catalog(product_index, modifier, product),
                }
            )
            task_index += 1
    return tasks


def _search_action(query: str) -> str:
    return f'tool:search:{{"query": "{query}"}}'


def _calculator_action(expression: str) -> str:
    return f'tool:calculator:{{"expression": "{expression}"}}'


def _capital_length(capital: str) -> int:
    return len(capital.replace(" ", ""))


def _webshop_catalog_entry(
    title: str,
    brand: str,
    color: str,
    price: int,
    rating: float,
    shipping_days: int,
    condition: str,
    features: list[str],
) -> dict[str, object]:
    return {
        "title": title,
        "brand": brand,
        "color": color,
        "price": price,
        "rating": rating,
        "shipping_days": shipping_days,
        "condition": condition,
        "features": features,
    }


def build_hard_webshop_tasks() -> list[dict]:
    tasks: list[dict] = []
    task_index = 1
    for modifier_index, modifier in enumerate(WEBSHOP_MODIFIERS):
        for product_index, product in enumerate(WEBSHOP_PRODUCTS):
            brand = WEBSHOP_BRANDS[(modifier_index + product_index) % len(WEBSHOP_BRANDS)]
            color = WEBSHOP_COLORS[(modifier_index + (2 * product_index)) % len(WEBSHOP_COLORS)]
            alt_color = WEBSHOP_COLORS[(modifier_index + product_index + 1) % len(WEBSHOP_COLORS)]
            alt_brand = WEBSHOP_BRANDS[(modifier_index + product_index + 2) % len(WEBSHOP_BRANDS)]
            max_price = 55 + ((modifier_index * 3 + product_index) % 35)
            min_rating = round(4.1 + (((modifier_index + product_index) % 5) * 0.1), 1)
            max_shipping_days = 2 + ((modifier_index + product_index) % 3)
            price_delta = 18 + ((modifier_index + product_index) % 12)
            rating_delta = 0.3 + (((modifier_index + product_index) % 3) * 0.1)
            target_title = f"{brand} {modifier} {color} {product}"
            query = product
            refined_query = f"{color} {product}"
            brand_query = f"{brand} {color} {product}"
            task_feature = WEBSHOP_FEATURES[(modifier_index + product_index) % len(WEBSHOP_FEATURES)]
            secondary_feature = WEBSHOP_FEATURES[(modifier_index + product_index + 4) % len(WEBSHOP_FEATURES)]
            target_features = [modifier, task_feature, secondary_feature]
            target_entry = _webshop_catalog_entry(
                title=target_title,
                brand=brand,
                color=color,
                price=max_price - 4,
                rating=round(min_rating + 0.3, 1),
                shipping_days=max(1, max_shipping_days - 1),
                condition="new",
                features=target_features,
            )
            over_budget = _webshop_catalog_entry(
                title=f"{brand} {modifier} {color} {product} pro",
                brand=brand,
                color=color,
                price=max_price + price_delta,
                rating=round(min_rating + 0.4, 1),
                shipping_days=max_shipping_days,
                condition="new",
                features=[modifier, task_feature, "premium shell"],
            )
            slow_shipping = _webshop_catalog_entry(
                title=f"{brand} {modifier} {alt_color} {product}",
                brand=brand,
                color=alt_color,
                price=max_price - 6,
                rating=round(min_rating + 0.2, 1),
                shipping_days=max_shipping_days + 3,
                condition="new",
                features=[modifier, secondary_feature, "bundle kit"],
            )
            refurbished = _webshop_catalog_entry(
                title=f"{alt_brand} {modifier} {color} {product} refurbished",
                brand=alt_brand,
                color=color,
                price=max_price - 10,
                rating=round(min_rating + 0.2, 1),
                shipping_days=max_shipping_days,
                condition="refurbished",
                features=[modifier, task_feature, "warehouse return"],
            )
            wrong_product = _webshop_catalog_entry(
                title=f"{alt_brand} {modifier} {color} {WEBSHOP_PRODUCTS[(product_index + 5) % len(WEBSHOP_PRODUCTS)]}",
                brand=alt_brand,
                color=color,
                price=max_price - 3,
                rating=round(min_rating + 0.5, 1),
                shipping_days=max_shipping_days - 1 if max_shipping_days > 2 else max_shipping_days,
                condition="new",
                features=[task_feature, "bundle discount"],
            )
            low_rating = _webshop_catalog_entry(
                title=f"{brand} {modifier} {color} {product} budget",
                brand=brand,
                color=color,
                price=max_price - 12,
                rating=round(max(3.5, min_rating - rating_delta), 1),
                shipping_days=max_shipping_days - 1 if max_shipping_days > 2 else max_shipping_days,
                condition="new",
                features=[modifier, "budget shell"],
            )
            tasks.append(
                {
                    "task_id": f"ws_hard_{task_index:04d}",
                    "goal": (
                        f"Buy a {product} for a demanding customer. It must be {color}, stay within ${max_price}, "
                        f"have rating >= {min_rating}, arrive within {max_shipping_days} days, and must not be refurbished. "
                        "Search, inspect the candidate details, add the correct item to cart, and only then finish the order."
                    ),
                    "query": query,
                    "target_item": target_title,
                    "search_queries": [
                        query,
                        refined_query,
                        brand_query,
                        f"{modifier} {color} {product}",
                    ],
                    "constraints": {
                        "required_color": color,
                        "required_brand": brand,
                        "max_price": max_price,
                        "min_rating": min_rating,
                        "max_shipping_days": max_shipping_days,
                        "forbidden_condition": "refurbished",
                    },
                    "catalog": [
                        over_budget,
                        slow_shipping,
                        target_entry,
                        refurbished,
                        wrong_product,
                        low_rating,
                    ],
                }
            )
            task_index += 1
    return tasks[:720]


def build_gaia_tasks() -> list[dict]:
    tasks: list[dict] = []
    task_index = 1

    for country, capital in COUNTRY_CAPITALS:
        query = f"capital of {country.lower()}"
        evidence = f"{capital} is the capital of {country}."
        for template in CAPITAL_TEMPLATES:
            tasks.append(
                {
                    "task_id": f"gaia_{task_index:04d}",
                    "question": template.format(country=country),
                    "answer": capital,
                    "tool_context": {"search": {query: evidence}},
                }
            )
            task_index += 1

    for left in range(11, 61):
        for right in range(3, 13):
            expression = f"{left} * {right}"
            tasks.append(
                {
                    "task_id": f"gaia_{task_index:04d}",
                    "question": f"What is {left} multiplied by {right}?",
                    "answer": str(left * right),
                    "tool_context": {"calculator": {expression: str(left * right)}},
                }
            )
            task_index += 1
    return tasks[:720]


def build_hard_gaia_tasks() -> list[dict]:
    tasks: list[dict] = []
    task_index = 1
    hard_countries = COUNTRY_CAPITALS[:40]
    for index, (country, capital) in enumerate(hard_countries):
        paired_country, paired_capital = hard_countries[(index + 7) % len(hard_countries)]
        capital_length = _capital_length(capital)
        paired_length = _capital_length(paired_capital)
        for offset in range(2, 20):
            variant = offset % 3
            search_context: dict[str, str] = {}
            calculator_context: dict[str, str] = {}
            if variant == 0:
                offset_bonus = 8 + offset
                q1 = f"capital of {country.lower()}"
                q2 = f"letters in {capital.lower()}"
                calc = f"{capital_length} + {offset_bonus}"
                answer = str(capital_length + offset_bonus)
                question = (
                    f"Find the capital of {country}. Then find how many letters that capital has "
                    f"(ignoring spaces) and add {offset_bonus}. What number do you get?"
                )
                search_context[q1] = f"{capital} is the capital of {country}."
                search_context[q2] = f"{capital} has {capital_length} letters when spaces are ignored."
                search_context[f"population of {country.lower()}"] = f"{country} is not being asked about population here."
                calculator_context[calc] = answer
                tool_sequence = [_search_action(q1), _search_action(q2), _calculator_action(calc)]
            elif variant == 1:
                bonus = offset + 5
                q1 = f"capital of {country.lower()}"
                q2 = f"capital of {paired_country.lower()}"
                q3 = f"letters in {capital.lower()}"
                q4 = f"letters in {paired_capital.lower()}"
                larger = max(capital_length, paired_length)
                smaller = min(capital_length, paired_length)
                calc = f"{larger - smaller} + {bonus}"
                answer = str((larger - smaller) + bonus)
                question = (
                    f"Find the capitals of {country} and {paired_country}. Search again for the letter count of each capital, "
                    f"subtract the smaller count from the larger count, then add {bonus}. What is the final number?"
                )
                search_context[q1] = f"{capital} is the capital of {country}."
                search_context[q2] = f"{paired_capital} is the capital of {paired_country}."
                search_context[q3] = f"{capital} has {capital_length} letters when spaces are ignored."
                search_context[q4] = f"{paired_capital} has {paired_length} letters when spaces are ignored."
                search_context[f"currency of {country.lower()}"] = f"This query is unrelated to the required computation for {country}."
                calculator_context[calc] = answer
                tool_sequence = [
                    _search_action(q1),
                    _search_action(q2),
                    _search_action(q3),
                    _search_action(q4),
                    _calculator_action(calc),
                ]
            else:
                multiplier = 2 + (offset % 4)
                bias = 6 + offset
                q1 = f"capital of {country.lower()}"
                q2 = f"letters in {capital.lower()}"
                q3 = f"bonus value for {country.lower()}"
                calc = f"({capital_length} * {multiplier}) + {bias}"
                answer = str((capital_length * multiplier) + bias)
                question = (
                    f"Find the capital of {country}, then search for its letter count. "
                    f"After that, use the calculator to multiply the count by {multiplier} and add {bias}. "
                    "Return only the final number."
                )
                search_context[q1] = f"{capital} is the capital of {country}."
                search_context[q2] = f"{capital} has {capital_length} letters when spaces are ignored."
                search_context[q3] = f"The bonus fact for {country} is {bias}, which will be applied after multiplication."
                search_context[f"largest city in {country.lower()}"] = f"The largest city of {country} is unrelated to this question."
                calculator_context[calc] = answer
                tool_sequence = [
                    _search_action(q1),
                    _search_action(q2),
                    _search_action(q3),
                    _calculator_action(calc),
                ]
            tasks.append(
                {
                    "task_id": f"gaia_hard_{task_index:04d}",
                    "question": question,
                    "answer": answer,
                    "tool_context": {
                        "search": search_context,
                        "calculator": calculator_context,
                    },
                    "required_tool_calls": len(tool_sequence),
                    "required_tool_types": ["search", "calculator"],
                    "tool_sequence": tool_sequence,
                }
            )
            task_index += 1
    return tasks[:720]


def write_dataset(root: Path, tasks: list[dict], train: int, val: int, test: int) -> None:
    ensure_dir(root)
    train_items, val_items, test_items = split_items(tasks, train, val, test)
    write_json(root / "tasks.json", tasks)
    write_json(root / "train.json", train_items)
    write_json(root / "val.json", val_items)
    write_json(root / "test.json", test_items)


def write_smoke_dataset(root: Path, tasks: list[dict]) -> None:
    ensure_dir(root)
    smoke = tasks[:10]
    write_json(root / "tasks.json", smoke)
    write_json(root / "train.json", smoke[:6])
    write_json(root / "val.json", smoke[6:8])
    write_json(root / "test.json", smoke[8:10])


def main() -> None:
    webshop_tasks = build_webshop_tasks()[:720]
    gaia_tasks = build_gaia_tasks()
    hard_webshop_tasks = build_hard_webshop_tasks()
    hard_gaia_tasks = build_hard_gaia_tasks()

    write_dataset(ROOT / "data" / "webshop", webshop_tasks, train=360, val=60, test=300)
    write_dataset(ROOT / "data" / "gaia", gaia_tasks, train=360, val=60, test=300)
    write_dataset(ROOT / "data" / "hard" / "webshop", hard_webshop_tasks, train=360, val=60, test=300)
    write_dataset(ROOT / "data" / "hard" / "gaia", hard_gaia_tasks, train=360, val=60, test=300)

    write_smoke_dataset(ROOT / "data" / "smoke" / "webshop", webshop_tasks)
    write_smoke_dataset(ROOT / "data" / "smoke" / "gaia", gaia_tasks)
    write_smoke_dataset(ROOT / "data" / "hard" / "smoke" / "webshop", hard_webshop_tasks)
    write_smoke_dataset(ROOT / "data" / "hard" / "smoke" / "gaia", hard_gaia_tasks)

    print(
        {
            "webshop": {"tasks": len(webshop_tasks), "train": 360, "val": 60, "test": 300},
            "gaia": {"tasks": len(gaia_tasks), "train": 360, "val": 60, "test": 300},
            "hard_webshop": {"tasks": len(hard_webshop_tasks), "train": 360, "val": 60, "test": 300},
            "hard_gaia": {"tasks": len(hard_gaia_tasks), "train": 360, "val": 60, "test": 300},
            "smoke": {"tasks": 10, "train": 6, "val": 2, "test": 2},
        }
    )


if __name__ == "__main__":
    main()
