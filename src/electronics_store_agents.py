import copy
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai import ChatOpenAI


CATALOG = [
    {"id": "p1", "name": "Sony WH-1000XM5", "category": "headphones", "brand": "Sony", "price": 349, "color": "black", "rating": 4.8, "tags": ["wireless", "noise-cancelling", "premium"]},
    {"id": "p2", "name": "Sony WH-CH720N", "category": "headphones", "brand": "Sony", "price": 129, "color": "blue", "rating": 4.4, "tags": ["wireless", "budget", "noise-cancelling"]},
    {"id": "p3", "name": "Bose QuietComfort Ultra", "category": "headphones", "brand": "Bose", "price": 379, "color": "white", "rating": 4.7, "tags": ["wireless", "noise-cancelling", "premium"]},
    {"id": "p4", "name": "Apple AirPods Pro 2", "category": "earbuds", "brand": "Apple", "price": 249, "color": "white", "rating": 4.6, "tags": ["wireless", "noise-cancelling", "ios"]},
    {"id": "p5", "name": "Anker Soundcore Liberty 4 NC", "category": "earbuds", "brand": "Anker", "price": 99, "color": "black", "rating": 4.3, "tags": ["wireless", "budget", "noise-cancelling"]},
    {"id": "p6", "name": "Logitech MX Master 3S", "category": "mouse", "brand": "Logitech", "price": 109, "color": "graphite", "rating": 4.8, "tags": ["wireless", "productivity", "premium"]},
    {"id": "p7", "name": "Logitech Pebble 2", "category": "mouse", "brand": "Logitech", "price": 34, "color": "white", "rating": 4.2, "tags": ["wireless", "budget", "portable"]},
    {"id": "p8", "name": "Keychron K2", "category": "keyboard", "brand": "Keychron", "price": 89, "color": "black", "rating": 4.5, "tags": ["wireless", "mechanical", "compact"]},
    {"id": "p9", "name": "NuPhy Air75", "category": "keyboard", "brand": "NuPhy", "price": 139, "color": "gray", "rating": 4.6, "tags": ["wireless", "mechanical", "low-profile"]},
    {"id": "p10", "name": "Amazon Kindle Paperwhite", "category": "ereader", "brand": "Amazon", "price": 149, "color": "black", "rating": 4.7, "tags": ["reading", "portable", "gift"]},
]

PROFILE_PATH = Path("user_profile.json")


def build_llm(
    model_name: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float = 0,
) -> ChatOpenAI:
    return ChatOpenAI(
        model=model_name or os.environ.get("MODEL_NAME", "gpt-oss-20b"),
        base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
        api_key=api_key or os.environ.get("OPENAI_API_KEY", "ollama"),
        temperature=temperature,
    )


def llm_chat(llm: ChatOpenAI, messages: list, tools: list | None = None) -> AIMessage:
    if tools:
        return llm.bind_tools(tools).invoke(messages)
    return llm.invoke(messages)


@dataclass
class ShopState:
    cart: list = field(default_factory=list)
    last_results: list = field(default_factory=list)


@dataclass
class ToolCallRecord:
    name: str
    args: dict
    result: Any = None


class ToolTracer:
    def __init__(self) -> None:
        self.calls: list[ToolCallRecord] = []

    def record(self, name: str, args: dict, result: Any = None) -> None:
        self.calls.append(ToolCallRecord(name=name, args=args, result=result))

    def called(self, name: str) -> bool:
        return any(call.name == name for call in self.calls)

    def get_calls(self, name: str) -> list[ToolCallRecord]:
        return [call for call in self.calls if call.name == name]


class ShopTools:
    def __init__(self, catalog: list[dict]) -> None:
        self.catalog = catalog

    def search_products(
        self,
        query: str = "",
        category: str | None = None,
        brand: str | None = None,
        max_price: float | None = None,
        sort_by: str | None = None,
    ) -> list:
        results = []
        q_words = query.lower().split() if query else []
        for item in self.catalog:
            haystack = f"{item['name']} {item['category']} {item['brand']} {' '.join(item['tags'])}".lower()
            if q_words and not all(word in haystack for word in q_words):
                continue
            if category and item["category"] != category:
                continue
            if brand and item["brand"].lower() != brand.lower():
                continue
            if max_price is not None and item["price"] > float(max_price):
                continue
            results.append(copy.deepcopy(item))
        if sort_by == "price_asc":
            results.sort(key=lambda item: item["price"])
        elif sort_by == "rating_desc":
            results.sort(key=lambda item: -item["rating"])
        return results

    def add_to_cart(self, state: ShopState, product_id: str, quantity: int = 1) -> dict:
        product = next((product for product in self.catalog if product["id"] == product_id), None)
        if not product:
            return {"ok": False, "error": f"Product {product_id} not found"}
        existing = next((row for row in state.cart if row["product_id"] == product_id), None)
        if existing:
            existing["quantity"] += quantity
        else:
            state.cart.append(
                {
                    "product_id": product_id,
                    "name": product["name"],
                    "price": product["price"],
                    "quantity": quantity,
                }
            )
        return {"ok": True, "cart_size": len(state.cart)}


@dataclass
class AgentContext:
    query: str
    max_price: float | None = None
    candidates: list[dict] = field(default_factory=list)
    pros: dict[str, str] = field(default_factory=dict)
    cons: dict[str, str] = field(default_factory=dict)
    best: dict | None = None
    cart_result: dict | None = None


@dataclass
class AgentResult:
    response: str
    trace: list
    context: AgentContext


def search_products(
    query: str = "",
    category: str | None = None,
    brand: str | None = None,
    max_price: float | None = None,
    sort_by: str | None = None,
) -> list:
    """Searches the product catalog for items matching the user's request.

    Args:
        query: Free-text query describing the desired item or features.
        category: Optional category filter such as headphones or keyboard.
        brand: Optional brand name filter.
        max_price: Optional maximum price in dollars.
        sort_by: Optional sort mode. Use "price_asc" for cheapest first
            or "rating_desc" for highest rated first.
    """
    ...


def add_to_cart(product_id: str, quantity: int = 1) -> dict:
    """Adds a catalog product to the shopping cart.

    Args:
        product_id: Exact product identifier returned by search_products.
        quantity: Number of units to add.
    """
    ...


def update_profile(key: str, value: str) -> dict:
    """Stores a user preference or personal detail in the long-term profile.

    Args:
        key: Profile field to update, for example name, brand, max_price,
            color, or category.
        value: Value to save for that field.
    """
    ...


SHOP_TOOLS_SCHEMA = [
    convert_to_openai_tool(search_products),
    convert_to_openai_tool(add_to_cart),
]

SHOP_TOOLS_SCHEMA_WITH_MEMORY = [
    *SHOP_TOOLS_SCHEMA,
    convert_to_openai_tool(update_profile),
]


def run_shopping_agent(
    llm: ChatOpenAI,
    user_message: str,
    state: ShopState,
    tools: ShopTools,
    tracer: ToolTracer,
) -> str:
    system_prompt = (
        "You are a shopping assistant for a small electronics store. "
        "Use tools for factual catalog lookups and for all cart operations. "
        "When the user asks for the cheapest option, prefer search_products with sort_by='price_asc'. "
        "When the user asks for the best option, prefer sort_by='rating_desc'. "
        "Only add items to cart after identifying the exact product_id from search results."
    )
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_message)]

    for _ in range(8):
        ai_message = llm_chat(llm, messages, tools=SHOP_TOOLS_SCHEMA)
        messages.append(ai_message)

        if not ai_message.tool_calls:
            return ai_message.content

        for tool_call in ai_message.tool_calls:
            name = tool_call["name"]
            args = tool_call.get("args", {})
            if name == "search_products":
                result = tools.search_products(**args)
                state.last_results = result
            elif name == "add_to_cart":
                result = tools.add_to_cart(state, **args)
            else:
                result = {"ok": False, "error": f"Unknown tool: {name}"}

            tracer.record(name, args, result)
            messages.append(
                ToolMessage(
                    content=json.dumps(result, ensure_ascii=False),
                    tool_call_id=tool_call["id"],
                )
            )

    return "I could not complete the request within the tool call limit."


def load_profile(path: Path = PROFILE_PATH) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def save_profile(profile: dict, path: Path = PROFILE_PATH) -> None:
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")


def run_memory_agent(
    llm: ChatOpenAI,
    user_message: str,
    state: ShopState,
    tools: ShopTools,
    tracer: ToolTracer,
    history: list,
    profile_path: Path = PROFILE_PATH,
) -> tuple[str, list]:
    profile = load_profile(profile_path)
    system_prompt = (
        "You are a shopping assistant with memory for a small electronics store. "
        "Long-term profile: "
        + json.dumps(profile, ensure_ascii=False)
        + ". "
        "Use update_profile whenever the user shares personal details or preferences such as name, preferred brand, budget, color, or category. "
        "Use search_products for catalog facts and add_to_cart for cart actions. "
        "Rely on conversation history, including previous tool results, to interpret follow-up requests like 'the first one' or 'add that one'. "
        "If the user asks about saved preferences, answer from the profile."
    )
    updated_history = list(history)
    new_messages = [HumanMessage(content=user_message)]
    messages = [SystemMessage(content=system_prompt), *updated_history, *new_messages]

    for _ in range(10):
        ai_message = llm_chat(llm, messages, tools=SHOP_TOOLS_SCHEMA_WITH_MEMORY)
        messages.append(ai_message)
        new_messages.append(ai_message)

        if not ai_message.tool_calls:
            updated_history.extend(new_messages)
            return ai_message.content, updated_history

        for tool_call in ai_message.tool_calls:
            name = tool_call["name"]
            args = tool_call.get("args", {})
            if name == "search_products":
                result = tools.search_products(**args)
                state.last_results = result
            elif name == "add_to_cart":
                result = tools.add_to_cart(state, **args)
            elif name == "update_profile":
                profile[args["key"]] = args["value"]
                save_profile(profile, profile_path)
                result = {"ok": True, "profile": profile}
            else:
                result = {"ok": False, "error": f"Unknown tool: {name}"}

            tracer.record(name, args, result)
            tool_message = ToolMessage(
                content=json.dumps(result, ensure_ascii=False),
                tool_call_id=tool_call["id"],
            )
            messages.append(tool_message)
            new_messages.append(tool_message)

    updated_history.extend(new_messages)
    return "I could not complete the request within the tool call limit.", updated_history


def _extract_json_object(text: str) -> dict:
    if not text:
        return {}
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}
    return {}


def _fallback_pros(product: dict) -> str:
    parts = [f"It has a strong {product['rating']:.1f} rating."]
    tags = product.get("tags", [])
    if "wireless" in tags:
        parts.append("Wireless connectivity makes it convenient for everyday use.")
    elif tags:
        parts.append(f"Its {', '.join(tags[:2])} features make it appealing for the intended use.")
    return " ".join(parts[:2])


def _fallback_cons(product: dict) -> str:
    parts = []
    if product["price"] >= 140:
        parts.append("It may feel expensive compared with more affordable alternatives.")
    if "premium" not in product.get("tags", []) and product["rating"] < 4.5:
        parts.append("Its overall rating is good, but not the strongest in the catalog.")
    if not parts:
        parts.append("Its feature set is focused, so some buyers may want more specialized options.")
    return " ".join(parts[:2])


class RetrieverAgent:
    def run(
        self,
        llm: ChatOpenAI,
        ctx: AgentContext,
        state: ShopState,
        tools: ShopTools,
        tracer: ToolTracer,
    ) -> AgentContext:
        search_only_schema = [convert_to_openai_tool(search_products)]
        system_prompt = (
            "You are the Retriever agent. Use only the search_products tool. "
            "Find up to 5 relevant products for the user's request. "
            "If the request contains a budget or says 'under X dollars', pass max_price. "
            "If the request asks for the best option, prefer sort_by='rating_desc'. "
            "If it asks for the cheapest option, prefer sort_by='price_asc'."
        )
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=ctx.query)]

        for _ in range(5):
            ai_message = llm_chat(llm, messages, tools=search_only_schema)
            messages.append(ai_message)
            if not ai_message.tool_calls:
                break
            for tool_call in ai_message.tool_calls:
                args = tool_call.get("args", {})
                result = tools.search_products(**args)
                state.last_results = result
                ctx.max_price = args.get("max_price", ctx.max_price)
                tracer.record("search_products", args, result)
                messages.append(
                    ToolMessage(
                        content=json.dumps(result, ensure_ascii=False),
                        tool_call_id=tool_call["id"],
                    )
                )

        if ctx.max_price is None:
            match = re.search(r"under\s+(\d+(?:\.\d+)?)", ctx.query.lower())
            if match:
                ctx.max_price = float(match.group(1))

        if not state.last_results:
            lowered = ctx.query.lower()
            category = next(
                (value for value in ["headphones", "earbuds", "keyboard", "mouse", "ereader"] if value in lowered),
                None,
            )
            if category is None:
                singular = next(
                    (value for value in ["headphone", "earbud", "keyboard", "mouse", "ereader"] if value in lowered),
                    None,
                )
                category = {"headphone": "headphones", "earbud": "earbuds"}.get(singular, singular)
            brand = next(
                (
                    value
                    for value in ["Sony", "Bose", "Apple", "Anker", "Logitech", "Keychron", "NuPhy", "Amazon"]
                    if value.lower() in lowered
                ),
                None,
            )
            query_terms = [
                token
                for token in [
                    "wireless",
                    "noise-cancelling",
                    "mechanical",
                    "compact",
                    "portable",
                    "productivity",
                    "premium",
                    "budget",
                    "low-profile",
                    "reading",
                    "gift",
                    "ios",
                ]
                if token in lowered
            ]
            sort_by = "rating_desc" if "best" in lowered else "price_asc" if "cheapest" in lowered else None
            fallback_args = {
                "query": " ".join(query_terms),
                "category": category,
                "brand": brand,
                "max_price": ctx.max_price,
                "sort_by": sort_by,
            }
            result = tools.search_products(**fallback_args)
            state.last_results = result
            tracer.record("search_products", fallback_args, result)

        ctx.candidates = state.last_results[:5]
        return ctx


class ProsAgent:
    def run(self, llm: ChatOpenAI, ctx: AgentContext, tracer: ToolTracer) -> AgentContext:
        if not ctx.candidates:
            ctx.pros = {}
            tracer.record("analyze_pros", {"product_ids": []}, {})
            return ctx
        prompt = (
            "You are the Pros Analyst. For each product, write 1-2 honest sentences about the pros using only the provided product data. "
            "Return only a JSON object mapping product_id to pros text."
        )
        ai_message = llm_chat(
            llm,
            [
                SystemMessage(content=prompt),
                HumanMessage(content=json.dumps(ctx.candidates, ensure_ascii=False)),
            ],
        )
        parsed = _extract_json_object(ai_message.content)
        ctx.pros = {
            product["id"]: str(parsed.get(product["id"], _fallback_pros(product)))
            for product in ctx.candidates
        }
        tracer.record("analyze_pros", {"product_ids": [p["id"] for p in ctx.candidates]}, ctx.pros)
        return ctx


class ConsAgent:
    def run(self, llm: ChatOpenAI, ctx: AgentContext, tracer: ToolTracer) -> AgentContext:
        if not ctx.candidates:
            ctx.cons = {}
            tracer.record("analyze_cons", {"product_ids": []}, {})
            return ctx
        prompt = (
            "You are the Cons Analyst. For each product, write 1-2 honest sentences about the drawbacks using only the provided product data. "
            "Return only a JSON object mapping product_id to cons text."
        )
        ai_message = llm_chat(
            llm,
            [
                SystemMessage(content=prompt),
                HumanMessage(content=json.dumps(ctx.candidates, ensure_ascii=False)),
            ],
        )
        parsed = _extract_json_object(ai_message.content)
        ctx.cons = {
            product["id"]: str(parsed.get(product["id"], _fallback_cons(product)))
            for product in ctx.candidates
        }
        tracer.record("analyze_cons", {"product_ids": [p["id"] for p in ctx.candidates]}, ctx.cons)
        return ctx


class RankerAgent:
    def run(self, ctx: AgentContext, tracer: ToolTracer) -> AgentContext:
        pool = ctx.candidates
        if ctx.max_price is not None:
            pool = [product for product in pool if product.get("price", float("inf")) <= ctx.max_price]
        ctx.best = None if not pool else sorted(pool, key=lambda product: (-product["rating"], product["price"]))[0]
        tracer.record(
            "rank_candidates",
            {"candidate_ids": [p["id"] for p in ctx.candidates], "max_price": ctx.max_price},
            ctx.best,
        )
        return ctx


class CoordinatorAgent:
    def __init__(self) -> None:
        self.retriever = RetrieverAgent()
        self.pros_agent = ProsAgent()
        self.cons_agent = ConsAgent()
        self.ranker = RankerAgent()

    def run(
        self,
        llm: ChatOpenAI,
        user_message: str,
        state: ShopState,
        tools: ShopTools,
    ) -> AgentResult:
        tracer = ToolTracer()
        trace = []
        ctx = AgentContext(query=user_message)

        trace.append("delegate_retriever")
        ctx = self.retriever.run(llm, ctx, state, tools, tracer)

        trace.append("delegate_pros")
        ctx = self.pros_agent.run(llm, ctx, tracer)

        trace.append("delegate_cons")
        ctx = self.cons_agent.run(llm, ctx, tracer)

        trace.append("delegate_ranker")
        ctx = self.ranker.run(ctx, tracer)

        wants_cart = "add" in user_message.lower() and "cart" in user_message.lower()
        if wants_cart and ctx.best is not None:
            trace.append("delegate_cart")
            ctx.cart_result = tools.add_to_cart(state, ctx.best["id"])
            tracer.record("add_to_cart", {"product_id": ctx.best["id"], "quantity": 1}, ctx.cart_result)

        if ctx.best is None:
            response = "I could not find a suitable product recommendation."
        else:
            pros = ctx.pros.get(ctx.best["id"], _fallback_pros(ctx.best))
            cons = ctx.cons.get(ctx.best["id"], _fallback_cons(ctx.best))
            response = (
                f"Best option: {ctx.best['name']}. "
                f"Price: ${ctx.best['price']}. Rating: {ctx.best['rating']}. "
                f"Pros: {pros} "
                f"Cons: {cons}"
            )
            if ctx.cart_result and ctx.cart_result.get("ok"):
                response += " Added to cart."

        return AgentResult(response=response, trace=trace, context=ctx)
