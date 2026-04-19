# Agentic Electronics Store

A compact portfolio project that demonstrates three common LLM agent architectures on top of a small electronics-store catalog:

- Tool-calling agent with a ReAct loop
- Memory-enabled agent with long-term and short-term memory
- Multi-agent recommendation pipeline with specialized roles

The project uses a small in-memory catalog of headphones, earbuds, keyboards, mice, and e-readers. It is designed as a clean standalone showcase version of an educational assignment, prepared for public GitHub sharing.

## What It Shows

### 1. Tool Calling
The shopping agent receives a user request, decides when to call tools, executes catalog/cart actions, and then returns a final natural-language answer.

### 2. Memory
The memory agent combines:

- Long-term memory via a JSON user profile on disk
- Short-term memory via conversation history and previous tool outputs

This lets it remember brand preferences, budget, and follow-up references like "add the first one".

### 3. Multi-Agent System
The recommendation flow is split into specialized agents:

- `RetrieverAgent`
- `ProsAgent`
- `ConsAgent`
- `RankerAgent`
- `CoordinatorAgent`

This architecture is useful when we want clearer decomposition and more transparent intermediate reasoning.

## Tech Stack

- Python 3.11+
- `langchain-openai`
- `langchain-core`
- OpenAI-compatible chat endpoints

The code works with OpenAI-compatible providers and can also be used with a local Ollama endpoint.

## Project Structure

```text
agentic-electronics-store/
  README.md
  requirements.txt
  .gitignore
  src/
    electronics_store_agents.py
```

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Set environment variables:

```bash
set OPENAI_API_KEY=your_key
set OPENAI_BASE_URL=http://127.0.0.1:11434/v1
set MODEL_NAME=gpt-oss-20b
```

Example usage:

```python
from src.electronics_store_agents import (
    ShopState,
    ShopTools,
    ToolTracer,
    CATALOG,
    build_llm,
    run_shopping_agent,
)

llm = build_llm()
state = ShopState()
tools = ShopTools(CATALOG)
tracer = ToolTracer()

answer = run_shopping_agent(
    llm=llm,
    user_message="Find a wireless mouse under 120 dollars and add the cheapest one to cart",
    state=state,
    tools=tools,
    tracer=tracer,
)

print(answer)
print(state.cart)
```

## Why This Project Is In My Portfolio

I wanted to show practical experience with agent design patterns beyond a single prompt:

- orchestrating tool use
- managing memory
- decomposing work across multiple agents
- thinking about reliability, traceability, and structured outputs

## Notes

- Sensitive local files from development were intentionally excluded from this public version.
- Educational PDFs, private cookies, and temporary grading artifacts were not included.
