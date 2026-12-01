---
title: AI/ML API Search
description: Give a Pydantic AI agent web search, page retrieval, and screenshots backed by the AI/ML API Toolbox, with one API key and no extra to install.
---

# AI/ML API Search

`AIMLAPISearch` gives an agent web research tools backed by the
[AI/ML API](https://aimlapi.com) Toolbox: search that returns a short excerpt
of each hit, page retrieval for reading a specific URL, and rendered
screenshots of a page.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/aimlapi/)

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

## Usage

Set `AIMLAPI_API_KEY` to a key from [aimlapi.com/app/keys](https://aimlapi.com/app/keys).
There is nothing to install: the capability talks to `https://tools.aimlapi.com`
over `httpx2`, which `pydantic-ai-harness` already depends on. The examples use
an Anthropic model, so set `ANTHROPIC_API_KEY` for them.

```python {title="aimlapi_search.py" test="skip" lint="skip"}
from pydantic_ai import Agent
from pydantic_ai_harness import AIMLAPISearch

agent = Agent('{{ anthropic:medium }}', capabilities=[AIMLAPISearch()])
result = agent.run_sync('What changed in the EU AI Act this year? Cite your sources.')
print(result.output)
```

The capability adds three tools, each one run of a Toolbox tool:

- `web_search(query)`: the matching pages, each with title, URL, and a short
  excerpt (Toolbox tool `tavily/search`).
- `get_page(url)`: the text of one page (Toolbox tool `exa/contents`).
- `screenshot(url)`: the URL of a rendered screenshot of one page (Toolbox
  tool `context-dev/web-screenshot`), also in `metadata['screenshot_url']`.

Each returns a [`ToolReturn`][pydantic_ai.messages.ToolReturn] whose
`metadata['sources']` lists the URLs and titles behind the result.

## Configuration

| Field | Default | What it does |
|---|---|---|
| `num_results` | `5` | How many results `web_search` returns, from 1 to 20. |
| `max_snippet_chars` | `500` | Excerpt budget per search result. |
| `max_page_chars` | `10_000` | Page budget for `get_page`; longer pages are truncated and marked. |
| `full_page_screenshots` | `False` | Capture the whole page rather than the first viewport. |
| `max_cost_usd` | `0.05` | The most one tool run may cost; a run that would cost more is refused before it starts. |
| `guidance` | `None` | Replaces the default research instructions, including their untrusted-content rule; `''` contributes none. |
| `client` | `None` | An `AIMLAPIClient` to use instead of the default HTTP client. |

## Authentication

The key is read from `AIMLAPI_API_KEY`, the same key the AI/ML API model
endpoints use. It is sent as `Authorization: Bearer <key>` to
`https://tools.aimlapi.com` only, and redirects are never followed, so the key
cannot be carried to another host. Each tool call is billed to the account per
run. A 401, 402, or 403 (bad key, no balance) stops the run; other failures
come back to the model as a retry prompt.

To pass the key explicitly, or to send requests through your own
`httpx2.AsyncClient`, pass a client:

```python {title="aimlapi_client.py" test="skip" lint="skip"}
from pydantic_ai_harness.aimlapi import AIMLAPISearch, HttpAIMLAPIClient

AIMLAPISearch(client=HttpAIMLAPIClient(api_key='...', max_cost_usd=0.02))
```

## Multiple instances

Two instances register the same tool names and share the default `id`
(`aimlapi_search`), so two that differ raise an error. Core `WebSearch`,
`ExaSearch`, `YouSearch`, and `KeenableSearch` also name their tools
`web_search` (and the harness ones `get_page`), so give an agent one web search
capability, or wrap the extra one in [`PrefixTools`][pydantic_ai.capabilities.PrefixTools].

To use the provider's native search where there is one and the Toolbox's
elsewhere, pass its tool to core `WebSearch` instead of adding the capability:

```python {title="aimlapi_fallback.py" test="skip" lint="skip"}
from pydantic_ai.capabilities import WebSearch
from pydantic_ai_harness import AIMLAPISearch

WebSearch(local=AIMLAPISearch().web_search_tool())
```

## Durable execution

Under [durable execution](../durable_execution/overview.md), each Toolbox
request is recorded under the capability's `id` (default `aimlapi_search`), so
a recovered run reuses the result instead of paying for the run again.

## Agent spec (YAML/JSON)

```yaml
# agent.yaml
model: {{ anthropic:medium }}
capabilities:
  - AIMLAPISearch:
      num_results: 10
```

```python
from pydantic_ai import Agent
from pydantic_ai_harness import AIMLAPISearch

agent = Agent.from_file('agent.yaml', custom_capability_types=[AIMLAPISearch])
```

The `client` field is not spec-serializable; spec-loaded instances always build
the default [`HttpAIMLAPIClient`][pydantic_ai_harness.aimlapi.HttpAIMLAPIClient] from `AIMLAPI_API_KEY`.

## API reference

::: pydantic_ai_harness.AIMLAPISearch

::: pydantic_ai_harness.aimlapi.AIMLAPISearchToolset

::: pydantic_ai_harness.aimlapi.HttpAIMLAPIClient

::: pydantic_ai_harness.aimlapi.AIMLAPIClient

::: pydantic_ai_harness.aimlapi.AIMLAPISource
