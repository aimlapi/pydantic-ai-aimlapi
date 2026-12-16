# pydantic-ai-aimlapi

Web search and page fetching for [Pydantic AI](https://ai.pydantic.dev) agents, backed by the
[AI/ML API Toolbox](https://tools.aimlapi.com/docs).

The package plugs into Pydantic AI's built-in `WebSearch` and `WebFetch` capabilities through their
`local=` hook. Models with native web search or URL fetching keep using it; other models get the
AI/ML API tools instead.

| Tool         | Toolbox tool    | Use with               |
|--------------|-----------------|------------------------|
| `web_search` | `tavily/search` | `WebSearch(local=...)` |
| `web_fetch`  | `context-dev/web-scrape-markdown` | `WebFetch(local=...)` |

## Install

```bash
pip install pydantic-ai-aimlapi
```

The package depends on `pydantic-ai-slim` only. Install the extra for the model provider you use as well,
for example `openai` for the example below:

```bash
pip install pydantic-ai-aimlapi "pydantic-ai-slim[openai]"
```

## Setup

Create a key at <https://aimlapi.com/app/keys> and export it, together with the key for your model
provider (`OPENAI_API_KEY` for the example below):

```bash
export AIMLAPI_API_KEY=...
export OPENAI_API_KEY=...
```

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import WebFetch, WebSearch

from pydantic_ai_aimlapi import AIMLAPIToolboxClient, aimlapi_web_fetch_tool, aimlapi_web_search_tool

client = AIMLAPIToolboxClient(max_cost_usd=0.05)  # reads AIMLAPI_API_KEY

agent = Agent(
    'openai:gpt-5',
    capabilities=[
        WebSearch(local=aimlapi_web_search_tool(client, max_results=5)),
        WebFetch(local=aimlapi_web_fetch_tool(client, max_content_length=20_000)),
    ],
)
result = agent.run_sync('What changed in the latest Pydantic AI release? Cite your sources.')
print(result.output)
```

To always use the AI/ML API tools, even on models with native search, pass `native=False`:

```python
WebSearch(native=False, local=aimlapi_web_search_tool())
```

## Behaviour

- The key is sent only to `https://tools.aimlapi.com` as `Authorization: Bearer <key>`; redirects are never followed.
- Each tool run is billed to your AI/ML API account and capped by `max_cost_usd` (default $0.05).
- Rate limits, 5xx answers, network errors and incomplete runs become `ModelRetry`, so the model can try again.
  401, 402 and 403 (bad key, no balance) are raised to your code.
- `aimlapi_web_fetch_tool` accepts `allowed_domains` and `blocked_domains` and only fetches absolute http(s) URLs.
  Pages are fetched by the Toolbox, not from your machine, and returned as Markdown.

## Development

```bash
uv run pytest
```

`uv run` installs the package together with the `dev` dependency group (`pytest`, `anyio`, `coverage`).
