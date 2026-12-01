# AI/ML API Search

`AIMLAPISearch` gives an agent web research tools backed by the
[AI/ML API](https://aimlapi.com) Toolbox: search that returns a short excerpt
of each hit, page retrieval for reading a specific URL, and rendered
screenshots of a page.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/aimlapi/)

It needs an AI/ML API key in `AIMLAPI_API_KEY` (from
[aimlapi.com/app/keys](https://aimlapi.com/app/keys)) and no extra install: the
capability talks to `https://tools.aimlapi.com` over `httpx2`, which
`pydantic-ai-harness` already depends on. The examples use an Anthropic model,
so set `ANTHROPIC_API_KEY` for them.

## Usage

```python
from pydantic_ai import Agent
from pydantic_ai_harness import AIMLAPISearch

agent = Agent('anthropic:claude-sonnet-4-6', capabilities=[AIMLAPISearch()])
```

The capability adds three tools, each one billed run of a Toolbox tool:

- `web_search(query)`: the matching pages with title, URL, and a short excerpt
  (`tavily/search`).
- `get_page(url)`: the text of one page (`exa/contents`).
- `screenshot(url)`: the URL of a rendered screenshot (`context-dev/web-screenshot`).

The key is sent as `Authorization: Bearer <key>` to `https://tools.aimlapi.com`
only, and redirects are never followed. `max_cost_usd` (default `0.05`) caps
what one run may cost.

See the [docs page](https://pydantic.dev/docs/ai/harness/aimlapi-search/) for
configuration, durable execution, and agent spec usage.
