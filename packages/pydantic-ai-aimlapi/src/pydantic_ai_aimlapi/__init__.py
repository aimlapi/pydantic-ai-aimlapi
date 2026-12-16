"""AI/ML API web search and page fetching for Pydantic AI.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import WebFetch, WebSearch

from pydantic_ai_aimlapi import aimlapi_web_fetch_tool, aimlapi_web_search_tool

agent = Agent(
    'openai:gpt-5',
    capabilities=[
        WebSearch(local=aimlapi_web_search_tool()),
        WebFetch(local=aimlapi_web_fetch_tool()),
    ],
)
```
"""

from ._client import AIMLAPI_TOOLS_URL, AIMLAPIToolboxClient, AIMLAPIToolboxError
from ._tools import AIMLAPIPage, AIMLAPISearchResult, aimlapi_web_fetch_tool, aimlapi_web_search_tool

__all__ = (
    'AIMLAPI_TOOLS_URL',
    'AIMLAPIPage',
    'AIMLAPISearchResult',
    'AIMLAPIToolboxClient',
    'AIMLAPIToolboxError',
    'aimlapi_web_fetch_tool',
    'aimlapi_web_search_tool',
)
