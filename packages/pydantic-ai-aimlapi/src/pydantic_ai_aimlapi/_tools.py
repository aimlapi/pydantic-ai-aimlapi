"""`web_search` and `web_fetch` tools for `WebSearch(local=...)` and `WebFetch(local=...)`."""

from __future__ import annotations

import functools
from collections.abc import Awaitable, Callable
from typing import Any, ParamSpec, TypeVar, cast
from urllib.parse import urlsplit

import httpx2
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.tools import Tool
from typing_extensions import TypedDict

from ._client import PAGE_TOOL, SEARCH_TOOL, AIMLAPIToolboxClient, AIMLAPIToolboxError

__all__ = (
    'AIMLAPIPage',
    'AIMLAPISearchResult',
    'aimlapi_web_fetch_tool',
    'aimlapi_web_search_tool',
)

_P = ParamSpec('_P')
_R = TypeVar('_R')

_MAX_RESULTS_LIMIT = 20
_AUTH_STATUSES = frozenset({401, 402, 403})


class AIMLAPISearchResult(TypedDict):
    """One web search result."""

    title: str
    """The page title."""
    url: str
    """The page URL."""
    snippet: str
    """A short excerpt of the page."""


class AIMLAPIPage(TypedDict):
    """The text of one fetched page."""

    url: str
    """The page URL."""
    title: str
    """The page title, or an empty string."""
    content: str
    """The page text, truncated to the configured budget."""


def _recoverable(fn: Callable[_P, Awaitable[_R]]) -> Callable[_P, Awaitable[_R]]:
    """Turn transient Toolbox failures into `ModelRetry`.

    401/402/403 mean a bad key or an exhausted balance, which the model cannot fix, so they propagate.
    """

    @functools.wraps(fn)
    async def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        try:
            return await fn(*args, **kwargs)
        except httpx2.HTTPStatusError as error:
            if error.response.status_code in _AUTH_STATUSES:
                raise
            raise ModelRetry(f'AI/ML API request failed with HTTP {error.response.status_code}.') from error
        except httpx2.HTTPError as error:
            raise ModelRetry(f'AI/ML API request failed: {error}') from error
        except AIMLAPIToolboxError as error:
            raise ModelRetry(f'AI/ML API returned an unusable response: {error}') from error

    return wrapper


def _as_dict(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return {str(k): v for k, v in cast(dict[object, Any], value).items()}


def _one_line(value: object) -> str:
    return ' '.join(str(value or '').split())


def _client_or_default(client: AIMLAPIToolboxClient | None) -> AIMLAPIToolboxClient:
    return client if client is not None else AIMLAPIToolboxClient()


def aimlapi_web_search_tool(
    client: AIMLAPIToolboxClient | None = None,
    *,
    max_results: int = 5,
    max_snippet_chars: int = 1_000,
) -> Tool[Any]:
    """Create a `web_search` tool backed by the AI/ML API Toolbox (`tavily/search`).

    Pass it to `WebSearch(local=...)` so models without native web search use it.

    Args:
        client: The Toolbox client. `None` creates one from `AIMLAPI_API_KEY`.
        max_results: Number of results to ask for, from 1 to 20.
        max_snippet_chars: Maximum characters of excerpt per result.
    """
    if not 1 <= max_results <= _MAX_RESULTS_LIMIT:
        raise ValueError(f'`max_results` must be between 1 and {_MAX_RESULTS_LIMIT}, got {max_results!r}.')
    if max_snippet_chars < 1:
        raise ValueError(f'`max_snippet_chars` must be positive, got {max_snippet_chars!r}.')
    toolbox = _client_or_default(client)

    @_recoverable
    async def web_search(query: str) -> list[AIMLAPISearchResult]:
        """Search the web and return matching pages, each with a title, URL and short excerpt.

        Args:
            query: The search query.
        """
        output = _as_dict(await toolbox.run(SEARCH_TOOL, {'query': query, 'max_results': max_results}))
        raw_results = output.get('results')
        if not isinstance(raw_results, list):
            raise AIMLAPIToolboxError('`results` is missing or not a list')
        results: list[AIMLAPISearchResult] = []
        for entry in cast(list[object], raw_results):
            item = _as_dict(entry)
            url = str(item.get('url') or '').strip()
            if not url:
                continue
            results.append(
                AIMLAPISearchResult(
                    title=_one_line(item.get('title')),
                    url=url,
                    snippet=_one_line(item.get('content'))[:max_snippet_chars],
                )
            )
        return results[:max_results]

    return Tool[Any](
        web_search,
        name='web_search',
        description='Searches the web for the given query and returns the results.',
    )


def aimlapi_web_fetch_tool(
    client: AIMLAPIToolboxClient | None = None,
    *,
    max_content_length: int = 50_000,
    allowed_domains: list[str] | None = None,
    blocked_domains: list[str] | None = None,
) -> Tool[Any]:
    """Create a `web_fetch` tool backed by the AI/ML API Toolbox (`context-dev/web-scrape-markdown`).

    Pass it to `WebFetch(local=...)` so models without native URL fetching use it.
    The page is fetched by the Toolbox, not from the machine running the agent.

    Args:
        client: The Toolbox client. `None` creates one from `AIMLAPI_API_KEY`.
        max_content_length: Maximum characters of page text to return.
        allowed_domains: Only fetch from these hostnames (exact match, case-insensitive).
        blocked_domains: Never fetch from these hostnames (exact match, case-insensitive).
    """
    if max_content_length < 1:
        raise ValueError(f'`max_content_length` must be positive, got {max_content_length!r}.')
    toolbox = _client_or_default(client)
    allowed = {d.lower().rstrip('.') for d in allowed_domains} if allowed_domains is not None else None
    blocked = {d.lower().rstrip('.') for d in blocked_domains or ()}

    @_recoverable
    async def web_fetch(url: str) -> AIMLAPIPage:
        """Fetch one web page and return its text content.

        Args:
            url: The absolute http(s) URL of the page to read.
        """
        parts = urlsplit(url)
        host = (parts.hostname or '').lower().rstrip('.')
        if parts.scheme not in ('http', 'https') or not host:
            raise ModelRetry(f'{url!r} is not an absolute http(s) URL.')
        if host in blocked or (allowed is not None and host not in allowed):
            raise ModelRetry(f'Fetching from {host!r} is not allowed.')
        output = _as_dict(await toolbox.run(PAGE_TOOL, {'url': url}))
        text = str(output.get('markdown') or '')
        if not text:
            raise ModelRetry(f'No readable content at {url!r}. Try a different URL.')
        if len(text) > max_content_length:
            text = f'{text[: max_content_length - 1]}…'
        title = _one_line(_as_dict(output.get('metadata')).get('title'))
        return AIMLAPIPage(url=str(output.get('url') or url), title=title, content=text)

    return Tool[Any](
        web_fetch,
        name='web_fetch',
        description='Fetches a web page and returns its text content.',
    )
