"""AI/ML API toolset -- gives agents web search, page retrieval, and screenshots backed by the AI/ML API Toolbox."""

from __future__ import annotations

import functools
import json
import math
import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass
from typing import Concatenate, ParamSpec, Protocol, TypeVar

import anyio
import httpx2
from typing_extensions import TypedDict

from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import ToolReturn
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness._durable import ToolOperation, raise_retry
from pydantic_ai_harness._output import truncate_head
from pydantic_ai_harness._typeguards import is_object_dict, is_object_list
from pydantic_ai_harness.keenable._toolset import validated_budget

AIMLAPI_MAX_RESULTS = 20
"""The most results one search returns; the Toolbox's `tavily/search` tool rejects a larger `max_results`."""

AIMLAPI_TOOLS_URL = 'https://tools.aimlapi.com'
"""The AI/ML API Toolbox. The API key is only ever sent here."""

SEARCH_TOOL = 'tavily/search'
PAGE_TOOL = 'exa/contents'
SCREENSHOT_TOOL = 'context-dev/web-screenshot'

_P = ParamSpec('_P')
_R = TypeVar('_R')
_SelfT = TypeVar('_SelfT')


class AIMLAPISource(TypedDict):
    """One source behind a tool result, carried in `ToolReturn.metadata['sources']`."""

    url: str
    title: str | None


class _MalformedResponse(Exception):
    """A 2xx response from the Toolbox that is not a completed run with the output its tool documents."""


class AIMLAPIClient(Protocol):
    """The subset of the AI/ML API Toolbox that `AIMLAPISearchToolset` calls.

    Any object with these three methods can back the toolset. Pass one via
    `AIMLAPISearch.client` to configure authentication explicitly, or to
    substitute a fake in tests.
    """

    async def search(self, query: str, *, max_results: int) -> Sequence[Mapping[str, object]]:
        """Search the web and return up to `max_results` raw result objects."""
        ...  # pragma: no cover

    async def fetch(self, url: str) -> Mapping[str, object]:
        """Retrieve one page and return the raw result object."""
        ...  # pragma: no cover

    async def screenshot(self, url: str, *, full_page: bool) -> Mapping[str, object]:
        """Capture one page and return the raw result object, with the image URL under `screenshot`."""
        ...  # pragma: no cover


class HttpAIMLAPIClient:
    """The default `AIMLAPIClient`, running AI/ML API Toolbox tools over `httpx2`.

    Every call is one `POST /v1/tools/run` to `https://tools.aimlapi.com`, the
    only host the API key is sent to. Redirects are never followed, so the
    `Authorization` header cannot be carried to another host.
    """

    _TIMEOUT_SECONDS = 60.0
    _MAX_RESPONSE_BYTES = 10 * 1024 * 1024
    _API_KEY_ENV = 'AIMLAPI_API_KEY'

    def __init__(
        self,
        *,
        api_key: str | None = None,
        max_cost_usd: float = 0.05,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        """Configure the client.

        Args:
            api_key: The AI/ML API key. Defaults to the `AIMLAPI_API_KEY`
                environment variable.
            max_cost_usd: The most one tool run may cost, sent with every run
                as `max_cost_usd`. A run that would cost more is refused
                before it starts.
            http_client: The `httpx2.AsyncClient` to send every request through,
                to reuse connections or to configure a proxy, TLS, or a retrying
                transport. It stays open; closing it is up to you. Defaults to a
                new client for each request, closed when the request ends.

        Raises:
            UserError: If there is no API key, or `max_cost_usd` is not a
                positive number.
        """
        key = (api_key if api_key is not None else os.environ.get(self._API_KEY_ENV, '')).strip()
        if not key:
            raise UserError(
                'The AI/ML API capability needs an API key: set the AIMLAPI_API_KEY environment variable, '
                'or pass a configured client, e.g. AIMLAPISearch(client=HttpAIMLAPIClient(api_key=...)). '
                'Keys: https://aimlapi.com/app/keys'
            )
        if (
            isinstance(max_cost_usd, bool)
            or not isinstance(max_cost_usd, int | float)
            or not math.isfinite(max_cost_usd)
            or max_cost_usd <= 0
        ):
            raise UserError(f'`max_cost_usd` must be a positive number, got {max_cost_usd!r}')
        self._api_key = key
        self._max_cost_usd = float(max_cost_usd)
        self._http_client = http_client

    async def run(self, tool: str, arguments: Mapping[str, object]) -> object:
        """Run one Toolbox tool and return its `output`.

        The HTTPX timeout bounds each read, and the deadline bounds the whole
        exchange. The body is read in chunks and abandoned once it passes
        `_MAX_RESPONSE_BYTES`.
        """
        stack = AsyncExitStack()
        response: httpx2.Response | None = None
        body_complete = False
        try:
            client = (
                self._http_client
                if self._http_client is not None
                else await stack.enter_async_context(httpx2.AsyncClient(timeout=self._TIMEOUT_SECONDS))
            )
            with anyio.fail_after(self._TIMEOUT_SECONDS):
                # An injected client may follow redirects, and HTTPX keeps the
                # `Authorization` header on a redirect to another host, so the
                # key would reach wherever the server points.
                response = await stack.enter_async_context(
                    client.stream(
                        'POST',
                        f'{AIMLAPI_TOOLS_URL}/v1/tools/run',
                        json={'tool': tool, 'input': dict(arguments), 'max_cost_usd': self._max_cost_usd},
                        headers={'Authorization': f'Bearer {self._api_key}'},
                        follow_redirects=False,
                    )
                )
                # A 3xx raises here too, so a redirect is never read as a result.
                response.raise_for_status()
                content = bytearray()
                async for chunk in response.aiter_bytes():
                    content += chunk
                    if len(content) > self._MAX_RESPONSE_BYTES:
                        raise httpx2.ReadError(
                            f'response body exceeds {self._MAX_RESPONSE_BYTES} bytes', request=response.request
                        )
                body_complete = True
        finally:
            with anyio.CancelScope(shield=True):
                close_incomplete = response is not None and not body_complete and response.is_closed
                await stack.aclose()
                # Same workaround as the Keenable client:
                # https://github.com/pydantic/httpx2/issues/1326
                if close_incomplete and response is not None and isinstance(response.stream, httpx2.AsyncByteStream):
                    with suppress(Exception):
                        await response.stream.aclose()
        try:
            run = json.loads(content)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise _MalformedResponse(str(error)) from error
        if not is_object_dict(run) or run.get('status') != 'completed' or run.get('is_error'):
            status = run.get('status') if is_object_dict(run) else None
            raise _MalformedResponse(f'the {tool} run did not complete (status {status!r})')
        return run.get('output')

    @staticmethod
    def _string_keyed(payload: object) -> dict[str, object]:
        """Narrow a decoded JSON value to a string-keyed mapping, or an empty one."""
        if not is_object_dict(payload):
            return {}
        return {str(key): value for key, value in payload.items()}

    async def search(self, query: str, *, max_results: int) -> list[dict[str, object]]:
        """Search the web with the Toolbox's `tavily/search` tool."""
        output = self._string_keyed(await self.run(SEARCH_TOOL, {'query': query, 'max_results': max_results}))
        results = output.get('results')
        if not is_object_list(results):
            raise _MalformedResponse('`results` is missing or not a list')
        return [
            {'url': mapped.get('url'), 'title': mapped.get('title'), 'snippet': mapped.get('content')}
            for mapped in (self._string_keyed(entry) for entry in results)
            if mapped
        ]

    async def fetch(self, url: str) -> dict[str, object]:
        """Retrieve a page as text with the Toolbox's `exa/contents` tool."""
        output = self._string_keyed(await self.run(PAGE_TOOL, {'urls': [url], 'text': True}))
        results = output.get('results')
        first = self._string_keyed(results[0]) if is_object_list(results) and results else {}
        return {'url': first.get('url'), 'title': first.get('title'), 'content': first.get('text')}

    async def screenshot(self, url: str, *, full_page: bool) -> dict[str, object]:
        """Capture a page with the Toolbox's `context-dev/web-screenshot` tool."""
        return self._string_keyed(await self.run(SCREENSHOT_TOOL, {'directUrl': url, 'fullScreenshot': full_page}))


@dataclass(frozen=True)
class AIMLAPISearchOperations:
    """The durable operations an `AIMLAPISearch` capability runs its toolset's Toolbox requests through."""

    web_search: ToolOperation
    get_page: ToolOperation
    screenshot: ToolOperation


class AIMLAPISearchToolset(FunctionToolset[AgentDepsT]):
    """Gives an agent web research tools backed by the AI/ML API Toolbox.

    `web_search` surveys the web and returns results with a short excerpt of
    each page, `get_page` retrieves one specific URL as text, and `screenshot`
    captures one URL as an image and returns its URL.

    Each tool returns a `ToolReturn` whose `return_value` is the text the model
    sees and whose `metadata['sources']` lists the URLs and titles behind it
    (`AIMLAPISource` dicts). `screenshot` also puts the image URL in
    `metadata['screenshot_url']`.
    """

    _MAX_TITLE_CHARS = 300
    _MAX_URL_CHARS = 2048

    def __init__(
        self,
        *,
        client: AIMLAPIClient | None,
        num_results: int,
        max_snippet_chars: int,
        max_page_chars: int,
        full_page_screenshots: bool = False,
        id: str | None = None,
        operations: AIMLAPISearchOperations | None = None,
    ) -> None:
        """Configure the tools.

        Args:
            client: The client the tools call. `None` uses an `HttpAIMLAPIClient`
                configured from the `AIMLAPI_API_KEY` environment variable.
            num_results: Number of results `web_search` asks for, from 1 to 20.
            max_snippet_chars: Maximum characters of excerpt `web_search`
                returns per result.
            max_page_chars: Maximum characters of page text `get_page` returns,
                truncation marker included.
            full_page_screenshots: Whether `screenshot` captures the whole page
                rather than the first viewport.
            id: An optional unique ID for the toolset, which durable execution
                needs to identify it.
            operations: The durable operations each tool's request runs
                through. `None` makes the request directly.

        Raises:
            ValueError: If a budget is not a positive integer, or
                `num_results` is above 20.
        """
        super().__init__(id=id)
        self._num_results = validated_budget('num_results', num_results, limit=AIMLAPI_MAX_RESULTS)
        self._max_snippet_chars = validated_budget('max_snippet_chars', max_snippet_chars)
        self._max_page_chars = validated_budget('max_page_chars', max_page_chars)
        self._full_page_screenshots = full_page_screenshots
        self._client: AIMLAPIClient = client if client is not None else HttpAIMLAPIClient()
        self._operations = operations
        self.add_function(self.web_search, name='web_search')
        self.add_function(self.get_page, name='get_page')
        self.add_function(self.screenshot, name='screenshot')

    @staticmethod
    def _source_list(sources: Mapping[str, str | None]) -> list[AIMLAPISource]:
        return [{'url': url, 'title': title} for url, title in sources.items()]

    @staticmethod
    def _one_line(text: object) -> str:
        """Collapse whitespace, so third-party text can't start a line that looks like another result."""
        return ' '.join(str(text).split())

    @classmethod
    def _usable_url(cls, value: object) -> str | None:
        url = str(value or '').strip()
        if not url or len(url) > cls._MAX_URL_CHARS or any(char.isspace() for char in url):
            return None
        return url

    @staticmethod
    def _recoverable(
        fn: Callable[Concatenate[_SelfT, _P], Awaitable[_R]],
    ) -> Callable[Concatenate[_SelfT, _P], Awaitable[_R]]:
        """Convert transient Toolbox failures into `ModelRetry`.

        A 401/402/403 means a bad key or an exhausted balance, configuration the
        model cannot fix, so it propagates. Everything else the HTTP client
        raises (rate limits, 5xx, a rejected argument, a run that did not
        complete, a deadline) is something a model can recover from.
        """
        auth_statuses = frozenset({401, 402, 403})

        @functools.wraps(fn)
        async def wrapper(self: _SelfT, *args: _P.args, **kwargs: _P.kwargs) -> _R:
            try:
                return await fn(self, *args, **kwargs)
            except httpx2.HTTPStatusError as error:
                if error.response.status_code in auth_statuses:
                    raise
                response = error.response
                raise ModelRetry(
                    f'AI/ML API request failed with HTTP {response.status_code} {response.reason_phrase}.'
                ) from error
            except httpx2.HTTPError as error:
                raise ModelRetry(f'AI/ML API request failed: {error}') from error
            except TimeoutError as error:
                raise ModelRetry('AI/ML API request timed out.') from error
            except _MalformedResponse as error:
                raise ModelRetry(f'AI/ML API returned an unusable response: {error}') from error

        return wrapper

    @_recoverable
    async def web_search(self, query: str) -> ToolReturn[str]:
        """Search the web and return matching pages, each with a short excerpt.

        Args:
            query: The search query. Natural-language questions and keyword
                queries both work.

        Returns:
            The matching pages, each with title, URL, and an excerpt.
        """
        if self._operations is not None:
            return raise_retry(await self._operations.web_search(query))
        found = await self._client.search(query, max_results=self._num_results)
        results = [(url, result) for result in found if (url := self._usable_url(result.get('url')))]
        results = results[: self._num_results]
        if not results:
            return ToolReturn(f'No results found for {query!r}.', metadata={'sources': []})

        lines: list[str] = []
        sources: dict[str, str | None] = {}
        for index, (url, result) in enumerate(results, start=1):
            title = self._one_line(result.get('title') or '')[: self._MAX_TITLE_CHARS] or None
            sources[url] = title
            lines.append(f'{index}. {title or url}\n   {url}')
            excerpt = self._one_line(result.get('snippet') or '')[: self._max_snippet_chars]
            if excerpt:
                lines.append(f'   {excerpt}')
        return ToolReturn('\n'.join(lines), metadata={'sources': self._source_list(sources)})

    @_recoverable
    async def get_page(self, url: str) -> ToolReturn[str]:
        """Retrieve one web page and return its text content.

        Args:
            url: The absolute URL of the page to read.

        Returns:
            The page text, truncated to the configured budget.
        """
        if self._operations is not None:
            return raise_retry(await self._operations.get_page(url))
        page = await self._client.fetch(url)
        content = str(page.get('content') or '')
        if not content:
            raise ModelRetry(f'No readable content at {url!r}. Try a different URL.')
        page_text = truncate_head(content, self._max_page_chars)
        if len(page_text) > self._max_page_chars:
            page_text = f'{content[: self._max_page_chars - 1]}…'
        title = page.get('title') or None
        resolved = self._usable_url(page.get('url')) or url
        return ToolReturn(page_text, metadata={'sources': self._source_list({resolved: str(title) if title else None})})

    @_recoverable
    async def screenshot(self, url: str) -> ToolReturn[str]:
        """Capture a rendered screenshot of one web page.

        Args:
            url: The absolute URL of the page to capture.

        Returns:
            The URL of the screenshot image.
        """
        if self._operations is not None:
            return raise_retry(await self._operations.screenshot(url))
        shot = await self._client.screenshot(url, full_page=self._full_page_screenshots)
        image_url = self._usable_url(shot.get('screenshot'))
        if image_url is None:
            raise ModelRetry(f'No screenshot was captured for {url!r}. Try a different URL.')
        return ToolReturn(
            f'Screenshot of {url}: {image_url}',
            metadata={'sources': self._source_list({url: None}), 'screenshot_url': image_url},
        )
