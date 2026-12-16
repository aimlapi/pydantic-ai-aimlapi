"""A minimal client for the AI/ML API Toolbox `POST /v1/tools/run` endpoint."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from contextlib import aclosing
from typing import Any

import httpx2

__all__ = ('AIMLAPI_TOOLS_URL', 'PAGE_TOOL', 'SEARCH_TOOL', 'AIMLAPIToolboxClient', 'AIMLAPIToolboxError')

AIMLAPI_TOOLS_URL = 'https://tools.aimlapi.com'
"""The only origin the API key is ever sent to."""

SEARCH_TOOL = 'tavily/search'
PAGE_TOOL = 'context-dev/web-scrape-markdown'

_DEFAULT_TIMEOUT_SECONDS = 60.0
_MAX_RESPONSE_BYTES = 5 * 1024 * 1024


class AIMLAPIToolboxError(Exception):
    """The Toolbox answered, but not with a completed run the tools can use."""


class AIMLAPIToolboxClient:
    """Runs AI/ML API Toolbox tools.

    The key is sent only to `https://tools.aimlapi.com`, and redirects are never
    followed, so the `Authorization` header cannot be forwarded to another host.
    Every run carries a `max_cost_usd` limit.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        max_cost_usd: float = 0.05,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        """Configure the client.

        Args:
            api_key: The AI/ML API key. `None` reads `AIMLAPI_API_KEY` from the environment.
            max_cost_usd: The most a single tool run may cost, in US dollars.
            timeout: Request timeout in seconds.
            http_client: An optional `httpx2.AsyncClient` to send requests with.

        Raises:
            ValueError: If no key is available or `max_cost_usd` is not positive.
        """
        key = api_key if api_key is not None else os.environ.get('AIMLAPI_API_KEY')
        if not key:
            raise ValueError('Set the `AIMLAPI_API_KEY` environment variable or pass `api_key=`.')
        if isinstance(max_cost_usd, bool) or not isinstance(max_cost_usd, int | float) or not max_cost_usd > 0:
            raise ValueError(f'`max_cost_usd` must be a positive number, got {max_cost_usd!r}.')
        self._api_key = key
        self.max_cost_usd = float(max_cost_usd)
        self._timeout = timeout
        self._http_client = http_client

    def __repr__(self) -> str:
        return f'{type(self).__name__}(max_cost_usd={self.max_cost_usd!r})'

    async def run(self, tool: str, arguments: Mapping[str, Any]) -> Any:
        """Run one Toolbox tool and return its `output`.

        Raises:
            httpx2.HTTPStatusError: On a non-2xx answer, including any redirect.
            httpx2.HTTPError: On a transport failure.
            AIMLAPIToolboxError: If the body is too large, not JSON, or not a completed run.
        """
        payload = {'tool': tool, 'input': dict(arguments), 'max_cost_usd': self.max_cost_usd}
        headers = {'Authorization': f'Bearer {self._api_key}'}
        if self._http_client is not None:
            content = await self._post(self._http_client, payload, headers)
        else:
            async with httpx2.AsyncClient(timeout=self._timeout) as client:
                content = await self._post(client, payload, headers)
        try:
            run = json.loads(content)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise AIMLAPIToolboxError(f'the {tool} run returned a body that is not JSON') from error
        if not isinstance(run, dict) or run.get('status') != 'completed' or run.get('is_error'):  # pyright: ignore[reportUnknownMemberType]
            status: Any = run.get('status') if isinstance(run, dict) else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
            raise AIMLAPIToolboxError(f'the {tool} run did not complete (status {status!r})')
        return run.get('output')  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]

    async def _post(self, client: httpx2.AsyncClient, payload: dict[str, Any], headers: dict[str, str]) -> bytes:
        async with client.stream(
            'POST',
            f'{AIMLAPI_TOOLS_URL}/v1/tools/run',
            json=payload,
            headers=headers,
            timeout=self._timeout,
            follow_redirects=False,
        ) as response:
            # A 3xx raises here too, so a redirect is never read as a result.
            response.raise_for_status()
            content = bytearray()
            async with aclosing(response.aiter_bytes()) as chunks:
                async for chunk in chunks:
                    content += chunk
                    if len(content) > _MAX_RESPONSE_BYTES:
                        raise AIMLAPIToolboxError(f'response body exceeds {_MAX_RESPONSE_BYTES} bytes')
        return bytes(content)
