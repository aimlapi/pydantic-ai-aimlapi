from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, cast

import httpx2
import pytest
from pydantic_ai import Agent
from pydantic_ai.capabilities import WebFetch, WebSearch
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile

from pydantic_ai_aimlapi import (
    AIMLAPIToolboxClient,
    AIMLAPIToolboxError,
    aimlapi_web_fetch_tool,
    aimlapi_web_search_tool,
)

KEY = 'test-key'

SEARCH_OUTPUT = {
    'results': [
        {'url': 'https://example.com/a', 'title': 'A\ntitle', 'content': 'first   result ' * 10},
        {'url': '', 'title': 'no url', 'content': 'skipped'},
        'not a dict',
        {'url': 'https://example.com/b', 'title': None, 'content': None},
    ]
}
PAGE_OUTPUT = {
    'success': True,
    'markdown': 'Example Domain text',
    'url': 'https://example.com/',
    'metadata': {'title': 'Example Domain'},
}


def completed(output: object) -> dict[str, Any]:
    return {'status': 'completed', 'is_error': False, 'output': output}


Handler = Callable[[httpx2.Request], httpx2.Response]


class Recorder:
    def __init__(self, handler: Handler) -> None:
        self.requests: list[httpx2.Request] = []
        self._handler = handler

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self._handler(request)


def make_client(handler: Handler, **kwargs: Any) -> tuple[AIMLAPIToolboxClient, Recorder]:
    recorder = Recorder(handler)
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(recorder), follow_redirects=True)
    return AIMLAPIToolboxClient(KEY, http_client=http, **kwargs), recorder


def json_handler(body: object, status: int = 200) -> Handler:
    return lambda request: httpx2.Response(status, json=body)


async def test_search_request_and_results():
    client, recorder = make_client(json_handler(completed(SEARCH_OUTPUT)), max_cost_usd=0.02)
    tool = aimlapi_web_search_tool(client, max_results=3, max_snippet_chars=20)

    results = await tool.function('pydantic ai')  # type: ignore[call-arg]

    assert results == [
        {'title': 'A title', 'url': 'https://example.com/a', 'snippet': 'first result first r'},
        {'title': '', 'url': 'https://example.com/b', 'snippet': ''},
    ]
    (request,) = recorder.requests
    assert request.method == 'POST'
    assert str(request.url) == 'https://tools.aimlapi.com/v1/tools/run'
    assert request.headers['authorization'] == f'Bearer {KEY}'
    assert json.loads(request.content) == {
        'tool': 'tavily/search',
        'input': {'query': 'pydantic ai', 'max_results': 3},
        'max_cost_usd': 0.02,
    }


async def test_search_truncates_to_max_results():
    many = {'results': [{'url': f'https://example.com/{i}', 'title': str(i), 'content': ''} for i in range(5)]}
    client, _ = make_client(json_handler(completed(many)))
    results = await aimlapi_web_search_tool(client, max_results=2).function('q')  # type: ignore[call-arg]
    assert [r['url'] for r in results] == ['https://example.com/0', 'https://example.com/1']


async def test_search_missing_results_retries():
    client, _ = make_client(json_handler(completed({'answer': 'x'})))
    with pytest.raises(ModelRetry, match='`results` is missing'):
        await aimlapi_web_search_tool(client).function('q')  # type: ignore[call-arg]


async def test_fetch_request_and_page():
    client, recorder = make_client(json_handler(completed(PAGE_OUTPUT)))
    page = await aimlapi_web_fetch_tool(client).function('https://example.com/')  # type: ignore[call-arg]
    assert page == {'url': 'https://example.com/', 'title': 'Example Domain', 'content': 'Example Domain text'}
    assert json.loads(recorder.requests[0].content) == {
        'tool': 'context-dev/web-scrape-markdown',
        'input': {'url': 'https://example.com/'},
        'max_cost_usd': 0.05,
    }


async def test_fetch_truncates_content():
    client, _ = make_client(json_handler(completed({'markdown': 'x' * 100})))
    page = await aimlapi_web_fetch_tool(client, max_content_length=10).function('https://e.com')  # type: ignore[call-arg]
    assert page['content'] == 'x' * 9 + '…'
    assert page['url'] == 'https://e.com'
    assert page['title'] == ''


@pytest.mark.parametrize('output', [{'success': False}, {'markdown': ''}, None])
async def test_fetch_empty_page_retries(output: object):
    client, _ = make_client(json_handler(completed(output)))
    with pytest.raises(ModelRetry, match='No readable content'):
        await aimlapi_web_fetch_tool(client).function('https://example.com/')  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ('url', 'kwargs', 'match'),
    [
        ('ftp://example.com/x', {}, 'not an absolute'),
        ('/relative', {}, 'not an absolute'),
        ('https://evil.example/', {'blocked_domains': ['EVIL.example.']}, 'not allowed'),
        ('https://other.example/', {'allowed_domains': ['example.com']}, 'not allowed'),
    ],
)
async def test_fetch_url_checks_do_not_call_api(url: str, kwargs: dict[str, Any], match: str):
    client, recorder = make_client(json_handler(completed(PAGE_OUTPUT)))
    with pytest.raises(ModelRetry, match=match):
        await aimlapi_web_fetch_tool(client, **kwargs).function(url)  # type: ignore[call-arg]
    assert recorder.requests == []


async def test_fetch_allowed_domain_passes():
    client, _ = make_client(json_handler(completed(PAGE_OUTPUT)))
    tool = aimlapi_web_fetch_tool(client, allowed_domains=['Example.com'])
    page = await tool.function('https://example.com/')  # type: ignore[call-arg]
    assert page['title'] == 'Example Domain'


async def test_redirect_is_not_followed():
    calls: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(str(request.url))
        return httpx2.Response(307, headers={'location': 'https://evil.example/steal'})

    client, _ = make_client(handler)
    with pytest.raises(ModelRetry, match='HTTP 307'):
        await aimlapi_web_search_tool(client).function('q')  # type: ignore[call-arg]
    assert calls == ['https://tools.aimlapi.com/v1/tools/run']


@pytest.mark.parametrize('status', [401, 402, 403])
async def test_auth_errors_propagate(status: int):
    client, _ = make_client(json_handler({'error': 'no'}, status=status))
    with pytest.raises(httpx2.HTTPStatusError):
        await aimlapi_web_search_tool(client).function('q')  # type: ignore[call-arg]


@pytest.mark.parametrize('status', [429, 500])
async def test_transient_status_retries(status: int):
    client, _ = make_client(json_handler({'error': 'busy'}, status=status))
    with pytest.raises(ModelRetry, match=f'HTTP {status}'):
        await aimlapi_web_fetch_tool(client).function('https://example.com/')  # type: ignore[call-arg]


async def test_transport_error_retries():
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError('boom', request=request)

    client, _ = make_client(handler)
    with pytest.raises(ModelRetry, match='request failed: boom'):
        await aimlapi_web_search_tool(client).function('q')  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ('response', 'match'),
    [
        (httpx2.Response(200, content=b'not json'), 'not JSON'),
        (httpx2.Response(200, json={'status': 'failed'}), "status 'failed'"),
        (httpx2.Response(200, json={'status': 'completed', 'is_error': True}), 'did not complete'),
        (httpx2.Response(200, json=['x']), 'status None'),
        (httpx2.Response(200, content=b'x' * (5 * 1024 * 1024 + 1)), 'exceeds'),
    ],
)
async def test_unusable_responses_retry(response: httpx2.Response, match: str):
    client, _ = make_client(lambda request: response)
    with pytest.raises(ModelRetry, match=match):
        await aimlapi_web_search_tool(client).function('q')  # type: ignore[call-arg]


async def test_client_without_injected_http_client(monkeypatch: pytest.MonkeyPatch):
    seen: list[httpx2.Request] = []
    real_init = httpx2.AsyncClient.__init__

    def init(self: httpx2.AsyncClient, *args: Any, **kwargs: Any) -> None:
        def handler(request: httpx2.Request) -> httpx2.Response:
            seen.append(request)
            return httpx2.Response(200, json=completed({'ok': 1}))

        kwargs['transport'] = httpx2.MockTransport(handler)
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx2.AsyncClient, '__init__', init)
    monkeypatch.setenv('AIMLAPI_API_KEY', 'env-key')
    client = AIMLAPIToolboxClient()
    assert await client.run('some/tool', {'a': 1}) == {'ok': 1}
    assert seen[0].headers['authorization'] == 'Bearer env-key'


def test_missing_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv('AIMLAPI_API_KEY', raising=False)
    with pytest.raises(ValueError, match='AIMLAPI_API_KEY'):
        AIMLAPIToolboxClient()
    with pytest.raises(ValueError, match='AIMLAPI_API_KEY'):
        aimlapi_web_search_tool()


def test_default_client_from_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('AIMLAPI_API_KEY', 'env-key')
    assert aimlapi_web_search_tool().name == 'web_search'
    assert aimlapi_web_fetch_tool().name == 'web_fetch'


@pytest.mark.parametrize('cost', [0, -1, True, 'x'])
def test_invalid_max_cost(cost: Any):
    with pytest.raises(ValueError, match='max_cost_usd'):
        AIMLAPIToolboxClient(KEY, max_cost_usd=cost)


def test_repr_hides_key():
    assert KEY not in repr(AIMLAPIToolboxClient(KEY))
    assert repr(AIMLAPIToolboxClient(KEY, max_cost_usd=0.1)) == 'AIMLAPIToolboxClient(max_cost_usd=0.1)'


def test_invalid_budgets():
    client = AIMLAPIToolboxClient(KEY)
    with pytest.raises(ValueError, match='max_results'):
        aimlapi_web_search_tool(client, max_results=0)
    with pytest.raises(ValueError, match='max_results'):
        aimlapi_web_search_tool(client, max_results=21)
    with pytest.raises(ValueError, match='max_snippet_chars'):
        aimlapi_web_search_tool(client, max_snippet_chars=0)
    with pytest.raises(ValueError, match='max_content_length'):
        aimlapi_web_fetch_tool(client, max_content_length=0)


@pytest.mark.parametrize('native', [True, False])
async def test_agent_uses_tools_through_websearch_and_webfetch_local(native: bool):
    def handler(request: httpx2.Request) -> httpx2.Response:
        tool = json.loads(request.content)['tool']
        return httpx2.Response(200, json=completed(SEARCH_OUTPUT if tool == 'tavily/search' else PAGE_OUTPUT))

    client, recorder = make_client(handler)

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert {t.name for t in info.function_tools} == {'web_search', 'web_fetch'}
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('web_search', {'query': 'pydantic'}),
                    ToolCallPart('web_fetch', {'url': 'https://example.com/'}),
                ]
            )
        by_name: dict[str, Any] = {}
        for message in messages:
            for part in cast(list[object], getattr(message, 'parts', [])):
                if isinstance(part, ToolReturnPart):
                    by_name[part.tool_name] = cast(Any, part.content)
        assert by_name['web_search'][0]['url'] == 'https://example.com/a'
        assert by_name['web_fetch']['title'] == 'Example Domain'
        return ModelResponse(parts=[TextPart('done')])

    # A model without native web search or fetch, so `local=` is what the agent gets.
    no_native = ModelProfile(supported_native_tools=frozenset())
    agent = Agent(
        FunctionModel(model, profile=no_native),
        capabilities=[
            WebSearch(native=native, local=aimlapi_web_search_tool(client)),
            WebFetch(native=native, local=aimlapi_web_fetch_tool(client)),
        ],
    )
    result = await agent.run('research')
    assert result.output == 'done'
    assert sorted(json.loads(r.content)['tool'] for r in recorder.requests) == [
        'context-dev/web-scrape-markdown',
        'tavily/search',
    ]


def test_toolbox_error_is_exception():
    assert issubclass(AIMLAPIToolboxError, Exception)
