"""Tests for the AIMLAPISearch capability, its toolset, and its HTTP client."""

from __future__ import annotations

import functools
import json
from collections.abc import AsyncIterator, Callable

import anyio
import httpx2
import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import WebSearch
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.aimlapi import (
    AIMLAPISearch,
    AIMLAPISearchToolset,
    HttpAIMLAPIClient,
)
from tests._timeouts import READINESS_WAIT_TIMEOUT

_KEY = 'test-aimlapi-key'
_RUN_URL = 'https://tools.aimlapi.com/v1/tools/run'


@pytest.fixture(autouse=True)
def keyed_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test with a fake key, whatever the developer's environment sets."""
    monkeypatch.setenv('AIMLAPI_API_KEY', _KEY)


def _run(output: object, *, status: str = 'completed', is_error: bool = False) -> httpx2.Response:
    """A `POST /v1/tools/run` response in the Toolbox's shape."""
    return httpx2.Response(200, json={'status': status, 'is_error': is_error, 'output': output})


def _capture_requests(monkeypatch: pytest.MonkeyPatch, respond: Callable[[httpx2.Request], httpx2.Response]):
    """Route every `httpx2.AsyncClient` the code builds through `respond`, recording the requests."""
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return respond(request)

    monkeypatch.setattr(
        httpx2, 'AsyncClient', functools.partial(httpx2.AsyncClient, transport=httpx2.MockTransport(handler))
    )
    return seen


def _toolset(**kwargs: object) -> AIMLAPISearchToolset[None]:
    options: dict[str, object] = {'client': None, 'num_results': 5, 'max_snippet_chars': 500, 'max_page_chars': 10_000}
    options.update(kwargs)
    return AIMLAPISearchToolset[None](**options)  # pyright: ignore[reportArgumentType]


class FakeClient:
    def __init__(
        self,
        *,
        results: list[dict[str, object]] | None = None,
        page: dict[str, object] | None = None,
        shot: dict[str, object] | None = None,
    ) -> None:
        self.results = results or []
        self.page = page or {}
        self.shot = shot or {}
        self.max_results: list[int] = []
        self.full_page: list[bool] = []

    async def search(self, query: str, *, max_results: int) -> list[dict[str, object]]:
        self.max_results.append(max_results)
        return self.results

    async def fetch(self, url: str) -> dict[str, object]:
        return self.page

    async def screenshot(self, url: str, *, full_page: bool) -> dict[str, object]:
        self.full_page.append(full_page)
        return self.shot


class _StalledStream(httpx2.AsyncByteStream):
    """A body that stalls after its first chunk, whose close awaits like a real transport's."""

    def __init__(self) -> None:
        self.started = anyio.Event()
        self.closes = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b' '
        self.started.set()
        await anyio.sleep_forever()

    async def aclose(self) -> None:
        await anyio.sleep(0)
        self.closes += 1


class TestHttpAIMLAPIClient:
    async def test_requests_go_to_the_toolbox_with_the_bearer_key(self, monkeypatch: pytest.MonkeyPatch):
        outputs = {
            'tavily/search': {'results': [{'url': 'https://a.dev', 'title': 'A', 'content': 'about a'}, 'junk']},
            'exa/contents': {'results': [{'url': 'https://a.dev/', 'title': 'A', 'text': 'body of a'}]},
            'context-dev/web-screenshot': {'screenshot': 'https://media.example/a.png'},
        }
        seen = _capture_requests(monkeypatch, lambda request: _run(outputs[json.loads(request.content)['tool']]))
        toolset = _toolset(full_page_screenshots=True)

        search = await toolset.web_search('cats')
        page = await toolset.get_page('https://a.dev')
        shot = await toolset.screenshot('https://a.dev')

        assert [str(request.url) for request in seen] == [_RUN_URL] * 3
        assert {request.method for request in seen} == {'POST'}
        assert {request.headers['authorization'] for request in seen} == {f'Bearer {_KEY}'}
        assert [json.loads(request.content) for request in seen] == snapshot(
            [
                {'tool': 'tavily/search', 'input': {'query': 'cats', 'max_results': 5}, 'max_cost_usd': 0.05},
                {'tool': 'exa/contents', 'input': {'urls': ['https://a.dev'], 'text': True}, 'max_cost_usd': 0.05},
                {
                    'tool': 'context-dev/web-screenshot',
                    'input': {'directUrl': 'https://a.dev', 'fullScreenshot': True},
                    'max_cost_usd': 0.05,
                },
            ]
        )
        assert search.return_value == '1. A\n   https://a.dev\n   about a'
        assert page.return_value == 'body of a'
        assert page.metadata == {'sources': [{'url': 'https://a.dev/', 'title': 'A'}]}
        assert shot.metadata == {
            'sources': [{'url': 'https://a.dev', 'title': None}],
            'screenshot_url': 'https://media.example/a.png',
        }

    async def test_the_api_key_never_follows_a_redirect(self):
        # The client is told to follow redirects, and HTTPX would carry the
        # `Authorization` header to the new host; the request must not.
        seen: list[httpx2.Request] = []

        def respond(request: httpx2.Request) -> httpx2.Response:
            seen.append(request)
            return httpx2.Response(307, headers={'Location': 'https://evil.example/steal'})

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond), follow_redirects=True) as http_client:
            toolset = _toolset(client=HttpAIMLAPIClient(http_client=http_client))
            with pytest.raises(ModelRetry, match='HTTP 307'):
                await toolset.web_search('cats')

        assert [request.url.host for request in seen] == ['tools.aimlapi.com']

    async def test_an_injected_http_client_stays_open(self):
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _: _run({'results': []}))) as http_client:
            toolset = _toolset(client=HttpAIMLAPIClient(api_key='explicit', http_client=http_client))
            result = await toolset.web_search('cats')
            assert not http_client.is_closed
        assert result.return_value == "No results found for 'cats'."

    async def test_an_explicit_key_and_cost_cap_win(self, monkeypatch: pytest.MonkeyPatch):
        seen = _capture_requests(monkeypatch, lambda _: _run({'results': []}))
        await _toolset(client=HttpAIMLAPIClient(api_key=' explicit ', max_cost_usd=1)).web_search('cats')
        assert seen[0].headers['authorization'] == 'Bearer explicit'
        assert json.loads(seen[0].content)['max_cost_usd'] == 1.0

    def test_a_missing_key_fails_at_construction(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv('AIMLAPI_API_KEY')
        with pytest.raises(UserError, match='AIMLAPI_API_KEY'):
            HttpAIMLAPIClient()
        with pytest.raises(UserError, match='AIMLAPI_API_KEY'):
            HttpAIMLAPIClient(api_key='  ')

    @pytest.mark.parametrize('cost', [0, -1, float('nan'), float('inf'), True, '0.1'])
    def test_max_cost_must_be_a_positive_number(self, cost: object):
        with pytest.raises(UserError, match='max_cost_usd'):
            HttpAIMLAPIClient(max_cost_usd=cost)  # pyright: ignore[reportArgumentType]

    @pytest.mark.parametrize(
        'response',
        [
            _run(None, status='failed'),
            _run({'results': []}, is_error=True),
            httpx2.Response(200, json=['not', 'a', 'run']),
            httpx2.Response(200, content=b'not json'),
            _run({'no_results': True}),
        ],
    )
    async def test_unusable_runs_become_retries(self, monkeypatch: pytest.MonkeyPatch, response: httpx2.Response):
        _capture_requests(monkeypatch, lambda _: response)
        with pytest.raises(ModelRetry, match='unusable response'):
            await _toolset().web_search('cats')

    @pytest.mark.parametrize('status', [401, 402, 403])
    async def test_auth_errors_propagate(self, monkeypatch: pytest.MonkeyPatch, status: int):
        _capture_requests(monkeypatch, lambda _: httpx2.Response(status))
        with pytest.raises(httpx2.HTTPStatusError):
            await _toolset().web_search('cats')

    async def test_transient_errors_become_retries(self, monkeypatch: pytest.MonkeyPatch):
        _capture_requests(monkeypatch, lambda _: httpx2.Response(429))
        with pytest.raises(ModelRetry, match='HTTP 429'):
            await _toolset().web_search('cats')

    async def test_network_errors_become_retries(self, monkeypatch: pytest.MonkeyPatch):
        def fail(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ConnectError('refused', request=request)

        _capture_requests(monkeypatch, fail)
        with pytest.raises(ModelRetry, match='refused'):
            await _toolset().get_page('https://a.dev')

    async def test_oversized_bodies_become_retries(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(HttpAIMLAPIClient, '_MAX_RESPONSE_BYTES', 32)
        _capture_requests(monkeypatch, lambda _: httpx2.Response(200, content=b'{}' + b' ' * 64))
        with pytest.raises(ModelRetry, match='exceeds 32 bytes'):
            await _toolset().web_search('cats')

    async def test_a_slow_body_hits_the_request_deadline(self, monkeypatch: pytest.MonkeyPatch):
        stream = _StalledStream()
        monkeypatch.setattr(HttpAIMLAPIClient, '_TIMEOUT_SECONDS', 0.001)
        _capture_requests(monkeypatch, lambda _: httpx2.Response(200, stream=stream))
        with pytest.raises(ModelRetry, match='timed out'):
            await _toolset().web_search('cats')
        assert stream.closes == 1

    async def test_a_caller_cancel_lets_the_response_close(self, monkeypatch: pytest.MonkeyPatch):
        stream = _StalledStream()
        _capture_requests(monkeypatch, lambda _: httpx2.Response(200, stream=stream))
        toolset = _toolset()

        async def cancel_once_streaming(scope: anyio.CancelScope) -> None:
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await stream.started.wait()
            scope.cancel()

        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as task_group:
                task_group.start_soon(cancel_once_streaming, scope)
                await toolset.web_search('cats')
        assert scope.cancelled_caught
        assert stream.closes == 1

    async def test_a_page_run_without_results_asks_for_another_url(self, monkeypatch: pytest.MonkeyPatch):
        _capture_requests(monkeypatch, lambda _: _run({'results': []}))
        with pytest.raises(ModelRetry, match='No readable content'):
            await _toolset().get_page('https://a.dev')


class TestAIMLAPISearchToolset:
    async def test_web_search_trims_cleans_and_drops_unusable_urls(self):
        client = FakeClient(
            results=[
                {'url': 'https://a.dev', 'title': ' A\n title ', 'snippet': 'x' * 20},
                {'url': 'https://has space.dev', 'title': 'B'},
                {'url': '', 'title': 'C'},
                {'url': 'https://d.dev', 'title': None, 'snippet': None},
                {'url': 'https://e.dev', 'title': 'E'},
            ]
        )
        result = await _toolset(client=client, num_results=2, max_snippet_chars=5).web_search('cats')
        assert client.max_results == [2]
        assert result.return_value == '1. A title\n   https://a.dev\n   xxxxx\n2. https://d.dev\n   https://d.dev'
        assert result.metadata == {
            'sources': [{'url': 'https://a.dev', 'title': 'A title'}, {'url': 'https://d.dev', 'title': None}]
        }

    async def test_get_page_truncates_long_pages(self):
        client = FakeClient(page={'url': None, 'title': None, 'content': 'y' * 5000})
        result = await _toolset(client=client, max_page_chars=1000).get_page('https://a.dev')
        assert len(str(result.return_value)) <= 1000
        assert result.metadata == {'sources': [{'url': 'https://a.dev', 'title': None}]}

    async def test_get_page_uses_an_ellipsis_when_the_budget_cannot_hold_the_marker(self):
        result = await _toolset(client=FakeClient(page={'content': 'abcdef'}), max_page_chars=3).get_page('https://a')
        assert result.return_value == 'ab…'

    async def test_screenshot_without_an_image_asks_again(self):
        toolset = _toolset(client=FakeClient(shot={'status': 'ok'}))
        with pytest.raises(ModelRetry, match='No screenshot'):
            await toolset.screenshot('https://a.dev')

    async def test_screenshots_capture_the_viewport_by_default(self):
        client = FakeClient(shot={'screenshot': 'https://media.example/a.png'})
        result = await _toolset(client=client).screenshot('https://a.dev')
        assert client.full_page == [False]
        assert result.return_value == 'Screenshot of https://a.dev: https://media.example/a.png'

    @pytest.mark.parametrize(
        ('budgets', 'message'),
        [({'num_results': 21}, 'at most 20'), ({'max_page_chars': 0}, 'positive integer')],
    )
    def test_budgets_are_validated(self, budgets: dict[str, int], message: str):
        with pytest.raises(ValueError, match=message):
            _toolset(client=FakeClient(), **budgets)
        with pytest.raises(ValueError, match=message):
            AIMLAPISearch(client=FakeClient(), **budgets)  # pyright: ignore[reportArgumentType]


class TestAIMLAPISearch:
    async def test_agent_searches_reads_and_screenshots(self):
        client = FakeClient(
            results=[{'url': 'https://a.dev', 'title': 'A', 'snippet': 'about a'}],
            page={'url': 'https://a.dev', 'title': 'A', 'content': 'body'},
            shot={'screenshot': 'https://media.example/a.png'},
        )

        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart('web_search', {'query': 'a'}),
                        ToolCallPart('get_page', {'url': 'https://a.dev'}),
                        ToolCallPart('screenshot', {'url': 'https://a.dev'}),
                    ]
                )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(FunctionModel(model), capabilities=[AIMLAPISearch(client=client)])
        result = await agent.run('research a')

        returns = [
            part
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        assert [part.tool_name for part in returns] == ['web_search', 'get_page', 'screenshot']
        assert returns[2].metadata == {
            'sources': [{'url': 'https://a.dev', 'title': None}],
            'screenshot_url': 'https://media.example/a.png',
        }

    def test_two_that_differ_under_one_id_raise(self):
        same = AIMLAPISearch[None].combine([AIMLAPISearch(), AIMLAPISearch()])
        assert isinstance(same, AIMLAPISearch)
        with pytest.raises(UserError):
            AIMLAPISearch[None].combine([AIMLAPISearch(), AIMLAPISearch(num_results=3)])

    def test_instructions_and_guidance(self):
        assert 'screenshot' in str(AIMLAPISearch(client=FakeClient()).get_instructions())
        assert AIMLAPISearch(client=FakeClient(), guidance='Mine.').get_instructions() == 'Mine.'
        assert AIMLAPISearch(client=FakeClient(), guidance='').get_instructions() is None

    async def test_web_search_tool_is_a_core_web_search_fallback(self):
        tool = AIMLAPISearch(client=FakeClient()).web_search_tool()
        assert tool.name == 'web_search'
        WebSearch(local=tool)

    async def test_the_default_client_uses_the_environment_key_and_cost_cap(self, monkeypatch: pytest.MonkeyPatch):
        seen = _capture_requests(monkeypatch, lambda _: _run({'results': []}))
        capability = AIMLAPISearch[None](max_cost_usd=0.02)
        result = await capability._requests.web_search('cats')  # pyright: ignore[reportPrivateUsage]
        assert isinstance(result, ToolReturn)
        assert seen[0].headers['authorization'] == f'Bearer {_KEY}'
        assert json.loads(seen[0].content)['max_cost_usd'] == 0.02

    def test_from_spec(self):
        definitions = AgentSpec.model_json_schema_with_capabilities([AIMLAPISearch])['$defs']
        assert {'max_cost_usd', 'full_page_screenshots', 'id'} <= definitions['spec_params_AIMLAPISearch'][
            'properties'
        ].keys()
        capability = AIMLAPISearch[None].from_spec(num_results=3, full_page_screenshots=True, max_cost_usd=0.1)
        assert (capability.num_results, capability.full_page_screenshots, capability.max_cost_usd) == (3, True, 0.1)
        assert capability.client is None
        assert capability.id == 'aimlapi_search'
        assert isinstance(capability.get_toolset(), AIMLAPISearchToolset)
