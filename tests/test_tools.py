import json
from types import SimpleNamespace

import httpx
import pytest
from automatio import AsyncAutomatio
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema

from pipecat_automatio import TOOL_NAMES, AutomatioTools


def tools_with(*answers, **options):
    """Tools whose network is `answers`, and the list of requests they sent."""
    sent = []
    queue = list(answers)

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        status, body = queue.pop(0)
        return httpx.Response(status, json=body)

    client = AsyncAutomatio("test-key", transport=httpx.MockTransport(handle))
    return AutomatioTools(client=client, **options), sent


async def call(function, **arguments):
    results = []

    async def result_callback(result, *, properties=None):
        results.append(result)

    await function(SimpleNamespace(function_name=function.__name__, result_callback=result_callback), **arguments)
    assert len(results) == 1
    return results[0]


async def test_search_hands_over_a_few_short_results():
    page = {"title": "T", "url": "https://a.example", "description": "D"}
    tools, sent = tools_with((200, {"success": True, "data": {"results": [page] * 9}}), country="de", max_results=2)
    assert await call(tools.search_web, query="x") == {
        "results": [{"title": "T", "url": "https://a.example", "preview": "D"}] * 2
    }
    assert json.loads(sent[0].content) == {"query": "x", "country": "de"}
    assert sent[0].headers["authorization"] == "Bearer test-key"


async def test_a_long_page_is_cut_and_says_so():
    data = {"url": "https://a.example", "title": "T", "content": "x" * 50}
    tools, _ = tools_with((200, {"success": True, "data": data}), max_page_chars=10)
    result = await call(tools.read_web_page, url="https://a.example")
    assert result["text"] == "x" * 10
    assert result["cut"] == "The first 10 of 50 characters."


async def test_run_task_returns_the_answer():
    tools, sent = tools_with((202, {"jobId": "j1"}), (200, {"status": "completed", "result": "42"}))
    assert await call(tools.run_task, goal="g") == {"task_id": "j1", "status": "completed", "result": "42"}
    assert json.loads(sent[0].content)["goal"] == "g"


async def test_a_task_longer_than_the_wait_can_be_read_later():
    running = (200, {"status": "running"})
    tools, _ = tools_with((202, {"jobId": "j1"}), running, running, max_task_secs=0)
    assert await call(tools.run_task, goal="g") == {"task_id": "j1", "status": "running", "result": ""}
    assert (await call(tools.get_task, task_id="j1"))["status"] == "running"


async def test_a_refusal_reaches_the_llm_as_an_error():
    tools, _ = tools_with((403, {"error": "This key may not run tasks."}))
    result = await call(tools.run_task, goal="g")
    assert "This key may not run tasks." in result["error"]
    assert "test-key" not in result["error"]


def test_pipecat_reads_every_tool():
    tools, _ = tools_with()
    schemas = ToolsSchema(standard_tools=tools.functions).standard_tools
    assert tuple(schema.name for schema in schemas) == TOOL_NAMES
    for schema in schemas:
        assert schema.description
        assert schema.required == list(schema.properties)
        assert all(prop["description"] for prop in schema.properties.values())


def test_select_refuses_unknown_names():
    tools, _ = tools_with()
    assert [f.__name__ for f in tools.select("get_task")] == ["get_task"]
    with pytest.raises(ValueError, match="screenshot"):
        tools.select("screenshot")
