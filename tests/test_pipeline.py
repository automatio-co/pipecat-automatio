"""Runs the tools inside a real Pipecat pipeline. Only the two servers behind it are replaced."""

import asyncio
import json

import httpx
from aiohttp import web
from automatio import AsyncAutomatio
from pipecat.frames.frames import EndFrame, LLMMessagesAppendFrame, LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.workers.runner import WorkerRunner

from pipecat_automatio import AutomatioTools


def chunk(delta, finish=None):
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices": [choice]}


async def test_the_talk_goes_on_while_a_task_runs():
    seen = []  # the messages of every request to the LLM
    started = asyncio.Event()
    answered_meanwhile = asyncio.Event()
    finished = asyncio.Event()

    async def completions(request):
        body = await request.json()
        seen.append(body)
        response = web.StreamResponse(headers={"content-type": "text/event-stream"})
        await response.prepare(request)
        if len(seen) == 1:
            function = {"name": "run_task", "arguments": json.dumps({"goal": "Find X"})}
            call = {"index": 0, "id": "call_1", "type": "function", "function": function}
            parts = [chunk({"role": "assistant", "tool_calls": [call]}), chunk({}, "tool_calls")]
        else:
            parts = [chunk({"role": "assistant", "content": "ok"}), chunk({}, "stop")]
        for part in parts:
            await response.write(f"data: {json.dumps(part)}\n\n".encode())
        await response.write(b"data: [DONE]\n\n")
        if len(seen) == 2:
            answered_meanwhile.set()
        if "X is 4" in json.dumps(body["messages"]):
            finished.set()
        return response

    async def automatio(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            started.set()
            return httpx.Response(202, json={"jobId": "j1"})
        # The task ends only after the LLM has answered something else, so a blocking tool would never finish.
        await answered_meanwhile.wait()
        return httpx.Response(200, json={"status": "completed", "result": "X is 4"})

    app = web.Application()
    app.router.add_post("/v1/chat/completions", completions)
    server = web.AppRunner(app)
    await server.setup()
    site = web.TCPSite(server, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        tools = AutomatioTools(client=AsyncAutomatio("test-key", transport=httpx.MockTransport(automatio)))
        context = LLMContext([{"role": "user", "content": "Find X"}], tools=tools.functions)
        pair = LLMContextAggregatorPair(context)
        llm = OpenAILLMService(api_key="fake", base_url=f"http://127.0.0.1:{port}/v1")
        worker = PipelineWorker(Pipeline([pair.user(), llm, pair.assistant()]))
        await worker.queue_frame(LLMRunFrame())

        async def talk():
            await started.wait()
            meanwhile = {"role": "user", "content": "How are you?"}
            await worker.queue_frame(LLMMessagesAppendFrame([meanwhile], run_llm=True))
            await finished.wait()
            await worker.queue_frame(EndFrame())

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await asyncio.wait_for(asyncio.gather(runner.run(), talk()), 30)
    finally:
        await server.cleanup()

    assert [tool["function"]["name"] for tool in seen[0]["tools"]][:4] == [
        "search_web",
        "read_web_page",
        "run_task",
        "get_task",
    ]
    assert len(seen) == 3
