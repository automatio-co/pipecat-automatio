"""A voice agent that searches the web and hands longer jobs to an Automatio agent.

pip install "pipecat-automatio[example]"
export AUTOMATIO_API_KEY=... OPENAI_API_KEY=...
python examples/voice_agent.py    # then open http://localhost:7860/client
"""

import os

from dotenv import load_dotenv
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.stt import OpenAIRealtimeSTTService
from pipecat.services.openai.tts import OpenAIRealtimeTTSService
from pipecat.workers.runner import WorkerRunner

from pipecat_automatio import AutomatioTools

load_dotenv(override=True)

INSTRUCTIONS = (
    "You are a helpful assistant in a voice conversation. Your answers are spoken aloud, so keep them short and "
    "without lists or symbols. For a current fact, search the web. For a job that needs several sources, a comparison "
    "or a written result, start a task, say that you are on it, and keep talking with the user until the result comes."
)


async def bot(runner_args: RunnerArguments):
    transport = await create_transport(runner_args)
    key = os.environ["OPENAI_API_KEY"]
    stt = OpenAIRealtimeSTTService(api_key=key)
    llm = OpenAILLMService(api_key=key, settings=OpenAILLMService.Settings(system_instruction=INSTRUCTIONS))
    tts = OpenAIRealtimeTTSService(api_key=key)

    context = LLMContext(tools=AutomatioTools().functions)
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context, user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer())
    )
    worker = PipelineWorker(
        Pipeline(
            [transport.input(), stt, user_aggregator, llm, tts, transport.output(), assistant_aggregator],
        )
    )
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        context.add_message({"role": "developer", "content": "Greet the user in one short sentence."})
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await runner.cancel()

    await runner.run()


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
