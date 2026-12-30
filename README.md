# pipecat-automatio

[Automatio](https://automatio.ai) tools for [Pipecat](https://github.com/pipecat-ai/pipecat) voice agents. Your agent can look things up on the web during a call, and hand a longer job to a separate AI agent while the conversation goes on.

| Tool | What it does | How long |
| --- | --- | --- |
| `search_web` | Finds pages: title, address, date and a short preview | seconds |
| `read_web_page` | Reads the main text of one page | seconds |
| `run_task` | A separate Automatio agent searches and reads the web on its own and writes the answer | minutes |
| `get_task` | Reads the state and the result of an earlier task | a moment |

`run_task` is an [asynchronous function call](https://docs.pipecat.ai/pipecat/learn/function-calling) in Pipecat. The caller can keep talking to your agent and interrupt it. The task goes on, and its result reaches the LLM once it is there.

This integration is built and maintained by Automatio, the company behind the API.

## Demo

[A recording of 59 seconds, uncut](https://github.com/automatio-co/pipecat-automatio/blob/main/demo/demo.mp4): the caller starts a task, asks something else while it runs, and then hears the result. [`demo/record_demo.py`](https://github.com/automatio-co/pipecat-automatio/blob/main/demo/record_demo.py) recorded it in a real Pipecat pipeline against the live Automatio API. The caller's two sentences were written beforehand and are spoken by a synthetic voice; everything the agent says and finds is live. The language model was Claude Haiku, and Whisper and Piper did the speech.

## Installation

```bash
pip install pipecat-automatio
```

## Prerequisites

An Automatio API key from [automatio.ai/integrations](https://automatio.ai/integrations). For `run_task`, switch on agent runs for the key. Set it as `AUTOMATIO_API_KEY`, or pass `api_key=`.

## Usage in a Pipecat pipeline

```python
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)

from pipecat_automatio import AutomatioTools

tools = AutomatioTools()
context = LLMContext(tools=tools.functions)  # or tools.select("search_web", "run_task")

user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
    context, user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer())
)

pipeline = Pipeline([transport.input(), stt, user_aggregator, llm, tts, transport.output(), assistant_aggregator])
```

A direct function in `LLMContext` registers itself, so there is nothing else to set up. Every tool answers with a short JSON object. When a call is refused or fails, it answers `{"error": "..."}`, so your agent can say so.

## Options

| Parameter | Default | |
| --- | --- | --- |
| `api_key` | `AUTOMATIO_API_KEY` | Your Automatio API key |
| `country` | none | Two-letter country code for local search results, such as `de` |
| `language` | none | Two-letter language code of the search results, such as `en` |
| `max_results` | `5` | Search results handed to the LLM |
| `max_page_chars` | `4000` | Characters of a page handed to the LLM |
| `max_task_secs` | `600` | Seconds `run_task` waits. A longer task keeps running, and `get_task` reads it later |
| `client` | none | An `automatio.AsyncAutomatio` of your own |

## Run the example

[`examples/voice_agent.py`](https://github.com/automatio-co/pipecat-automatio/blob/main/examples/voice_agent.py) is a complete voice agent for the browser:

```bash
pip install "pipecat-automatio[example]"
export AUTOMATIO_API_KEY=...
export OPENAI_API_KEY=...
python examples/voice_agent.py
```

Open http://localhost:7860/client and ask "What is new in the latest Python release?" Then ask for something longer, such as "Compare the opening hours of the three largest museums in Vienna", and talk about something else until the result comes.

## Good to know

- Each call uses credits of your Automatio account. The prices are at [automatio.ai/pricing](https://automatio.ai/pricing).
- The tools send the search words, the page address or the goal to `https://automatio.ai/api/v1`, and nothing else from the conversation.

## Compatibility

Tested with Pipecat v1.19.0 on Python 3.12. Works with `pipecat-ai>=1.14,<2`.

## Development

```bash
pip install -e . pytest pytest-asyncio ruff
pytest
```

One test runs the tools inside a real Pipecat pipeline: a task keeps running while the conversation goes on.

[Changelog](https://github.com/automatio-co/pipecat-automatio/blob/main/CHANGELOG.md) · [Issues](https://github.com/automatio-co/pipecat-automatio/issues) · support@automatio.ai · MIT license
