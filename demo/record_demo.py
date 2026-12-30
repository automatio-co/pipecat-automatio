"""Records a real conversation with a voice agent that uses pipecat-automatio.

A scripted caller speaks into a real Pipecat pipeline in real time. Speech recognition (Whisper), the language model
(any OpenAI-compatible server) and the voice (Piper) run on this computer, and the task runs at Automatio.

pip install "pipecat-ai[piper,whisper]" pipecat-automatio
AUTOMATIO_API_KEY=... LLM_URL=http://127.0.0.1:8089/v1 python demo/record_demo.py out/
"""

import asyncio
import json
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    LLMRunFrame,
    StartFrame,
    TranscriptionFrame,
    TTSTextFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.piper.tts import PiperTTSService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.workers.runner import WorkerRunner
from piper_tts import PiperVoice

from pipecat_automatio import AutomatioTools

IN_RATE, OUT_RATE = 16000, 22050
CALLER = [
    "Please start a task to find the opening hours of the Louvre museum in Paris.",
    "And while that is running, what is fifteen percent of eighty?",
]
INSTRUCTIONS = (
    "You are a friendly voice assistant. Your answers are spoken aloud: one or two short sentences, no lists, no "
    "symbols. When the user asks for a task, call run_task once and say that you are on it. The task runs in the "
    "background, so answer other questions from your own knowledge meanwhile. When its result arrives, tell the user "
    "the result in two short sentences."
)
VOICES = Path(os.environ.get("VOICES", "voices"))


class Recorder(BaseObserver):
    """Notes who spoke when, and what the tools did."""

    def __init__(self):
        super().__init__()
        self.zero = time.monotonic()
        self.events = []
        self.seen = set()
        self.quiet = asyncio.Event()
        self.result = asyncio.Event()
        self.bot_text = ""

    def note(self, kind, text=""):
        self.events.append({"at": round(time.monotonic() - self.zero, 2), "kind": kind, "text": text})
        print(self.events[-1], flush=True)

    async def on_push_frame(self, data: FramePushed):
        frame = data.frame
        if frame.id in self.seen:
            return
        self.seen.add(frame.id)
        if getattr(frame, "broadcast_sibling_id", None):
            self.seen.add(frame.broadcast_sibling_id)
        if isinstance(frame, BotStartedSpeakingFrame):
            self.quiet.clear()
            self.note("bot_start")
        elif isinstance(frame, TTSTextFrame):
            self.bot_text += frame.text + " "
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self.note("bot_stop", self.bot_text.strip())
            self.bot_text = ""
            self.quiet.set()
        elif isinstance(frame, TranscriptionFrame):
            self.note("heard", frame.text)
        elif isinstance(frame, FunctionCallInProgressFrame):
            self.note("tool_start", f"{frame.function_name}({json.dumps(dict(frame.arguments))})")
        elif isinstance(frame, FunctionCallResultFrame):
            self.note("tool_result", json.dumps(frame.result))
            self.result.set()


class Microphone(BaseInputTransport):
    """Plays the caller into the pipeline in real time, silence in between."""

    def __init__(self, recorder):
        super().__init__(TransportParams(audio_in_enabled=True, audio_in_sample_rate=IN_RATE))
        self.recorder, self.speech, self.log = recorder, b"", bytearray()

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)
        self.stream = self.create_task(self._stream())

    async def cleanup(self):
        await self.cancel_task(self.stream)
        await super().cleanup()

    async def _stream(self):
        size, tick = IN_RATE // 50 * 2, time.monotonic()
        self.log += bytes(int((tick - self.recorder.zero) * IN_RATE) * 2)
        while True:
            part, self.speech = self.speech[:size].ljust(size, b"\0"), self.speech[size:]
            self.log += part
            await self.push_audio_frame(InputAudioRawFrame(audio=part, sample_rate=IN_RATE, num_channels=1))
            tick += 0.02
            await asyncio.sleep(max(0, tick - time.monotonic()))


class Speaker(BaseOutputTransport):
    """Writes the agent's voice at the moment it is heard."""

    def __init__(self, recorder):
        super().__init__(TransportParams(audio_out_enabled=True, audio_out_sample_rate=OUT_RATE))
        self.recorder, self.log, self.due = recorder, bytearray(), 0.0

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame) -> bool:
        now = time.monotonic()
        self.due = max(self.due, now)
        at = int((self.due - self.recorder.zero) * OUT_RATE) * 2
        self.log += bytes(max(0, at - len(self.log)))
        self.log += frame.audio
        self.due += len(frame.audio) / 2 / OUT_RATE
        await asyncio.sleep(max(0, self.due - now - 0.04))
        return True


def say(voice, text):
    audio = b"".join(chunk.audio_int16_bytes for chunk in voice.synthesize(text))
    samples = np.frombuffer(audio, np.int16)
    count = int(len(samples) * IN_RATE / voice.config.sample_rate)
    return np.interp(np.linspace(0, len(samples) - 1, count), np.arange(len(samples)), samples).astype(np.int16)


async def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    recorder = Recorder()
    stt = WhisperSTTService(device="cpu", settings=WhisperSTTService.Settings(model="tiny.en"))
    tts = PiperTTSService(download_dir=VOICES, settings=PiperTTSService.Settings(voice="en_US-ryan-high"))
    llm = OpenAILLMService(
        api_key="local",
        base_url=os.environ["LLM_URL"],
        settings=OpenAILLMService.Settings(model="local", system_instruction=INSTRUCTIONS, temperature=0.2),
    )
    from piper_tts.download_voices import download_voice

    if not (VOICES / "en_US-amy-medium.onnx").exists():
        download_voice("en_US-amy-medium", VOICES)
    caller = [say(PiperVoice.load(VOICES / "en_US-amy-medium.onnx"), line).tobytes() for line in CALLER]

    context = LLMContext(tools=AutomatioTools().select("run_task"))
    pair = LLMContextAggregatorPair(context, user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()))
    recorder.zero = time.monotonic()
    microphone, speaker = Microphone(recorder), Speaker(recorder)
    worker = PipelineWorker(
        Pipeline([microphone, stt, pair.user(), llm, tts, speaker, pair.assistant()]), observers=[recorder]
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    async def bot_done():
        """Waits until the agent has spoken and stayed quiet for a second."""
        recorder.quiet.clear()
        while True:
            await recorder.quiet.wait()
            await asyncio.sleep(1)
            if recorder.quiet.is_set():
                return

    async def talk():
        context.add_message({"role": "user", "content": "Greet me with: Hi, how can I help?"})
        await worker.queue_frame(LLMRunFrame())
        await bot_done()
        for line, audio in zip(CALLER, caller, strict=True):
            recorder.note("caller_start", line)
            microphone.speech += audio
            await asyncio.sleep(len(audio) / 2 / IN_RATE)
            recorder.note("caller_stop")
            await bot_done()
        await recorder.result.wait()
        await bot_done()
        await worker.queue_frame(EndFrame())

    try:
        await asyncio.wait_for(asyncio.gather(runner.run(), talk()), 300)
    finally:
        for name, log, rate in (("caller", microphone.log, IN_RATE), ("agent", speaker.log, OUT_RATE)):
            with wave.open(str(out / f"{name}.wav"), "wb") as file:
                file.setnchannels(1), file.setsampwidth(2), file.setframerate(rate)
                file.writeframes(bytes(log))
        (out / "events.json").write_text(json.dumps(recorder.events, indent=1))


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
