"""Automatio tools that a voice agent's LLM calls during a conversation."""

from __future__ import annotations

from collections.abc import Awaitable
from typing import TYPE_CHECKING, Any

from automatio import AsyncAutomatio, AutomatioError, Task
from loguru import logger
from pipecat.adapters.llm.schemas.direct_function import tool_options

# Pipecat reads the type hints of a tool at run time, so this import cannot move under TYPE_CHECKING.
from pipecat.services.llm_service import FunctionCallParams

if TYPE_CHECKING:
    from pipecat.adapters.llm.schemas.direct_function import DirectFunction

TOOL_NAMES = ("search_web", "read_web_page", "run_task", "get_task")


class AutomatioTools:
    """The live web for a voice agent, as Pipecat direct functions.

    Pass :attr:`functions` (or :meth:`select`) to ``LLMContext(tools=...)``.

    ``search_web`` and ``read_web_page`` answer in seconds. ``run_task`` hands a longer job to a separate
    Automatio agent and is an asynchronous tool: the conversation goes on while the task runs, and Pipecat gives
    its result to the LLM once it is there. A refused or failed call answers ``{"error": ...}``, so the voice agent
    can say so.

    Example::

        tools = AutomatioTools()
        context = LLMContext(tools=tools.functions)
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        country: str | None = None,
        language: str | None = None,
        max_results: int = 5,
        max_page_chars: int = 4000,
        max_task_secs: float = 600.0,
        client: AsyncAutomatio | None = None,
    ) -> None:
        """Initialize the tools.

        Args:
            api_key: Automatio API key. Defaults to the ``AUTOMATIO_API_KEY`` environment variable.
            country: Two-letter country code for local search results, such as ``de``.
            language: Two-letter language code of the search results, such as ``en``.
            max_results: Search results handed to the LLM.
            max_page_chars: Characters of a page handed to the LLM.
            max_task_secs: Seconds ``run_task`` waits for its result. A longer task keeps running at Automatio, and
                ``get_task`` reads it later.
            client: A client of your own, instead of one made from ``api_key``.
        """
        self._client = client or AsyncAutomatio(api_key)
        self._country = country
        self._language = language
        self._max_results = max_results
        self._max_page_chars = max_page_chars
        self._max_task_secs = max_task_secs

    @property
    def functions(self) -> list[DirectFunction]:
        """All tools, for ``LLMContext(tools=...)``."""
        return self.select(*TOOL_NAMES)

    def select(self, *names: str) -> list[DirectFunction]:
        """Some of the tools, by name.

        Args:
            *names: Names from ``search_web``, ``read_web_page``, ``run_task`` and ``get_task``.

        Returns:
            The chosen tools as direct functions.
        """
        unknown = [name for name in names if name not in TOOL_NAMES]
        if unknown:
            raise ValueError(f"Unknown Automatio tools: {', '.join(unknown)} (choose from {', '.join(TOOL_NAMES)})")
        return [getattr(self, name) for name in names]

    async def search_web(self, params: FunctionCallParams, query: str) -> None:
        """Search the web. Returns the title, address, date and a short preview of the best pages.

        Args:
            query: The search words.
        """
        await self._answer(params, self._search(query))

    async def read_web_page(self, params: FunctionCallParams, url: str) -> None:
        """Read the main text of one web page, for example one that a search found.

        Args:
            url: The full address of the page, starting with https://.
        """
        await self._answer(params, self._read(url))

    @tool_options(cancel_on_interruption=False)
    async def run_task(self, params: FunctionCallParams, goal: str) -> None:
        """Hand a longer job to a separate agent that searches and reads the web on its own and writes the answer.

        It takes minutes. The conversation goes on meanwhile, and the result comes in later.

        Args:
            goal: What the agent finds out or writes, with everything it needs to know, because it does not hear
                this conversation.
        """
        await self._answer(params, self._run(goal))

    async def get_task(self, params: FunctionCallParams, task_id: str) -> None:
        """Read the state of an earlier task and, once it has ended, its result.

        Args:
            task_id: The ID that run_task returned.
        """
        await self._answer(params, self._get(task_id))

    async def _answer(self, params: FunctionCallParams, work: Awaitable[dict[str, Any]]) -> None:
        try:
            result = await work
        except AutomatioError as error:
            logger.warning(f"Automatio tool {params.function_name} failed: {error}")
            result = {"error": str(error)}
        await params.result_callback(result)

    async def _search(self, query: str) -> dict[str, Any]:
        found = await self._client.search(query, country=self._country, language=self._language)
        pages = [
            {"title": page.title, "url": page.url, "date": page.date, "preview": page.description}
            for page in found[: self._max_results]
        ]
        return {"results": [{key: value for key, value in page.items() if value} for page in pages]}

    async def _read(self, url: str) -> dict[str, Any]:
        page = await self._client.read_page(url)
        answer: dict[str, Any] = {"url": url, "title": page.title or "", "text": page.content[: self._max_page_chars]}
        if len(page.content) > self._max_page_chars:
            answer["cut"] = f"The first {self._max_page_chars} of {len(page.content)} characters."
        return answer

    async def _run(self, goal: str) -> dict[str, Any]:
        return _task(await self._client.run_task(goal, max_wait=self._max_task_secs))

    async def _get(self, task_id: str) -> dict[str, Any]:
        return _task(await self._client.get_task(task_id))


def _task(task: Task) -> dict[str, Any]:
    return {"task_id": task.id, "status": task.status, "result": task.result or ""}
