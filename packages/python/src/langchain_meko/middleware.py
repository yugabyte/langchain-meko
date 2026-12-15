"""MekoMiddleware: Meko as a LangChain agent's memory, in one line.

Before the agent runs, it searches Meko with the user's message and gives the model
what it found. After the agent answers, it records the exchange in a Meko
conversation, from which Meko extracts memories on its own. Both happen in code, so
the agent remembers even when the model never calls a tool. It also adds the
MekoToolkit tools, so the model can search or save more when it decides to."""
from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from typing_extensions import NotRequired

from .client import DEFAULT_URL, MekoClient, MekoDatapackNotFound, MekoUnauthorized, run_sync
from .report import ContextReport
from .toolkit import MekoScope, build_tools

log = logging.getLogger("langchain_meko")

CONTEXT_HEADER = "Context from Meko (from earlier sessions; use it if relevant):"


class MekoState(AgentState):
    meko_context: NotRequired[list[str]]
    # What this run's recall returned and how well it matched: ContextReport.as_dict().
    meko_report: NotRequired[dict[str, Any]]


def _text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if isinstance(p, dict))


def _last(messages: list[BaseMessage], kind: type) -> BaseMessage | None:
    return next((m for m in reversed(messages) if isinstance(m, kind)), None)


class MekoMiddleware(AgentMiddleware[MekoState]):
    """Give a LangChain agent Meko as its memory.

    ```python
    from langchain.agents import create_agent
    from langchain_meko import MekoMiddleware

    agent = create_agent(
        "openai:gpt-5.4-mini",
        middleware=[MekoMiddleware(datapack_id="<datapack id>", agent_id="support-agent")],
    )
    ```

    Args:
        datapack_id: The Meko datapack to read and write.
        agent_id: Recorded on every memory and conversation, to show which agent wrote it.
        api_key: Defaults to the MEKO_API_KEY environment variable.
        url: Meko's MCP URL. Defaults to Meko Cloud; for a local Meko, use the URL
            `meko token` prints.
        recall: Search Meko before each run and give the model what it finds.
        record: Record each exchange in a Meko conversation, one per thread.
        include_tools: Also give the model the MekoToolkit tools.
        limit: How many results to pass on from each search.
        on_recall: Called with the ContextReport of each recall: what Meko returned,
            the tokens it sent against what the matching sources hold, and the match
            quality. The same report is in the run's state as `meko_report`.
    """

    state_schema = MekoState

    def __init__(
        self,
        datapack_id: str,
        agent_id: str,
        *,
        api_key: str | None = None,
        url: str = DEFAULT_URL,
        recall: bool = True,
        record: bool = True,
        include_tools: bool = True,
        limit: int = 5,
        on_recall: Callable[[ContextReport], None] | None = None,
        call: Callable[[str, dict[str, Any]], Awaitable[Any]] | None = None,
    ) -> None:
        super().__init__()
        self.scope = MekoScope(call or MekoClient(api_key, url).call, datapack_id, agent_id)
        self.recall = recall
        self.record = record
        self.limit = limit
        self.on_recall = on_recall
        self.tools = build_tools(self.scope, limit) if include_tools else []

    @property
    def name(self) -> str:
        return "MekoMiddleware"

    async def _guard(self, what: str, coro: Awaitable[Any]) -> Any:
        """Run a Meko call. A bad key or datapack is a setup error and is raised;
        anything else is logged and skipped, so a Meko outage never stops the agent."""
        try:
            return await coro
        except (MekoUnauthorized, MekoDatapackNotFound):
            raise
        except Exception as err:  # noqa: BLE001
            log.warning("Meko %s failed, continuing without it: %s", what, err)
            return None

    # The async hooks do the work; the sync ones (agent.invoke) run the same code.

    async def abefore_agent(self, state: MekoState, runtime: Any) -> dict[str, Any] | None:
        if not self.recall:
            return None
        question = _last(state["messages"], HumanMessage)
        if question is None or not _text(question).strip():
            return {"meko_context": []}
        got = await self._guard("recall", self.scope.recall(_text(question), self.limit))
        if got is None:
            return {"meko_context": []}
        found, report = got
        log.info("Meko recall: %s", report.summary())
        if self.on_recall is not None:
            self.on_recall(report)
        return {"meko_context": found, "meko_report": report.as_dict()}

    def before_agent(self, state: MekoState, runtime: Any) -> dict[str, Any] | None:
        return run_sync(self.abefore_agent(state, runtime))

    @staticmethod
    def _with_context(request: ModelRequest) -> ModelRequest:
        """The request with what Meko found added to its system prompt."""
        found = (request.state or {}).get("meko_context") or []
        if not found:
            return request
        block = CONTEXT_HEADER + "\n" + "\n".join(f"- {t}" for t in found)
        current = request.system_message
        base = _text(current) if current is not None else ""
        merged = SystemMessage(content=f"{base}\n\n{block}" if base else block)
        return request.override(system_message=merged)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(self._with_context(request))

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return handler(self._with_context(request))

    async def aafter_agent(self, state: MekoState, runtime: Any) -> dict[str, Any] | None:
        if not self.record:
            return None
        messages = state["messages"]
        question, answer = _last(messages, HumanMessage), _last(messages, AIMessage)
        if question is None or answer is None or not _text(answer).strip():
            return None

        q, a = _text(question), _text(answer)
        await self._guard("record", self.scope.add_turn(q, a, key=question.id or q))
        return None

    def after_agent(self, state: MekoState, runtime: Any) -> dict[str, Any] | None:
        return run_sync(self.aafter_agent(state, runtime))
