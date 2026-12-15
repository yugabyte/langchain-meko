"""MekoToolkit: Meko's search and save tools as LangChain tools, bound to one
datapack and agent so the model never chooses (or invents) those IDs."""
from __future__ import annotations

import hashlib
import uuid
from typing import Any, Awaitable, Callable

from langchain_core.tools import BaseTool, BaseToolkit, StructuredTool
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from .client import DEFAULT_URL, MekoClient, MekoError, run_sync, texts
from .report import ContextReport, build_report

Caller = Callable[[str, dict[str, Any]], Awaitable[Any]]


def _normalise(text: str) -> str:
    return " ".join(text.lower().split()).rstrip(". ")


def _as_text(items: list[str], empty: str) -> str:
    return "\n".join(f"- {t}" for t in items) if items else empty


class _Query(BaseModel):
    query: str = Field(description="What to look for, in plain words.")


class _Memory(BaseModel):
    text: str = Field(description="One short, self-contained fact worth keeping, e.g. 'Ana deploys with Helm'.")


def current_thread_id() -> str | None:
    """The LangChain thread this call runs in, if any (from `config["configurable"]`)."""
    try:
        from langgraph.config import get_config

        return (get_config().get("configurable") or {}).get("thread_id")
    except Exception:  # noqa: BLE001 - outside a graph run there is no config
        return None


class MekoScope:
    """The datapack and agent every call is made for, the Meko conversation each
    call belongs to, and the call itself.

    Meko files every call under a conversation, so the scope opens one per LangChain
    thread (`thread_id`), on first use, and reuses it. Without a thread, one
    conversation serves this scope's whole lifetime."""

    def __init__(self, call: Caller, datapack_id: str, agent_id: str) -> None:
        if not datapack_id:
            raise ValueError("datapack_id is required: copy it from https://cloud.mekodata.ai")
        if not agent_id:
            raise ValueError("agent_id is required: it records which agent wrote each memory and conversation")
        self.call = call
        self.datapack_id = datapack_id
        self.agent_id = agent_id
        self._default_session = f"{agent_id}:{uuid.uuid4().hex}"
        self._conversations: dict[str, str] = {}

    def args(self, conversation_id: str | None = None, **extra: Any) -> dict[str, Any]:
        out: dict[str, Any] = {"datapack_id": self.datapack_id, "agent_id": self.agent_id}
        if conversation_id:
            out["conversation_id"] = conversation_id
        out.update(extra)
        return out

    async def conversation_id(self) -> str:
        """This thread's Meko conversation, opened on first use. The session ID is
        derived from the thread, so a retry or a new process finds the same one."""
        thread = current_thread_id()
        session = f"{self.agent_id}:{thread}" if thread else self._default_session
        if session not in self._conversations:
            created = await self.call("conversation_create", self.args(
                title=f"{self.agent_id} · {thread or 'session'}", session_id=session,
            ))
            conv_id = None
            if isinstance(created, dict):
                conv_id = created.get("id") or created.get("conversation_id")
            if not conv_id:
                raise MekoError(f"Meko conversation_create returned no id: {created!r}")
            self._conversations[session] = str(conv_id)
        return self._conversations[session]

    async def search(self, tool: str, query: str, limit: int = 5) -> list[str]:
        found = await self.call(tool, self.args(await self.conversation_id(), query=query))
        return texts(found)[: max(limit, 0)]

    async def recall(self, query: str, limit: int = 5) -> tuple[list[str], ContextReport]:
        """context_search, with a report of what it returned and how well it matched."""
        found = await self.call("context_search", self.args(await self.conversation_id(), query=query))
        return texts(found)[: max(limit, 0)], build_report(query, found)

    async def remember(self, text: str) -> bool:
        """Save a memory, unless an equal one is already there (Meko doesn't merge
        near-duplicates). Returns whether it was saved."""
        wanted = _normalise(text)
        known = await self.search("memory_search", text, limit=20)
        if any(_normalise(t) == wanted for t in known):
            return False
        await self.call("memory_add", self.args(await self.conversation_id(), text=text))
        return True

    async def add_turn(self, question: str, answer: str, key: str) -> None:
        """Record one exchange. The seed is fixed by the exchange, so a retry
        doesn't store it twice."""
        conv = await self.conversation_id()
        seed = hashlib.sha256(f"{conv}\n{key}\n{answer}".encode()).hexdigest()[:32]
        await self.call("conversation_add_message", self.args(conv, input=question, output=answer, seed=seed))


def build_tools(scope: MekoScope, limit: int = 5) -> list[BaseTool]:
    async def context_search(query: str) -> str:
        return _as_text(await scope.search("context_search", query, limit), "Meko found nothing relevant.")

    async def memory_search(query: str) -> str:
        return _as_text(await scope.search("memory_search", query, limit), "Meko has no matching memories.")

    async def knowledgebase_search(query: str) -> str:
        return _as_text(await scope.search("knowledgebase_search", query, limit), "No matching documents.")

    async def save_memory(text: str) -> str:
        saved = await scope.remember(text)
        return "Saved to Meko." if saved else "Meko already had this; not saved again."

    def tool(fn: Callable[..., Awaitable[str]], name: str, schema: type[BaseModel], description: str) -> BaseTool:
        def sync(**kwargs: Any) -> str:
            return run_sync(fn(**kwargs))

        return StructuredTool.from_function(
            func=sync, coroutine=fn, name=name, description=description, args_schema=schema,
        )

    return [
        tool(context_search, "meko_context_search", _Query,
             "Search Meko for anything relevant: saved memories, past conversations and documents. "
             "Use it before answering when earlier sessions may have covered the topic."),
        tool(memory_search, "meko_memory_search", _Query,
             "Search only the short facts saved in Meko, such as a user's preferences or setup."),
        tool(knowledgebase_search, "meko_knowledgebase_search", _Query,
             "Search only the documents uploaded to Meko's knowledge base."),
        tool(save_memory, "meko_save_memory", _Memory,
             "Save one durable fact to Meko so future sessions know it. Save facts, not whole conversations."),
    ]


class MekoToolkit(BaseToolkit):
    """Meko's tools for a LangChain agent: search context, memories or documents,
    and save a memory. Every call uses this toolkit's datapack and agent ID.

    Only these four tools are exposed. Meko's MCP server has more, including ones
    that delete data, which an agent should not be handed.

    ```python
    from langchain_meko import MekoToolkit

    tools = MekoToolkit(datapack_id="<datapack id>", agent_id="support-agent").get_tools()
    ```
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    datapack_id: str
    agent_id: str
    api_key: str | None = Field(default=None, repr=False, exclude=True)
    url: str = DEFAULT_URL
    limit: int = 5
    _scope: MekoScope = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        client = MekoClient(self.api_key, self.url)
        self._scope = MekoScope(client.call, self.datapack_id, self.agent_id)

    @property
    def scope(self) -> MekoScope:
        return self._scope

    def get_tools(self) -> list[BaseTool]:
        return build_tools(self._scope, self.limit)
