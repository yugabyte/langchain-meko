"""The Meko MCP client the tools and middleware use: one call per tool, and errors
that say what to do about them."""
from __future__ import annotations

import json
import os
from typing import Any

DEFAULT_URL = "https://mcp.mekodata.ai/mcp"
SIGNUP_URL = "https://cloud.mekodata.ai"

MISSING_KEY = (
    "MEKO_API_KEY is not set. Create a free account at https://cloud.mekodata.ai, "
    "then generate a key under Settings → API Keys."
)
REJECTED_KEY = (
    "Meko rejected the API key. Generate a new one at https://cloud.mekodata.ai "
    "(Settings → API Keys)."
)


class MekoError(Exception):
    """A Meko call failed."""


class MekoUnauthorized(MekoError):
    """Meko rejected the API key. Retrying won't help."""


class MekoDatapackNotFound(MekoError):
    """The datapack doesn't exist for this API key. Retrying won't help."""


def resolve_api_key(api_key: str | None, url: str) -> str:
    """The key to send: the argument, else MEKO_API_KEY.

    Meko Cloud always needs one. A local Meko (any other URL) may run without auth,
    so there an empty key is allowed and no Authorization header is sent."""
    key = api_key if api_key is not None else os.environ.get("MEKO_API_KEY", "")
    if not key and url == DEFAULT_URL:
        raise ValueError(MISSING_KEY)
    return key


def _status_of(err: BaseException) -> int | None:
    """The HTTP status somewhere in an exception or exception group, if any."""
    response = getattr(err, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return status
    for sub in getattr(err, "exceptions", ()) or ():
        found = _status_of(sub)
        if found is not None:
            return found
    cause = err.__cause__ or err.__context__
    return _status_of(cause) if cause is not None else None


def _tool_error(tool: str, text: str, datapack_id: str) -> MekoError:
    lowered = text.lower()
    if "datapack" in lowered and ("not found" in lowered or "does not exist" in lowered):
        return MekoDatapackNotFound(
            f"Datapack {datapack_id} was not found for this API key. Create one, or "
            f"copy its ID, at {SIGNUP_URL}. (Meko {tool}: {text})"
        )
    return MekoError(f"Meko {tool} failed: {text}")


def _looks_like_rejection(tool: str, text: str) -> bool:
    return text.lstrip().startswith(("1 validation error for call[", f"validation errors for call[{tool}]")) or (
        "validation error" in text[:80] and f"call[{tool}]" in text[:120]
    )


class MekoClient:
    """Calls Meko's MCP tools over streamable HTTP. The key stays inside this
    object: it is never logged and never put in a tool's arguments or output."""

    def __init__(self, api_key: str | None = None, url: str = DEFAULT_URL) -> None:
        self._url = url
        self._key = resolve_api_key(api_key, url)

    def __repr__(self) -> str:  # never show the key
        return f"MekoClient(url={self._url!r})"

    async def call(self, tool: str, args: dict[str, Any]) -> Any:
        from mcp import ClientSession
        from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

        headers = {"Authorization": f"Bearer {self._key}"} if self._key else None
        http = create_mcp_http_client(headers=headers)
        # The MCP client turns an HTTP 401 into a generic JSON-RPC error and drops
        # the status, so note it here to tell a rejected key from a transient failure.
        refused: list[int] = []

        async def note_refusal(response: Any) -> None:
            if response.status_code in (401, 403):
                refused.append(response.status_code)

        hooks = dict(http.event_hooks)
        hooks["response"] = [*hooks.get("response", []), note_refusal]
        http.event_hooks = hooks
        try:
            async with http, streamable_http_client(self._url, http_client=http) as streams:
                read, write = streams[0], streams[1]
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    result = await session.call_tool(tool, args)
        except Exception as err:  # noqa: BLE001 - mapped to an actionable error
            if refused or _status_of(err) in (401, 403):
                raise MekoUnauthorized(REJECTED_KEY) from err
            raise
        text = "".join(getattr(c, "text", "") for c in getattr(result, "content", []) or [])
        # Meko Cloud returns an argument it rejects as plain text, not as an error
        # result, so catch that too rather than read it as an empty answer.
        if getattr(result, "isError", False) or _looks_like_rejection(tool, text):
            raise _tool_error(tool, text, str(args.get("datapack_id", "")))
        try:
            return json.loads(text)
        except ValueError:
            return text


def run_sync(coro: Any) -> Any:
    """Run a coroutine from sync code: `agent.invoke` and a tool's sync `invoke`.

    Each Meko call opens its own HTTP client, so a fresh event loop is safe. If one
    is already running in this thread, the coroutine runs on its own loop in a
    worker thread instead, since a running loop can't be re-entered."""
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import contextvars
    from concurrent.futures import ThreadPoolExecutor

    # Carry the context over, so the run's config (its thread_id) is still visible.
    ctx = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(ctx.run, asyncio.run, coro).result()


# Where Meko puts readable text: memories, documents (chunk_text) and conversations.
TEXT_KEYS = ("memory", "chunk_text", "text", "content")


def texts(found: Any) -> list[str]:
    """The readable text in a Meko answer, whatever its shape, in order and
    without duplicates (context_search can return one text from several places)."""
    out: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k in TEXT_KEYS and isinstance(v, str):
                    out.append(v)
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(found)
    return list(dict.fromkeys(t for t in out if t.strip()))
