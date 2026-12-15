"""A fake Meko that records every call, so tests check exactly what is sent."""
from __future__ import annotations

from typing import Any

import pytest


class FakeMeko:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.memories: list[str] = []
        self.context: list[str] = []
        self.fail: dict[str, Exception] = {}

    async def __call__(self, tool: str, args: dict[str, Any]) -> Any:
        self.calls.append((tool, args))
        if tool in self.fail:
            raise self.fail[tool]
        if tool == "conversation_create":
            return {"id": f"conv-{args['session_id']}"}
        if tool == "memory_add":
            self.memories.append(args["text"])
            return {"results": [{"memory": args["text"]}]}
        if tool == "memory_search":
            return {"results": [{"memory": m} for m in self.memories]}
        if tool == "context_search":  # Meko Cloud's reply shape
            return {
                "results": {
                    "knowledge_base": [],
                    "memory": [{"memory": t} for t in self.context],
                    "conversation": {"hits": [], "thread": []},
                },
                "token_savings": {"total_tokens": 10000, "tokens_saved": 10000 - 200 * len(self.context)},
                "match_quality": "high" if self.context else "low",
                "agent_hint": "",
            }
        if tool == "knowledgebase_search":
            return {"results": [{"text": "doc chunk"}]}
        return {}

    def named(self, tool: str) -> list[dict[str, Any]]:
        return [a for t, a in self.calls if t == tool]


@pytest.fixture
def meko() -> FakeMeko:
    return FakeMeko()
