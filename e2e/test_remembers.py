"""Release test: what one agent is taught, another agent knows, against a real Meko.

Session 1 teaches `docs-assistant` a fact, in its own process. Session 2 is a
different agent (`oncall-bot`), a new process and a new thread with no chat history,
and must answer with that fact. Meko stores
memories asynchronously, so between the two the test waits (bounded) until the fact
is searchable.

Needs MEKO_API_KEY, MEKO_DATAPACK_ID and an LLM key (OPENAI_API_KEY or
ANTHROPIC_API_KEY); MEKO_URL selects a local Meko. Skipped when they're missing.

    python -m pytest e2e -q
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NEEDED = ("MEKO_API_KEY", "MEKO_DATAPACK_ID")
pytestmark = pytest.mark.skipif(
    any(not os.environ.get(k) for k in NEEDED)
    or not (os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")),
    reason="needs MEKO_API_KEY, MEKO_DATAPACK_ID and an LLM key",
)


def ask(agent: str, thread: str, message: str) -> str:
    done = subprocess.run(
        [sys.executable, "assistant.py", "--agent", agent, "--thread", thread, message],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout


def searchable(word: str, timeout_s: int = 180) -> bool:
    from langchain_meko import DEFAULT_URL, MekoClient
    from langchain_meko.toolkit import MekoScope

    scope = MekoScope(
        MekoClient(url=os.environ.get("MEKO_URL", DEFAULT_URL)).call,
        os.environ["MEKO_DATAPACK_ID"], "e2e-check",
    )
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        found = asyncio.run(scope.search("context_search", f"{word} deployment tool", limit=10))
        if any(word.lower() in t.lower() for t in found):
            return True
        time.sleep(10)
    return False


def test_another_agent_knows_what_one_was_taught() -> None:
    run = uuid.uuid4().hex[:8]
    # A tool name made up for this run, so the only way to know it is from session 1.
    tool = f"Deployr{run}"

    ask("docs-assistant", f"e2e-{run}-1",
        f"FYI for the Acme Payments API: service {run} is deployed with a tool called {tool}. Please remember it.")
    assert searchable(tool), f"{tool} never became searchable in Meko"

    answer = ask("oncall-bot", f"e2e-{run}-2", f"Which tool deploys service {run}?")
    assert tool.lower() in answer.lower(), answer
