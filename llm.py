"""The chat model the demo uses: OpenAI or Anthropic, whichever key is set.
Set MEKO_DEMO_MODEL to use any other model LangChain's init_chat_model accepts."""
from __future__ import annotations

import os
import sys

OPENAI_MODEL = "openai:gpt-5.4-mini"
ANTHROPIC_MODEL = "anthropic:claude-haiku-5-5"


def pick_model() -> str:
    if os.environ.get("MEKO_DEMO_MODEL"):
        return os.environ["MEKO_DEMO_MODEL"]
    if os.environ.get("OPENAI_API_KEY"):
        return OPENAI_MODEL
    if os.environ.get("ANTHROPIC_API_KEY"):
        return ANTHROPIC_MODEL
    sys.exit("Set OPENAI_API_KEY or ANTHROPIC_API_KEY (or MEKO_DEMO_MODEL) for the agent's LLM.")
