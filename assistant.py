"""A docs assistant for the (fictional) Acme Payments API, with Meko as its memory.

It answers from the runbook in Meko's knowledge base, and from what engineers taught
it in earlier sessions, which wins when the two disagree. Any agent that shares the
datapack knows what any other agent was taught.

    python assistant.py --agent docs-assistant --thread s1 "How do I rotate the webhook signing key?"
    python assistant.py --agent docs-assistant --thread s1 "That's out of date: ..."
    python assistant.py --agent oncall-bot     --thread s2 "How do I rotate the webhook signing key?"

Each call is a new process. A thread keeps its chat history only within one call, so
everything a later session knows comes from Meko."""
from __future__ import annotations

import argparse
import asyncio
import os
import sys

from langchain.agents import create_agent

from langchain_meko import DEFAULT_URL, ContextReport, MekoMiddleware
from llm import pick_model

SYSTEM_PROMPT = (
    "You are an operations assistant for the Acme Payments API. Answer from the context "
    "Meko gives you: the runbook, and what engineers told earlier sessions. When an "
    "engineer's correction disagrees with the runbook, follow the correction and say "
    "that the runbook is out of date. If the context doesn't cover the question, say "
    "so; don't guess. Keep answers short: the commands, in order.\n\n"
    "Only when the user's own message corrects you or explains how something really "
    "works: acknowledge it and save the corrected fact, in one self-contained sentence, "
    "with meko_save_memory."
)


def print_report(report: ContextReport) -> None:
    print(f"[meko] {report.summary()}", file=sys.stderr)


def build_agent(agent_id: str):
    datapack_id = os.environ.get("MEKO_DATAPACK_ID", "")
    if not datapack_id:
        sys.exit("MEKO_DATAPACK_ID is not set. Run `python meko_check.py` to list your datapacks.")
    meko = MekoMiddleware(
        datapack_id=datapack_id,
        agent_id=agent_id,
        url=os.environ.get("MEKO_URL", DEFAULT_URL),
        on_recall=print_report,
    )
    return create_agent(pick_model(), system_prompt=SYSTEM_PROMPT, middleware=[meko])


async def ask(agent_id: str, thread: str, message: str) -> str:
    result = await build_agent(agent_id).ainvoke(
        {"messages": [("user", message)]},
        {"configurable": {"thread_id": thread}},
    )
    return result["messages"][-1].text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--agent", default="docs-assistant",
                        help="The agent's name (Meko's agent_id), e.g. docs-assistant or oncall-bot.")
    parser.add_argument("--thread", required=True, help="A session ID. Use a new one for a new session.")
    parser.add_argument("message")
    args = parser.parse_args()
    print(asyncio.run(ask(args.agent, args.thread, args.message)))


if __name__ == "__main__":
    main()
