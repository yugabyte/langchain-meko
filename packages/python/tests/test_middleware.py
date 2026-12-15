"""The middleware recalls before the agent answers and records the exchange after,
in code, so the agent remembers even when the model calls no tool."""
from __future__ import annotations

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from langchain_meko import MekoMiddleware, MekoUnauthorized
from langchain_meko.middleware import CONTEXT_HEADER


class RecordingModel(GenericFakeChatModel):
    """A fake model that keeps the messages it was sent."""

    seen: list = []

    def bind_tools(self, tools, **kwargs):  # the agent binds tools; the fake ignores them
        return self

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        return await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def agent_with(meko, answers, **kw):
    model = RecordingModel(messages=iter([AIMessage(content=a) for a in answers]), seen=[])
    mw = MekoMiddleware(datapack_id="dp-1", agent_id="support-agent", call=meko, **kw)
    return create_agent(model, system_prompt="You help customers.", middleware=[mw]), model, mw


async def test_recalled_context_reaches_the_model(meko) -> None:
    meko.context = ["Ana runs Postgres 16", "Ana deploys with Helm"]
    agent, model, _ = agent_with(meko, ["Upgrade with helm upgrade."])
    await agent.ainvoke({"messages": [("user", "How do I upgrade?")]})

    assert meko.named("context_search")[0]["query"] == "How do I upgrade?"
    system = model.seen[0][0]
    assert system.type == "system"
    assert system.content.startswith("You help customers.")
    assert CONTEXT_HEADER in system.content and "- Ana deploys with Helm" in system.content


async def test_no_context_leaves_the_prompt_alone(meko) -> None:
    agent, model, _ = agent_with(meko, ["Hi."])
    await agent.ainvoke({"messages": [("user", "Hello")]})
    assert model.seen[0][0].content == "You help customers."


async def test_the_exchange_is_recorded_once_per_thread(meko) -> None:
    agent, _, _ = agent_with(meko, ["First answer.", "Second answer."])
    cfg = {"configurable": {"thread_id": "t-1"}}
    await agent.ainvoke({"messages": [("user", "First question")]}, cfg)
    await agent.ainvoke({"messages": [("user", "Second question")]}, cfg)

    created = meko.named("conversation_create")
    assert len(created) == 1 and created[0]["session_id"] == "support-agent:t-1"
    turns = meko.named("conversation_add_message")
    assert [(t["input"], t["output"]) for t in turns] == [
        ("First question", "First answer."), ("Second question", "Second answer."),
    ]
    assert all(t["conversation_id"] == "conv-support-agent:t-1" for t in turns)
    assert all(t["datapack_id"] == "dp-1" and t["agent_id"] == "support-agent" for t in turns)
    assert turns[0]["seed"] != turns[1]["seed"]


def test_sync_invoke_recalls_and_records_too(meko) -> None:
    meko.context = ["Ana deploys with Helm"]
    agent, model, _ = agent_with(meko, ["Use helm upgrade."])
    agent.invoke({"messages": [("user", "How do I upgrade?")]}, {"configurable": {"thread_id": "t-9"}})

    assert "- Ana deploys with Helm" in model.seen[0][0].content
    (turn,) = meko.named("conversation_add_message")
    assert (turn["input"], turn["output"]) == ("How do I upgrade?", "Use helm upgrade.")
    assert meko.named("conversation_create")[0]["session_id"] == "support-agent:t-9"


async def test_tools_are_added_unless_turned_off(meko) -> None:
    _, _, mw = agent_with(meko, ["x"])
    assert len(mw.tools) == 4
    _, _, bare = agent_with(meko, ["x"], include_tools=False)
    assert bare.tools == []


async def test_a_meko_outage_does_not_stop_the_agent(meko) -> None:
    meko.fail["context_search"] = ConnectionError("down")
    meko.fail["conversation_add_message"] = ConnectionError("down")
    agent, _, _ = agent_with(meko, ["Still answered."])
    out = await agent.ainvoke({"messages": [("user", "Hi")]})
    assert out["messages"][-1].content == "Still answered."


async def test_a_rejected_key_is_raised(meko) -> None:
    meko.fail["context_search"] = MekoUnauthorized("bad key")
    agent, _, _ = agent_with(meko, ["never"])
    with pytest.raises(MekoUnauthorized):
        await agent.ainvoke({"messages": [("user", "Hi")]})
