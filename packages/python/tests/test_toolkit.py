"""The toolkit hands the model four tools, and every call carries the toolkit's own
datapack and agent ID: the model can't pick, or invent, either."""
from __future__ import annotations

import pytest

from langchain_meko import MekoToolkit
from langchain_meko.toolkit import MekoScope, build_tools


def tools_for(meko):
    return {t.name: t for t in build_tools(MekoScope(meko, "dp-1", "support-agent"))}


def test_exposes_only_the_four_safe_tools(meko) -> None:
    assert sorted(tools_for(meko)) == [
        "meko_context_search", "meko_knowledgebase_search", "meko_memory_search", "meko_save_memory",
    ]


def test_ids_are_not_model_arguments(meko) -> None:
    for tool in tools_for(meko).values():
        fields = set(tool.args)
        assert not fields & {"datapack_id", "agent_id", "conversation_id"}, tool.name


async def test_every_call_is_scoped_to_the_toolkit(meko) -> None:
    meko.context = ["Ana deploys with Helm"]
    out = await tools_for(meko)["meko_context_search"].ainvoke({"query": "how does Ana deploy?"})
    assert "Ana deploys with Helm" in out
    (create_tool, create), (tool, args) = meko.calls
    assert create_tool == "conversation_create" and create["datapack_id"] == "dp-1"
    assert tool == "context_search"
    assert args == {
        "datapack_id": "dp-1", "agent_id": "support-agent",
        "conversation_id": f"conv-{create['session_id']}", "query": "how does Ana deploy?",
    }


async def test_one_conversation_serves_every_call(meko) -> None:
    tools = tools_for(meko)
    await tools["meko_context_search"].ainvoke({"query": "a"})
    await tools["meko_memory_search"].ainvoke({"query": "b"})
    assert len(meko.named("conversation_create")) == 1


def test_tools_also_run_from_sync_code(meko) -> None:
    meko.context = ["Ana deploys with Helm"]
    assert "Ana deploys with Helm" in tools_for(meko)["meko_context_search"].invoke({"query": "deploy?"})


async def test_tools_run_from_sync_code_inside_a_running_loop(meko) -> None:
    meko.context = ["Ana deploys with Helm"]
    assert "Ana deploys with Helm" in tools_for(meko)["meko_context_search"].invoke({"query": "deploy?"})


async def test_empty_search_says_so(meko) -> None:
    out = await tools_for(meko)["meko_context_search"].ainvoke({"query": "anything"})
    assert out == "Meko found nothing relevant."


async def test_save_skips_a_memory_already_there(meko) -> None:
    save = tools_for(meko)["meko_save_memory"]
    assert await save.ainvoke({"text": "Ana runs Postgres 16."}) == "Saved to Meko."
    assert await save.ainvoke({"text": "ana runs  postgres 16"}) == "Meko already had this; not saved again."
    assert meko.memories == ["Ana runs Postgres 16."]


def test_scope_needs_both_ids(meko) -> None:
    with pytest.raises(ValueError, match="cloud.mekodata.ai"):
        MekoScope(meko, "", "a")
    with pytest.raises(ValueError, match="agent_id"):
        MekoScope(meko, "dp-1", "")


def test_toolkit_never_shows_the_key() -> None:
    kit = MekoToolkit(datapack_id="dp-1", agent_id="a", api_key="secret-key-123")
    assert "secret-key-123" not in repr(kit)
    assert "secret-key-123" not in str(kit.model_dump())
    assert len(kit.get_tools()) == 4
