"""The context report says what Meko sent the model and how well it matched, and
copes with a server that leaves the numbers out."""
from __future__ import annotations


from langchain_meko.report import build_report
from test_middleware import agent_with

CLOUD_REPLY = {
    "results": {
        "knowledge_base": [{"text": "runbook chunk"}],
        "memory": [{"memory": "a"}, {"memory": "b"}],
        "conversation": {"hits": [{"content": "c"}], "thread": [{"content": "d"}, {"content": "e"}]},
    },
    "token_savings": {
        "total_tokens": 1000,
        "knowledge_base": {"tokens_sent": 700, "tokens_saved": 0},
        "memory": {"tokens_sent": 500, "tokens_saved": 3600},
        "tokens_saved": 8600,
    },
    "match_quality": "high",
    "agent_hint": "Strong match.",
}


def test_counts_sources_and_tokens() -> None:
    r = build_report("q", CLOUD_REPLY)
    assert r.results == {"documents": 1, "memories": 2, "conversations": 1}
    assert (r.tokens_sent, r.tokens_total, r.filtered_pct) == (1200, 9800, 88)
    assert r.summary() == (
        "4 results (1 document, 2 memories, 1 conversation) · "
        "1.2K tokens sent instead of 9.8K (88% filtered out) · match quality: high"
    )


def test_a_reply_without_numbers_still_reports() -> None:
    r = build_report("q", {"memories": [{"memory": "a"}]})
    assert r.tokens_sent is None and r.filtered_pct is None and r.match_quality is None
    assert r.summary() == "0 results"
    assert build_report("q", "plain text").summary() == "0 results"


async def test_the_middleware_reports_each_recall(meko) -> None:
    meko.context = ["Ana deploys with Helm"]
    seen = []
    agent, _, _ = agent_with(meko, ["ok"], on_recall=seen.append)
    out = await agent.ainvoke({"messages": [("user", "How do I deploy?")]})

    (report,) = seen
    assert report.query == "How do I deploy?"
    assert report.results["memories"] == 1 and report.match_quality == "high"
    assert out["meko_report"]["filtered_pct"] == 98


def test_cloud_reply_with_only_totals() -> None:
    r = build_report("q", {"token_savings": {"total_tokens": 10000, "tokens_saved": 9600}})
    assert (r.tokens_sent, r.tokens_total, r.filtered_pct) == (400, 10000, 96)
