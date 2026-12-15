"""ContextReport: what one Meko search sent the model, and how good a match it was.

Meko's context_search returns only the relevant part of the datapack. The report
says how much that was: results per source, the tokens sent against what the
matching sources hold, and Meko's own rating of the match."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ContextReport:
    query: str
    # Results per source: "documents", "memories", "conversations".
    results: dict[str, int] = field(default_factory=dict)
    # Tokens Meko sent, and the tokens the matching sources hold in total.
    # None when the Meko server doesn't report them.
    tokens_sent: int | None = None
    tokens_total: int | None = None
    # Meko's rating of the match ("high", "medium", "low"), and its advice.
    match_quality: str | None = None
    hint: str | None = None

    @property
    def filtered_pct(self) -> int | None:
        if not self.tokens_total or self.tokens_sent is None:
            return None
        return round(100 * (1 - self.tokens_sent / self.tokens_total))

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "filtered_pct": self.filtered_pct}

    def summary(self) -> str:
        """One line, e.g. `3 results (1 document, 2 memories) · 1.2K tokens sent
        instead of 9.8K (88% filtered out) · match quality: high`."""
        n = sum(self.results.values())
        parts = [f"{n} result{'s' if n != 1 else ''}"]
        found = [f"{c} {_one(k) if c == 1 else k}" for k, c in self.results.items() if c]
        if found:
            parts[0] += f" ({', '.join(found)})"
        if self.tokens_sent is not None and self.tokens_total:
            parts.append(
                f"{_k(self.tokens_sent)} tokens sent instead of {_k(self.tokens_total)}"
                f" ({self.filtered_pct}% filtered out)"
            )
        if self.match_quality:
            parts.append(f"match quality: {self.match_quality}")
        return " · ".join(parts)


def _one(plural: str) -> str:
    return {"memories": "memory"}.get(plural, plural[:-1])


def _k(n: int) -> str:
    return f"{n / 1000:.1f}K" if n >= 1000 else str(n)


def _count(node: Any) -> int:
    if isinstance(node, list):
        return len(node)
    if isinstance(node, dict):  # conversations: {"hits": [...], "thread": [...]}
        return len(node.get("hits") or [])
    return 0


def build_report(query: str, found: Any) -> ContextReport:
    """A report from a context_search reply. Fields the server leaves out stay None."""
    report = ContextReport(query=query)
    if not isinstance(found, dict):
        return report
    results = found.get("results")
    if isinstance(results, dict):
        report.results = {
            "documents": _count(results.get("knowledge_base")),
            "memories": _count(results.get("memory")),
            "conversations": _count(results.get("conversation")),
        }
    savings = found.get("token_savings")
    if isinstance(savings, dict) and isinstance(savings.get("tokens_saved"), int):
        # tokens_sent: what each source sent, added up. total_tokens alone can be a
        # cap rather than the total, so the total is what was sent plus what was saved.
        per_source = [v.get("tokens_sent") for v in savings.values() if isinstance(v, dict)]
        sent = [n for n in per_source if isinstance(n, int)]
        if sent:
            report.tokens_sent = sum(sent)
        elif isinstance(savings.get("total_tokens"), int):
            report.tokens_sent = max(savings["total_tokens"] - savings["tokens_saved"], 0)
        if report.tokens_sent is not None:
            report.tokens_total = report.tokens_sent + savings["tokens_saved"]
    if isinstance(found.get("match_quality"), str):
        report.match_quality = found["match_quality"]
    if isinstance(found.get("agent_hint"), str):
        report.hint = found["agent_hint"]
    return report
