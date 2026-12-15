# langchain-meko

[Meko](https://mekodata.ai), the context engine for AI agents, for
[LangChain](https://www.langchain.com). Add one middleware to an agent, and it starts
each session from what earlier sessions learned: facts, conversations and documents,
in a datapack every agent can share.

LangChain agents forget everything between runs unless you add memory. With
`MekoMiddleware`, the agent searches Meko before it answers and records the exchange
after, in code, so it remembers even when the model never calls a tool. Meko extracts
durable facts from those exchanges on its own.

This package calls only Meko. Bring your own LLM.

## Before you start

You need a Meko account, a datapack and an API key:

1. Create a free account at **https://cloud.mekodata.ai**. The free plan needs no
   credit card.
2. Create a datapack and copy its ID.
3. Generate an API key under *Settings → API Keys*, then set it in your environment:

   ```bash
   export MEKO_API_KEY=<your key>
   ```

## Install

```bash
pip install langchain-meko
```

Requires Python 3.11 or newer and LangChain 1.x.

## Agent: one line

```python
from langchain.agents import create_agent
from langchain_meko import MekoMiddleware

agent = create_agent(
    "openai:gpt-5.4-mini",
    system_prompt="You are a helpful support engineer.",
    middleware=[MekoMiddleware(datapack_id="<datapack id>", agent_id="support-agent")],
)

await agent.ainvoke(
    {"messages": [("user", "We run Postgres 16 and deploy with Helm.")]},
    {"configurable": {"thread_id": "ana-1"}},
)
# A later session, new thread, no chat history: the agent still knows Ana's setup.
await agent.ainvoke(
    {"messages": [("user", "How should I upgrade?")]},
    {"configurable": {"thread_id": "ana-2"}},
)
```

For each run, the middleware:

| Step | What it does |
|---|---|
| Before the agent runs | Searches Meko (`context_search`) with the user's message and adds what it finds to the system prompt |
| During the run | Gives the model four Meko tools (below), to search or save more when it decides to |
| After the agent answers | Records the exchange in a Meko conversation, one per `thread_id`, from which Meko extracts memories |

It works with `invoke` and `stream` as well as `ainvoke` and `astream`.

Options: `recall=False` or `record=False` turns a step off, `include_tools=False`
leaves the tools out, and `limit` sets how many results each search passes on.

## Context quality

`context_search` returns only the relevant part of the datapack. To see what each
recall sent the model, pass `on_recall`:

```python
MekoMiddleware(..., on_recall=lambda r: print(r.summary()))
# 3 results (1 document, 1 memory, 1 conversation) · 2.2K tokens sent instead of 7.0K (69% filtered out) · match quality: high
```

The `ContextReport` also has the counts per source, `tokens_sent`, `tokens_total`,
`filtered_pct` and Meko's `match_quality`. The same report is in the agent's result as
`meko_report`.

## Tools only

For an agent that should decide for itself when to use Meko:

```python
from langchain_meko import MekoToolkit

tools = MekoToolkit(datapack_id="<datapack id>", agent_id="support-agent").get_tools()
agent = create_agent("openai:gpt-5.4-mini", tools=tools)
```

| Tool | What it does |
|---|---|
| `meko_context_search` | Searches memories, past conversations and documents at once |
| `meko_memory_search` | Searches only saved facts |
| `meko_knowledgebase_search` | Searches only uploaded documents |
| `meko_save_memory` | Saves one fact, unless Meko already has it |

The datapack, agent ID and conversation are set in code, never by the model, so it
can't read or write the wrong datapack. Meko's MCP server has more tools, including
ones that delete data. This toolkit doesn't expose them.

## Which datapack and agent ID

- **`datapack_id`**: the workspace the agent reads and writes. Agents that should
  share what they know use the same datapack.
- **`agent_id`**: a stable name for the agent, such as `support-agent`. Meko records
  it on every memory and conversation, to show which agent wrote what. It doesn't
  separate recall: a search covers every agent's memories in the datapack.
- **`thread_id`** (LangChain's): one Meko conversation per thread. Use a new thread
  for each session.

## Local Meko

[Meko](https://github.com/yugabyte/meko) also runs on your computer. Point the
package at it with the URL and token `meko token` prints:

```python
MekoMiddleware(datapack_id="<datapack id>", agent_id="support-agent",
               url="http://127.0.0.1:7777/mcp", api_key="<token>")
```

## Errors

| Error | Meaning |
|---|---|
| `ValueError: MEKO_API_KEY is not set` | Set the key, or pass `api_key` |
| `MekoUnauthorized` | Meko rejected the key. Generate a new one |
| `MekoDatapackNotFound` | The datapack ID isn't one this key can use |

Other Meko failures (a network error, say) are logged and skipped by the middleware,
so a Meko outage never stops the agent.

## License

Apache 2.0
