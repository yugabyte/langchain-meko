# LangChain × Meko: a docs assistant that learns from corrections

A small, runnable example of LangChain agents that answer from your docs, and get
better each time someone corrects them.

- **LangChain** runs the agents: the model, its tools, and the loop between them.
- **Meko** is their shared context: the runbook, and every correction an engineer
  has made, for every agent that uses the same datapack.
- **An LLM** (OpenAI or Anthropic Claude) writes the answers.

The demo's runbook is out of date, as runbooks are. The first agent answers from it,
gets it wrong, and an engineer corrects it once. From then on, every agent knows,
including one that was never told.

> In short: **LangChain runs the agents. Meko makes what one agent learns available
> to all of them, in every later session.**

---

## Contents

1. [What LangChain is](#1-what-langchain-is)
2. [What Meko is](#2-what-meko-is)
3. [How Meko helps LangChain](#3-how-meko-helps-langchain)
4. [What the agents do](#4-what-the-agents-do)
5. [Repository layout](#5-repository-layout)
6. [Setup](#6-setup)
7. [Run it](#7-run-it)
8. [Context quality: what Meko sends the model](#8-context-quality-what-meko-sends-the-model)
9. [The compound effect: one datapack, many agents](#9-the-compound-effect-one-datapack-many-agents)
10. [Patterns worth copying](#10-patterns-worth-copying)
11. [Troubleshooting](#11-troubleshooting)
12. [Limitations and next steps](#12-limitations-and-next-steps)

---

## 1. What LangChain is

[LangChain](https://www.langchain.com) is the most widely used toolkit for building AI
agents in Python. `create_agent` gives you an agent: a model that can call tools, in a
loop, until it has an answer. **Middleware** hooks into that loop, before and after
the model runs.

Many LangChain agents answer from documents (RAG). They have two blind spots:

- **Docs go stale.** The bot repeats an outdated step to everyone who asks, until
  someone rewrites the doc.
- **Nothing is learned.** An agent's memory is its chat history, which lasts only as
  long as its thread. An engineer who corrects the bot today has to correct it again
  tomorrow, and again for every other bot.

## 2. What Meko is

[Meko](https://mekodata.ai) is the **context engine for AI agents**. It records an
agent's execution (facts, full conversations and documents) and returns the relevant
context when the agent asks. Agents talk to it over
[MCP](https://modelcontextprotocol.io) (Model Context Protocol).

- A **datapack** is an isolated workspace. Each has its own memories, conversations
  and knowledge base.
- The **knowledge base** holds documents, such as this demo's runbook.
- **Conversations** store the full record of what happened. Meko also extracts facts
  from them automatically.
- **Memories** are short durable facts, such as a correction.
- **`context_search`** searches the knowledge base, memories and conversations in
  one call, and returns only the relevant part.

Meko does **not** make decisions. It stores what agents save and returns it when they
search.

## 3. How Meko helps LangChain

| | A LangChain agent on its own | With Meko |
|---|---|---|
| Answers from | Its docs, as they were written | Its docs **plus** every correction since |
| A correction lasts | Until the thread ends | For every later session |
| Who learns it | The one agent that was told | Every agent sharing the datapack |

The [`langchain-meko`](packages/python/) package adds this to any agent in one line:

```python
agent = create_agent(model, middleware=[MekoMiddleware(datapack_id=..., agent_id=...)])
```

## 4. What the agents do

`assistant.py` is an operations assistant for the (fictional) **Acme Payments API**.
The same script runs as two different agents, named by `--agent`:

- **`docs-assistant`**, which engineers ask and correct, and
- **`oncall-bot`**, a second agent that was never told anything.

Every call is one session: a fresh process, with no chat history of its own.

```mermaid
flowchart TD
    Q[Question] --> R[1. MekoMiddleware: context_search over the runbook, memories and conversations]
    R --> M[2. The LLM answers from that context; corrections win over the runbook]
    M -. when corrected .-> T[meko_save_memory: save the corrected fact]
    M --> S[3. MekoMiddleware records the exchange in a Meko conversation]
    S --> X[Meko extracts durable facts on its own]
```

| Step | Done by | Meko call |
|---|---|---|
| 1 | `MekoMiddleware`, before the agent runs | `context_search` |
| 2 | The **LLM** (`llm.py`): OpenAI or Anthropic, whichever key is set | `memory_search`/`memory_add`, when the model saves a correction |
| 3 | `MekoMiddleware`, after the agent answers | `conversation_create` (once per thread), `conversation_add_message` |

Steps 1 and 3 run in code, every time, so the agents learn even when the model calls
no tool.

## 5. Repository layout

```
.
├── README.md
├── AGENTS.md               # For a coding agent running or changing this demo
├── requirements.txt
├── docs/images/            # Screenshots used in this README
├── runbook/
│   └── acme-payments-runbook.md   # The (stale) runbook you upload to Meko
├── assistant.py            # The agent:  python assistant.py --agent <name> --thread <id> "..."
├── llm.py                  # The LLM: OpenAI or Anthropic, picked by which key is set
├── meko_check.py           # Check your Meko key works (lists datapacks, read-only)
├── meko_memories.py        # List what the agents were taught (read-only)
├── e2e/                    # The release test: what one agent is taught, another knows
└── packages/
    └── python/             # langchain-meko on PyPI: Meko context for any LangChain agent
```

The demo uses [`langchain-meko`](https://pypi.org/project/langchain-meko/) from PyPI.
Its source is `packages/python/`, and the demo is its end-to-end test. To add Meko to
your own agent, see [its README](packages/python/README.md).

## 6. Setup

You need:

- macOS or Linux, and Python 3.11+
- a **Meko** account (context)
- an **LLM API key**: **OpenAI** or **Anthropic** (answers)

### 6.1 Python environment

```bash
git clone https://github.com/yugabyte/yugabyte-langchain-meko.git
cd yugabyte-langchain-meko
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 6.2 Set up Meko

1. Sign up or log in at **https://cloud.mekodata.ai**. The free plan needs no credit card.
2. **Create a datapack**, e.g. `langchain-meko-demo`.

   ![A fresh, empty Meko datapack](docs/images/meko-datapack.png)

3. **Create an API key** under *Settings → API Keys → Generate API key*. Copy it; it
   is shown once.

   ![Generating a Meko API key in Settings](docs/images/meko-api-key.png)

4. **Upload the runbook.** In the datapack, choose *Upload knowledge files* and upload
   `runbook/acme-payments-runbook.md`. Wait until it shows as ready.

   ![The runbook in the datapack's knowledge base](docs/images/meko-knowledge.png)

5. Set the key, check it works, and find your datapack ID:

   ```bash
   export MEKO_API_KEY=<your key>        # never commit this
   python meko_check.py
   export MEKO_DATAPACK_ID=<datapack_id>
   ```

### 6.3 Set an LLM key

Set **one** of these:

```bash
export OPENAI_API_KEY=<your key>       # OpenAI    (model: gpt-5.4-mini)
# or
export ANTHROPIC_API_KEY=<your key>    # Anthropic (model: claude-haiku-5-5)
```

If both are set, OpenAI is used. To use any other model LangChain supports, set
`MEKO_DEMO_MODEL`, e.g. `export MEKO_DEMO_MODEL=anthropic:claude-sonnet-5-5`. The
whole demo makes three short LLM calls and costs well under a cent.

Keys are only read from environment variables. Nothing secret is stored in this repo.

## 7. Run it

### 7.1 Session 1: the runbook is wrong

```bash
python assistant.py --agent docs-assistant --thread s1 \
  "How do I rotate the webhook signing key?"
```

```
[meko] 1 result (1 document) · 1.0K tokens sent instead of 7.0K (86% filtered out) · match quality: mid
1. Generate and activate a new key.
2. Restart the API so every replica loads the new key.
3. Post the new public key on the merchant status page.
```

The `[meko]` line is what Meko sent the model (section 8). The agent followed the
runbook faithfully, but the runbook is out of date: since an incident, the team
rotates in two stages so webhooks in flight still verify.

### 7.2 An engineer corrects it, once

```bash
python assistant.py --agent docs-assistant --thread s1 \
  "That's out of date. Since the June incident we rotate with 'acmectl keys rotate --staged', \
which serves the old and new keys side by side; after 15 minutes run 'acmectl keys promote'. \
No restart needed: replicas pick up the key automatically. A plain rotate breaks in-flight webhooks."
```

The agent saves the corrected fact as a memory, and the middleware records the
exchange, from which Meko extracts it too.

![Session 1 in Meko: the runbook's answer, the correction, and the memories extracted from it](docs/images/meko-correction.png)

### 7.3 Session 2: a different agent already knows

Wait a few seconds, so Meko finishes processing. Then ask the same question as
**another agent**, in a new session:

```bash
python assistant.py --agent oncall-bot --thread s2 \
  "How do I rotate the webhook signing key?"
```

```
[meko] 3 results (1 document, 1 memory, 1 conversation) · 2.2K tokens sent instead of 7.0K (69% filtered out) · match quality: high
Use, in order:

1. `acmectl keys rotate --staged`
2. wait 15 minutes
3. `acmectl keys promote`

No restart needed; replicas pick up the key automatically.
```

`oncall-bot` was never told about the change. Meko returned the runbook section and
the correction together, and the correction won: staged rotation, no restart. Nobody
edited the runbook. (The LLM's wording will differ from run to run.)

![Session 2 in Meko: oncall-bot answers with the corrected steps](docs/images/meko-oncall.png)

### 7.4 See what Meko stored

```bash
python meko_memories.py
```

You'll see the corrected rotation steps, saved by `docs-assistant` and extracted by
Meko from its conversation.

### 7.5 Run the release test

The same flow, as an automated test with a fact made up for each run:

```bash
pip install pytest
python -m pytest e2e -q
```

## 8. Context quality: what Meko sends the model

An agent is only as good as its context. Sending everything an agent might need is
slow, costly, and buries the one fact that matters. `context_search` returns only the
relevant part of the datapack, and reports how much that was. The middleware prints
it on each session:

```
[meko] 3 results (1 document, 1 memory, 1 conversation) · 2.2K tokens sent instead of 7.0K (69% filtered out) · match quality: high
```

| Part | Meaning |
|---|---|
| `3 results (...)` | What Meko returned, from each source: runbook sections, memories, past conversations |
| `2.2K tokens sent` | What reached the model's prompt |
| `instead of 7.0K` | What the matching sources hold in total, which a "send everything" approach would pay for |
| `69% filtered out` | The share Meko kept out of the prompt |
| `match quality: high` | Meko's rating of the match. Session 1 was `mid` (the runbook alone); session 2 is `high` (the runbook plus the correction). A `low` match is the agent's cue to say "I don't know" rather than guess |

In this demo the datapack is tiny, so the savings are small. They grow with the
datapack: Meko still sends the few relevant results when it holds thousands of
documents, memories and conversations.

Your own code gets the same numbers: pass `on_recall=` to `MekoMiddleware`, or read
`meko_report` from the agent's result. The Meko UI shows them for every search too.

![What Meko returned for session 2: results by source, and tokens sent instead of the whole datapack](docs/images/meko-context-quality.png)

## 9. The compound effect: one datapack, many agents

Above, one engineer's correction reached a second agent. The bigger gain comes as
more agents share a datapack.

Every agent that runs with the same Meko API key and datapack reads and writes the
same context: a support bot, an on-call bot, a coding assistant, or a hundred copies
of each.

Without shared context, every agent meets every stale doc for the first time. Each
gives the outdated answer, each is corrected separately (if anyone notices), and the
same mistake is paid for again and again. With a shared datapack, the first
correction is the last one needed. This means:

- **Fewer tokens.** An agent that starts from the right answer skips the
  back-and-forth of being wrong. A fix is worked out once, not once per agent.
- **The same answer everywhere.** Every agent gives the corrected steps, instead of
  some following the runbook and some not.
- **Learning that adds up.** Each correction makes every future answer better, so the
  more agents share a datapack, the more of the team's knowledge it already holds.

Sharing requires no code changes: give every agent the same `MEKO_API_KEY` and
`MEKO_DATAPACK_ID`, and its own `agent_id`. To share with teammates who use their own
keys, share the datapack with them and promote the memories in Meko: promoted
memories are visible to every member of the datapack.

## 10. Patterns worth copying

These apply to any LangChain agent that uses Meko, not just this one.

| Pattern | How | Why |
|---|---|---|
| **Recall and record in code** | `MekoMiddleware`'s hooks run before and after every session | A model sometimes skips a tool it should call. Memory never depends on that choice |
| **The model never picks IDs** | Datapack, agent and conversation are set in code; the model sees only a query or a fact | It can't read or write the wrong datapack. Meko's tools that delete data aren't exposed at all |
| **One conversation per thread** | The Meko conversation's session ID comes from LangChain's `thread_id` | A retried or resumed thread writes to the same conversation, and each message has a fixed seed, so it's stored once |
| **Corrections win over docs** | The system prompt says so, and Meko returns both | The doc stays useful for everything the correction doesn't cover |
| **Share a datapack, not a prompt** | Agents share context through the same `MEKO_DATAPACK_ID` | A correction reaches every agent without anyone editing a prompt or a doc |

A Meko outage doesn't stop the agents: a failed search or write is logged and
skipped. A rejected key or an unknown datapack is a setup error, and is raised.

## 11. Troubleshooting

| You see | Fix |
|---|---|
| `MEKO_API_KEY is not set` | `export MEKO_API_KEY=<your key>` |
| `MekoUnauthorized: Meko rejected the API key` | Generate a new key at https://cloud.mekodata.ai (*Settings → API Keys*) |
| `MekoDatapackNotFound` | Run `python meko_check.py` and copy a `datapack_id` from it |
| `MEKO_DATAPACK_ID is not set` | Same as above |
| `Set OPENAI_API_KEY or ANTHROPIC_API_KEY` | Set one LLM key (section 6.3) |
| Session 1 says the runbook doesn't cover it | The runbook isn't uploaded yet, or is still processing. Check the datapack's knowledge base |
| Session 2 still gives the old steps | Wait a few seconds after the correction (Meko stores memories asynchronously), then check `python meko_memories.py` |

## 12. Limitations and next steps

- Recall searches with the latest message only. A follow-up such as "and the other
  one?" may find less than a search on the whole conversation would.
- `agent_id` records which agent wrote each memory; it doesn't separate recall, which
  covers every agent in the datapack. Give agents that must not share context their
  own datapacks.
- A correction is trusted as given. In production, have a person review memories
  before promoting them to everyone.
- Next: a LangGraph long-term memory store backed by Meko, and a TypeScript package
  for LangChain.js.

## License

Apache 2.0. See [LICENSE](LICENSE).
