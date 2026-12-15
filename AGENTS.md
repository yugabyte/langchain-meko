# AGENTS.md

Instructions for a coding agent (Claude Code, Cursor, Codex and similar) that is helping someone run or change this demo. Read the [README](README.md) for the full walkthrough. This file covers what an agent tends to get wrong.

## What this repo is

A LangChain docs assistant (`assistant.py`) for a fictional Acme Payments API, with Meko as its shared context: a stale runbook in Meko's knowledge base, plus every correction engineers make. The same script runs as different agents (`--agent docs-assistant`, `--agent oncall-bot`); what one is taught, the others know. The package that provides this is `langchain-meko` (`packages/python/`). Each run of `assistant.py` is one session: a new process.

## Running the demo

1. Create the virtualenv and install `requirements.txt`. Activate it in every shell you start.
2. Check the Meko key with `python meko_check.py`. It is read-only and lists the user's datapacks. Ask the user which `datapack_id` to use; don't pick one yourself.
3. Ask the user to upload `runbook/acme-payments-runbook.md` to the datapack (*Upload knowledge files* in the Meko UI) and wait until it's ready.
4. Session 1: `python assistant.py --agent docs-assistant --thread s1 "How do I rotate the webhook signing key?"`. It answers from the runbook, which is out of date.
5. The correction, same agent and thread: the command in README section 7.2.
6. Session 2, a different agent: `python assistant.py --agent oncall-bot --thread s2 "How do I rotate the webhook signing key?"`. It answers with the corrected steps.
7. `python meko_memories.py` lists what Meko stored. It is read-only.

Needs `MEKO_API_KEY`, `MEKO_DATAPACK_ID`, and `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. For a local Meko, also `MEKO_URL` (the URL `meko token` prints) and that token as `MEKO_API_KEY`.

## Rules

- **Secrets stay in the environment.** Keys are read only from environment variables. Ask the user to `export` them. Never write a key to a file (including `.env`), commit one, or print one.
- **Meko writes are real.** Every session writes a conversation to the user's datapack, and the model can save memories. Use the datapack the user chose, and don't delete datapacks, memories or conversations without asking.
- **Keep the release test off the demo datapack.** `e2e/` writes a made-up customer on every run. Point it at a datapack kept for testing.
- **The model never picks IDs.** `datapack_id`, `agent_id` and `conversation_id` are set in code (`MekoScope.args`). Don't add them to a tool's arguments, and don't expose more of Meko's MCP tools: some delete data.
- **Every Meko call needs a conversation.** Meko refuses tool calls without `conversation_id`; `MekoScope.conversation_id()` opens one per thread. Keep new calls going through it.
- **Keep writes retry-safe.** `conversation_create` keeps `session_id = <agent_id>:<thread_id>`, and `conversation_add_message` keeps a fixed `seed`.
- **Agent names are labels, not walls.** `--agent` sets Meko's `agent_id`, which records which agent wrote each memory and conversation; it doesn't separate recall. That's why `oncall-bot` knows what `docs-assistant` was taught.
- **Meko calls go through `langchain-meko`** (`packages/python/`). After changing the package, run its tests (`cd packages/python && python -m pip install -e '.[test]' && python -m pytest`), and to run the demo on your change, `pip install -e packages/python` in the demo's virtualenv.

## Checking that it worked

- Session 1 gives the runbook's steps (`acmectl keys rotate`, then a restart). Session 2 (`oncall-bot`) says the runbook is out of date and gives `acmectl keys rotate --staged`, then `acmectl keys promote`. If it doesn't, wait a few seconds (Meko stores memories asynchronously) and run `python meko_memories.py`.
- Each session prints a `[meko]` line to stderr: what Meko returned and the tokens it sent. Session 1 should show `1 document`; `0 results` means the runbook isn't uploaded or isn't ready.
- The release test: `python -m pytest e2e -q`. It skips itself without the keys.

## Releasing langchain-meko (Python)

1. Bump `version` in `packages/python/pyproject.toml` and `__version__` in `src/langchain_meko/__init__.py` in a PR, and merge it.
2. Tag the merge commit and push: `git tag python-v<version> && git push origin python-v<version>`. The tag must equal the version, or the workflow stops.
3. `.github/workflows/publish-python.yml` builds, runs the unit tests and the end-to-end test against Meko Cloud, waits for approval in the `pypi` environment, then publishes through PyPI trusted publishing. No token is stored.
4. Check: `pip install langchain-meko==<version>` in a clean environment.

PyPI never accepts the same version twice, so a bad release is fixed with a new version, not a re-upload.
