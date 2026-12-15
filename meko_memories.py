"""List what Meko remembers in your datapack. Read-only.

    python meko_memories.py                 # what the agents were taught
    python meko_memories.py "signing key"   # or search for anything
"""
from __future__ import annotations

import asyncio
import os
import sys

from langchain_meko import DEFAULT_URL, MekoClient
from langchain_meko.toolkit import MekoScope

AGENT_ID = "docs-assistant"


async def main() -> None:
    datapack_id = os.environ.get("MEKO_DATAPACK_ID", "")
    if not datapack_id:
        sys.exit("MEKO_DATAPACK_ID is not set. Run `python meko_check.py` to list your datapacks.")
    query = sys.argv[1] if len(sys.argv) > 1 else "Acme Payments API runbook corrections"
    scope = MekoScope(MekoClient(url=os.environ.get("MEKO_URL", DEFAULT_URL)).call, datapack_id, AGENT_ID)
    found = await scope.search("memory_search", query, limit=20)
    print(f"Meko has {len(found)} matching memor{'y' if len(found) == 1 else 'ies'}:")
    for text in found:
        print(f"  - {text}")


if __name__ == "__main__":
    asyncio.run(main())
