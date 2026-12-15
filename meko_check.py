"""Check that your Meko key works, and list your datapacks. Read-only.

    python meko_check.py
"""
from __future__ import annotations

import asyncio
import os

from langchain_meko import DEFAULT_URL, MekoClient

AGENT_ID = "docs-assistant"


async def main() -> None:
    client = MekoClient(url=os.environ.get("MEKO_URL", DEFAULT_URL))
    conv = await client.call("conversation_create", {
        "agent_id": AGENT_ID, "title": "meko_check", "session_id": f"{AGENT_ID}:meko_check",
    })
    found = await client.call("datapack_list", {"conversation_id": conv["id"]})
    packs = found.get("datapacks", found) if isinstance(found, dict) else found
    print("Your key works. Datapacks:")
    for p in packs or []:
        print(f"  {p.get('datapack_name') or p.get('name')}: {p.get('datapack_id') or p.get('id')}")
    print("\nPick one and set it:  export MEKO_DATAPACK_ID=<id>")


if __name__ == "__main__":
    asyncio.run(main())
