"""Meko, the context engine for AI agents, for LangChain.

- `MekoMiddleware`: one line gives an agent Meko as its memory. It recalls before the
  agent answers and records each exchange after, and adds the tools below.
- `MekoToolkit`: just the tools, for agents that should decide for themselves when to
  search or save.
"""
from .client import (
    DEFAULT_URL,
    MekoClient,
    MekoDatapackNotFound,
    MekoError,
    MekoUnauthorized,
)
from .middleware import MekoMiddleware
from .report import ContextReport
from .toolkit import MekoToolkit

__all__ = [
    "ContextReport",
    "DEFAULT_URL",
    "MekoClient",
    "MekoDatapackNotFound",
    "MekoError",
    "MekoMiddleware",
    "MekoToolkit",
    "MekoUnauthorized",
]
__version__ = "0.1.0"
