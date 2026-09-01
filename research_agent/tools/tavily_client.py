"""Lazy, cached access to the Tavily client.

Separated from the tools that use it so that importing the package never requires a key:
stages 1-2 do no searching at all, and the error only needs to surface when a search is
actually attempted.
"""

import os
from typing import Any

try:  # stages 1-2 stay usable even if the search dependency isn't installed
    from tavily import TavilyClient
except ImportError:  # pragma: no cover - exercised only on a bare env
    TavilyClient = None

_tavily_client: Any = None

def _get_tavily_client() -> Any:
    """Lazily build (and cache) the Tavily client from TAVILY_API_KEY."""
    global _tavily_client
    if _tavily_client is None:
        if TavilyClient is None:
            raise RuntimeError(
                "tavily-python is not installed. Run: pip install tavily-python"
            )
        api_key = os.environ.get("TAVILY_API_KEY")
        if not api_key:
            raise RuntimeError(
                "TAVILY_API_KEY is not set. Get a key at https://app.tavily.com and "
                "export it before running the agent."
            )
        _tavily_client = TavilyClient(api_key=api_key)
    return _tavily_client
