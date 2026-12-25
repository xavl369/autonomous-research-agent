"""The web_extract tool: read a source properly instead of trusting a snippet."""

import asyncio
from typing import Any

from claude_agent_sdk import tool

from ..provenance import Tier, extract_urls
from ..workspace import active_workspace
from .tavily_client import _get_tavily_client

# These caps protect the context window, and they are not optional: an early version
# capped only per-document, and a 10-URL call returned ~80k characters, which the CLI
# rejected outright ("exceeds maximum allowed tokens") -- costing a turn and returning
# nothing usable. MAX_EXTRACT_TOTAL_CHARS is the real guard; the per-document cap just
# stops one long paper from eating the whole allowance.
MAX_EXTRACT_URLS = 5
MAX_EXTRACT_CHARS = 20_000
MAX_EXTRACT_TOTAL_CHARS = 40_000
# Below this a document is too clipped to be worth reading.
MIN_EXTRACT_CHARS = 2_000


@tool(
    "web_extract",
    "Fetch the full text of web pages or PDFs by URL, as markdown. Call this when a "
    "web_search result looks central to the task and the snippet isn't enough -- reading "
    "the actual document beats reasoning from an extract. Up to 5 URLs per call, sharing a "
    "fixed character budget: pass ONE url to read a source in depth, or several to skim "
    "them, since each extra URL shortens all of them.",
    {
        "type": "object",
        "properties": {
            "urls": {
                "type": "array",
                "items": {"type": "string"},
                "description": f"URLs to read (max {MAX_EXTRACT_URLS} per call).",
            },
            "extract_depth": {
                "type": "string",
                "enum": ["basic", "advanced"],
                "description": "'advanced' recovers more from complex layouts (tables, "
                "multi-column PDFs) at higher cost. Default 'basic'.",
            },
        },
        "required": ["urls"],
    },
)
async def web_extract(args: dict) -> dict:
    urls = [u for u in dict.fromkeys(args.get("urls") or []) if u]
    if not urls:
        return {
            "content": [{"type": "text", "text": "No URLs supplied."}],
            "is_error": True,
        }

    dropped = urls[MAX_EXTRACT_URLS:]
    urls = urls[:MAX_EXTRACT_URLS]

    try:
        client = _get_tavily_client()
        response = await asyncio.to_thread(
            client.extract,
            urls=urls,
            extract_depth=args.get("extract_depth") or "basic",
            format="markdown",
        )
    except Exception as exc:
        return {
            "content": [{"type": "text", "text": f"Extraction failed: {exc}"}],
            "is_error": True,
        }

    extracted = response.get("results") or []
    # Share the total allowance across the documents actually returned, so N documents
    # can never sum past MAX_EXTRACT_TOTAL_CHARS. Fewer URLs per call means more text each.
    per_document = min(
        MAX_EXTRACT_CHARS,
        max(MIN_EXTRACT_CHARS, MAX_EXTRACT_TOTAL_CHARS // max(1, len(extracted))),
    )

    workspace = active_workspace()
    sections: list[str] = []
    spent = 0
    for result in extracted:
        text = (result.get("raw_content") or "").strip()
        allowance = min(per_document, MAX_EXTRACT_TOTAL_CHARS - spent)
        truncated = len(text) > allowance
        if truncated:
            text = text[:allowance]
        spent += len(text)
        if text:
            # Recorded from the clipped text, because that is what the agent actually saw.
            workspace.record_sources([result.get("url")], Tier.READ)
            workspace.record_sources(extract_urls(text), Tier.MENTIONED)
        note = (
            f" -- TRUNCATED at {allowance} chars; extract this URL on its own "
            "if you need more of it"
            if truncated
            else ""
        )
        sections.append(
            f"===== {result.get('url', '')} ({len(text)} chars{note}) =====\n{text}"
        )

    # A failed URL is reported rather than sinking the whole call -- one paywalled link
    # shouldn't cost the agent the other nine documents.
    for failure in response.get("failed_results") or []:
        sections.append(
            f"===== {failure.get('url', '')} =====\n"
            f"[could not extract: {failure.get('error', 'unknown error')}]"
        )
    for url in dropped:
        sections.append(f"===== {url} =====\n[not attempted: over the {MAX_EXTRACT_URLS}-URL limit]")

    if not sections:
        return {
            "content": [{"type": "text", "text": "Extraction returned nothing."}],
            "is_error": True,
        }

    return {"content": [{"type": "text", "text": "\n\n".join(sections)}]}
