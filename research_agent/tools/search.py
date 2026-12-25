"""The web_search tool: Tavily, re-ranked by credibility and PDF availability."""

import asyncio
from typing import Any

from claude_agent_sdk import tool

from ..provenance import Tier, extract_urls
from ..workspace import active_workspace
from .credibility import CREDIBLE_DOMAINS, _is_credible, _pdf_url_for
from .tavily_client import _get_tavily_client

WEB_SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "What to search for. Write it as a natural-language research "
            "question or topic, not a keyword soup.",
        },
        "max_results": {
            "type": "integer",
            "minimum": 1,
            "maximum": 20,
            "description": "How many results to return (default 8).",
        },
        "time_range": {
            "type": "string",
            "enum": ["day", "week", "month", "year"],
            "description": "Only return sources published within this window. Use it when "
            "the question asks for the latest work.",
        },
        "topic": {
            "type": "string",
            "enum": ["general", "news", "finance"],
            "description": "Tavily search category (default 'general').",
        },
        "scholarly_only": {
            "type": "boolean",
            "description": "Restrict the search to journals, preprint servers and public "
            "health bodies only. Default false, which searches the whole web but still "
            "ranks those sources first.",
        },
    },
    "required": ["query"],
}


@tool(
    "web_search",
    "Search the web for research papers, PDFs and articles on a topic. Returns ranked "
    "results with title, URL, publication date and an extract, flagging which come from "
    "credible scholarly/health sources and which are directly downloadable PDFs. Use this "
    "for any question needing current literature or citable sources.",
    WEB_SEARCH_SCHEMA,
)
async def web_search(args: dict) -> dict:
    query_text = args["query"]
    max_results = int(args.get("max_results") or 8)

    search_kwargs = {
        "query": query_text,
        "max_results": max(1, min(max_results, 20)),
        "search_depth": "advanced",  # deeper retrieval; worth the extra credit for research
        "topic": args.get("topic") or "general",
        "chunks_per_source": 3,
    }
    if args.get("time_range"):
        search_kwargs["time_range"] = args["time_range"]
    if args.get("scholarly_only"):
        search_kwargs["include_domains"] = CREDIBLE_DOMAINS

    try:
        client = _get_tavily_client()
        # TavilyClient is synchronous -- keep the event loop free while it blocks.
        response = await asyncio.to_thread(client.search, **search_kwargs)
    except Exception as exc:
        return {
            "content": [{"type": "text", "text": f"Search failed: {exc}"}],
            "is_error": True,
        }

    results = response.get("results") or []
    if not results:
        return {
            "content": [
                {"type": "text", "text": f"No results for {query_text!r}."}
            ]
        }

    # Surface the most useful sources first: credible hosts, then downloadable PDFs,
    # then Tavily's own relevance score.
    annotated = [
        {
            "result": r,
            "credible": _is_credible(r.get("url", "")),
            "pdf_url": _pdf_url_for(r.get("url", "")),
        }
        for r in results
    ]
    annotated.sort(
        key=lambda a: (a["credible"], a["pdf_url"] is not None, a["result"].get("score") or 0),
        reverse=True,
    )

    # Everything shown to the agent goes on the run's record, so the report's citations can
    # be traced back to a search that actually returned them.
    workspace = active_workspace()
    workspace.record_sources(
        (u for a in annotated for u in (a["result"].get("url"), a["pdf_url"])), Tier.FOUND
    )
    workspace.record_sources(
        (u for a in annotated for u in extract_urls(a["result"].get("content") or "")),
        Tier.MENTIONED,
    )

    lines = [f"{len(annotated)} result(s) for {query_text!r}:", ""]
    for i, item in enumerate(annotated, start=1):
        result = item["result"]
        tags = []
        if item["credible"]:
            tags.append("credible source")
        if item["pdf_url"]:
            tags.append("PDF")
        suffix = f"  [{', '.join(tags)}]" if tags else ""

        lines.append(f"{i}. {result.get('title', 'Untitled')}{suffix}")
        lines.append(f"   url: {result.get('url', '')}")
        if result.get("published_date"):
            lines.append(f"   published: {result['published_date']}")
        if item["pdf_url"] and item["pdf_url"] != result.get("url"):
            lines.append(f"   pdf: {item['pdf_url']}")
        if result.get("content"):
            lines.append(f"   extract: {result['content'].strip()}")
        lines.append("")

    pdf_urls = [item["pdf_url"] for item in annotated if item["pdf_url"]]
    if pdf_urls:
        lines.append(
            f"PDF URLs ({len(pdf_urls)}) -- pass these to download_pdfs to save them:"
        )
        lines.extend(f"  {u}" for u in pdf_urls)
    else:
        lines.append("No directly downloadable PDF URLs among these results.")

    return {"content": [{"type": "text", "text": "\n".join(lines)}]}
