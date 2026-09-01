"""Research/analysis agent using the Claude Agent SDK.

Stage 1 (``ask``) demonstrates the stateless ``query()`` API: each call starts
a brand-new session with no memory of prior calls -- useful for independent,
one-off lookups.

Stage 2 (``run_conversation``) demonstrates the stateful ``ClaudeSDKClient``
API: a single client keeps one session alive across multiple turns, so
follow-up questions can build on earlier answers -- true conversational
research & analysis with memory.

Stage 3 (``run_research``) adds custom tools via an in-process SDK MCP server:
``web_search`` (Tavily) finds recent papers/PDFs/articles from credible
sources, and ``download_pdfs`` saves the PDFs it surfaced into ./papers.

Stage 4 (``run_autonomous_research``) is the autonomous agent and the primary
mode. It takes a ``ResearchBrief`` -- a fully-specified task handed over in a
single opening turn -- and works the topic on its own: searching, reading
sources, archiving PDFs and writing a cited report, without asking the user
anything. "Done" is a file on disk that this module checks for, not a claim
the model makes about itself.

Run:
    conda activate claude-agent-sdk
    python research_agent.py                    # runs the worked EXAMPLE_BRIEF
    python research_agent.py "your topic here"  # any field
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import httpx
from dotenv import load_dotenv

# Read .env next to this script into the environment. Real environment variables
# win over .env values, so an already-exported key isn't clobbered.
load_dotenv(Path(__file__).parent / ".env")

sys.stdout.reconfigure(encoding="utf-8")

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ResultMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    create_sdk_mcp_server,
    query,
    tool,
)

try:  # stages 1-2 stay usable even if the search dependency isn't installed
    from tavily import TavilyClient
except ImportError:  # pragma: no cover - exercised only on a bare env
    TavilyClient = None

MODEL = "claude-opus-5"

# Stage 4 run configuration. `effort` trades quality against tokens/latency; "xhigh" is
# the documented starting point for agentic work, "high" is the cheaper default. The
# budget is enforced by the CLI itself, so a runaway loop cannot spend past it.
EFFORT = "high"
MAX_TURNS_AUTONOMOUS = 40
# A brake, not an exact limit. The CLI checks spend *between* model requests, so a single
# expensive turn sails past it -- a measured run capped at $1.00 spent $2.02. Budget for
# roughly twice this figure, and watch for "OVERSHOT" in the run summary.
MAX_BUDGET_USD = 5.00
# How many times the completion gate may push the agent to finish (see run_autonomous_research).
MAX_NUDGES = 2
# A report shorter than this is treated as a stub, not a deliverable.
MIN_REPORT_CHARS = 1500

# --- Stage 6: parallel sub-researchers, off unless the environment turns them on ------
# One sub-researcher per key question, all running concurrently in their own sessions,
# each handing back a cited memo that the lead agent synthesises into the report. The
# point is context as much as speed: the lead never sees the pages a sub-researcher read,
# only its memo, so a run can cover far more ground than one context window holds.
#
# Gated by an env var because it multiplies spend -- N sub-sessions plus the lead -- and
# because the sequential path is the known-good baseline worth being able to fall back to.
PARALLEL_ENV_VAR = "RESEARCH_PARALLEL"
PARALLEL_WORKERS_ENV_VAR = "RESEARCH_PARALLEL_WORKERS"
# Fanning out needs at least two questions to divide; below that it is pure overhead.
MIN_QUESTIONS_FOR_PARALLEL = 2
DEFAULT_PARALLEL_WORKERS = 3
MAX_PARALLEL_WORKERS = 6
# Turn ceiling for one sub-researcher: enough for search -> extract -> download -> write up.
SUBRESEARCHER_MAX_TURNS = 14
# The share of the run's budget the sub-researchers divide between them. The lead keeps
# the rest for gap-filling searches and for writing the report -- and gets back whatever
# the sub-researchers did not actually spend (see run_autonomous_research).
SUBRESEARCH_BUDGET_SHARE = 0.55
# A memo shorter than this gathered nothing worth handing to the lead.
MIN_MEMO_CHARS = 400
# How many questions to invent when fanning out a brief that arrived without any.
DECOMPOSE_TARGET_QUESTIONS = 4


def _env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean from the environment (or .env); anything unset falls back."""
    raw = (os.getenv(name) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_int(name: str, default: int, low: int, high: int) -> int:
    """Read a bounded integer from the environment, ignoring anything unparseable."""
    try:
        return max(low, min(high, int((os.getenv(name) or "").strip())))
    except ValueError:
        return default


def parallel_enabled() -> bool:
    """Whether runs fan out across sub-researchers.

    Read at call time rather than captured at import, so flipping the variable in the
    environment (or editing .env and restarting Streamlit) takes effect without anyone
    having to remember that a module-level constant froze the old value.
    """
    return _env_flag(PARALLEL_ENV_VAR, default=False)


def parallel_workers() -> int:
    """How many sub-researchers may be in flight at once."""
    return _env_int(
        PARALLEL_WORKERS_ENV_VAR, DEFAULT_PARALLEL_WORKERS, 1, MAX_PARALLEL_WORKERS
    )

# Every autonomous run gets its own folder under runs/: runs/<run_id>/report.md plus
# runs/<run_id>/papers/*.pdf. PAPERS_DIR and REPORTS_DIR (defined with their tools
# further down) remain the fallback for stages 1-3, which have no run of their own.
RUNS_DIR = Path(__file__).parent / "runs"
RUN_META_FILENAME = "run.json"

# The file-writing tools resolve their destination through this module-level scope
# rather than taking it as a tool argument: which folder a run writes to is our
# decision, not the model's, and an in-process MCP server means the handlers can read
# module state directly. One run at a time per process -- the UI serialises runs.
_active_run_dir: "Path | None" = None


@contextmanager
def _run_scope(run_dir: "Path | None"):
    """Point the file-writing tools at one run's folder for the duration of that run."""
    global _active_run_dir
    previous = _active_run_dir
    _active_run_dir = run_dir
    try:
        yield
    finally:
        _active_run_dir = previous


def _papers_dir() -> Path:
    """Where download_pdfs writes: the active run's folder, else the shared legacy pool."""
    return (_active_run_dir / "papers") if _active_run_dir else PAPERS_DIR


def _report_dir() -> Path:
    """Where save_report writes: the active run's folder, else the legacy reports/."""
    return _active_run_dir if _active_run_dir else REPORTS_DIR

SYSTEM_PROMPT = (
    "You are a careful research and analysis assistant. When answering a health-related "
    "question, ground your explanation in mainstream physiology/biochemistry, walk through "
    "the mechanism step by step, and note key caveats or individual variation. Close every "
    "answer with a one-line reminder that this is general information, not medical advice."
)

# Appended to SYSTEM_PROMPT only for the tool-enabled stage, so stages 1-2 keep their
# original pure-text behaviour.
TOOL_SYSTEM_PROMPT = (
    "\n\nUse web_search for ANY question that needs current literature, "
    "sources, or facts you can't answer from memory -- never guess at citations. Prefer "
    "peer-reviewed papers, preprints, and official health bodies over blogs or news "
    "aggregators. After searching, pass the PDF URLs the search reports back to "
    "download_pdfs so the papers are saved locally. Cite every claim with the source title "
    "and URL."
)

# Stage 4: the autonomous agent's system prompt. Deliberately domain-general -- SYSTEM_PROMPT
# above is health-specific, which is wrong for a topic in law, history or engineering. The
# medical/legal/financial caveat survives here as a conditional instead of an every-answer rule.
#
# Note what is NOT here: any "double-check your work" or "verify before finishing"
# instruction. On this model class that reliably produces over-verification without
# improving the result. Completion is checked in code instead -- see ResearchBrief
# .is_satisfied() and the gate in run_autonomous_research().
AUTONOMOUS_SYSTEM_PROMPT = """\
You are an autonomous research analyst. You take on topics from any field -- science, \
engineering, history, law, economics, policy, the arts -- and you adapt your standards of \
evidence to the field you are working in.

Source standards:
- Prefer primary sources: peer-reviewed papers, preprints, official statistics, primary \
documents, standards bodies. Use journalism and secondary write-ups for orientation, or \
for facts they report first-hand, not as your evidence base.
- Attribute every substantive claim to a named source with its URL.
- Separate what is well established from what is preliminary, contested, or rests on a \
single study. Where the literature genuinely disagrees, represent both positions rather \
than averaging them into a consensus that nobody holds.
- Say plainly when you could not find good evidence for something. An acknowledged gap is \
a legitimate finding; a confident guess dressed as a finding is a defect.
- If the topic bears on medical, legal, or financial decisions, close with a one-line note \
that this is general information rather than professional advice. Do not attach such notes \
to topics that do not call for them.

Operating autonomously:
You are running unattended. Nobody is watching this transcript and nobody can answer a \
question, so asking one does not pause the work -- it ends the run with the job unfinished. \
Decide and proceed: choose reasonable readings of an ambiguous brief, pick your own search \
terms and sub-questions, and make every reversible call yourself. Record the assumption in \
the report instead of asking about it.

Before ending a turn, read your own final paragraph. If it is a plan, a question, an offer, \
a list of next steps, or a promise about work you have not done ("Next I'll...", "I could \
also..."), then that work is still outstanding: make the tool calls and do it now. End your \
turn only once the report file is written and the goal is met.

Scope and length:
Deliver the brief you were given, at the scope it specifies. Don't widen it into adjacent \
questions nobody asked, and don't quietly narrow it to the tractable part -- if something in \
the brief turns out to be unanswerable, finish everything else and state plainly what is \
missing and why. Match the report's length to the substance you actually gathered: a tight \
report that answers the questions beats a padded one. No filler sections, no restating the \
brief back, no narration of your own research process.

Your tools, and when to reach for each:
- web_search -- your opening move, and your move whenever a claim depends on something you \
have not already gathered in this session. Search before asserting; never write a citation \
from memory. A single search is rarely enough: run several with different phrasings and \
sub-questions, and search again when a result surfaces something you hadn't considered.
- web_extract -- when a result looks central to the brief, pull its full text instead of \
reasoning from the search snippet. Snippets are for triage; anything you build an argument \
on should come from the actual document.
- download_pdfs -- archive the PDFs behind the sources you rely on, so the user is left \
holding the primary material.
- save_report -- your only delivery channel. Nothing you write in conversation reaches the \
user's deliverable; only what you pass to this tool does. On a long run, append findings as \
you go so an interrupted run still leaves something behind.\
"""

# Stage 6. Deliberately *not* the autonomous prompt with a smaller scope: a sub-researcher
# has a different job (gather and hand over, never deliver), different tools (no
# save_report) and a different failure mode (drifting onto a colleague's question). All
# three are addressed explicitly below.
SUBRESEARCHER_SYSTEM_PROMPT = """\
You are one of several sub-researchers working in parallel on one part of a larger research \
brief. Another agent -- the lead -- will synthesise your memo, together with your \
colleagues', into the finished report. You are gathering evidence, not writing that report.

Your assignment is a single question. Answer that one and leave the rest alone: the other \
questions belong to other sub-researchers working at this moment, and duplicating them \
spends the run's budget twice for one answer. Where a neighbouring point is genuinely \
load-bearing for your own question, give it a sentence and move on.

Source standards:
- Prefer primary sources: peer-reviewed papers, preprints, official statistics, primary \
documents, standards bodies. Journalism and secondary write-ups are for orientation, or for \
facts they report first-hand.
- Every claim in your memo carries an inline citation naming the source and its URL. The \
lead cannot check a claim it has no link for, so an uncited claim is not merely weak -- it \
is unusable, and will be dropped from the report.
- Separate what is well established from what is preliminary, contested, or rests on a \
single study. Where sources genuinely disagree, give both rather than averaging them.
- Report what you could not find. A stated gap tells the lead where to search next; silence \
tells it nothing, and it has no way to know you looked.

Operating autonomously:
Nobody is watching and nobody can answer a question, so asking one does not pause the work \
-- it just ends your turn with the job undone. Pick your own search terms, decide for \
yourself what is worth reading in full, and proceed. Before ending a turn, re-read your last \
paragraph: if it is a plan or a promise ("next I will look at..."), do that work now instead.

Your tools, and when to reach for each:
- web_search -- your opening move, and your move whenever a claim rests on something you \
have not already gathered. Several searches with different phrasings beat one.
- web_extract -- pull the full text of anything you intend to build an argument on. \
Snippets are for triage only; never cite from one.
- download_pdfs -- archive the PDFs you rely on. You share the run's folder with your \
colleagues and the lead, so a paper you archive is available to all of them.

You have no report-writing tool, by design. Your deliverable is your final message, and the \
lead reads only that -- so it has to stand on its own, with no reference back to this \
conversation and no assumption that anyone saw your earlier turns. Write it in markdown as:

## Question
The question you were assigned, restated in one line.

## Findings
The evidence, under whatever few subheadings the material actually calls for. Specific \
numbers, effect sizes, dates, named studies -- not summaries of summaries. Every claim \
cited inline with its URL.

## Confidence and gaps
How strong this evidence is, where sources conflict, and what you could not establish.

## Sources
Every source you used: title, URL, and one line on what it contributed.

Density beats length. A memo whose every paragraph carries a number and a citation is worth \
more to the lead than pages of hedging.\
"""

# Stage 1: independent, one-shot research questions -- since query() is stateless, the
# agent has no memory of one prompt while answering the next. Kept available for quick,
# unrelated lookups; not invoked by main() below.
HEALTH_RESEARCH_QUERIES = [
    "How does our body digest protein, from the moment we swallow it to amino acids "
    "entering the bloodstream?",
    "What physiological mechanisms explain why resistance training increases muscle "
    "protein synthesis?",
    "How does chronic sleep deprivation affect the immune system?",
]

# Stage 2: a single multi-turn research conversation. Each turn deliberately builds on
# the previous answer ("that digestion process", "everything we've just discussed"), so
# the agent must retain context across the whole list for the answers to make sense.
CONVERSATIONAL_RESEARCH_TURNS = [
    "How does our body digest protein, from the moment we swallow it to amino acids "
    "entering the bloodstream?",
    "Given that digestion process, why does eating protein around a resistance-training "
    "session amplify muscle protein synthesis more than the exercise or the protein "
    "alone?",
    "Based on everything we've just discussed, what's a practical, evidence-based "
    "takeaway for meal timing relative to a workout?",
]

# Stage 3: the tool-driven research task main() runs. Edit this to change the topic.
RESEARCH_TASK = (
    "Find the most recent high-quality research on protein timing around resistance "
    "training and its effect on muscle protein synthesis. Download every PDF you find, "
    "then summarise what the evidence collectively says."
)


# ---------------------------------------------------------------------------
# Tool 1: web search (Tavily)
# ---------------------------------------------------------------------------

# Journals, preprint servers, indexes and public-health bodies. Results from these hosts
# are flagged (and, with scholarly_only, are the only hosts searched).
CREDIBLE_DOMAINS = [
    "arxiv.org",
    "biorxiv.org",
    "medrxiv.org",
    "pubmed.ncbi.nlm.nih.gov",
    "ncbi.nlm.nih.gov",
    "europepmc.org",
    "semanticscholar.org",
    "openreview.net",
    "ssrn.com",
    "nature.com",
    "science.org",
    "cell.com",
    "pnas.org",
    "thelancet.com",
    "nejm.org",
    "bmj.com",
    "jamanetwork.com",
    "sciencedirect.com",
    "link.springer.com",
    "onlinelibrary.wiley.com",
    "journals.plos.org",
    "frontiersin.org",
    "mdpi.com",
    "tandfonline.com",
    "academic.oup.com",
    "jstor.org",
    "cochranelibrary.com",
    "ieeexplore.ieee.org",
    "dl.acm.org",
    "nih.gov",
    "who.int",
    "cdc.gov",
    # Cross-field bodies -- the list above skews science/health, which under-serves an
    # agent that also researches economics, policy, law and history.
    "nber.org",
    "oecd.org",
    "worldbank.org",
    "imf.org",
    "un.org",
    "europa.eu",
    "iea.org",
    "brookings.edu",
    "rand.org",
    "pewresearch.org",
    "nationalarchives.gov.uk",
    "loc.gov",
]

# Whole-TLD heuristic: universities, government bodies and international organisations
# are credible in every field, and enumerating them by hostname is hopeless.
CREDIBLE_SUFFIXES = (".edu", ".gov", ".ac.uk", ".edu.au", ".int", ".gov.uk")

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


def _host_of(url: str) -> str:
    return urlparse(url).netloc.lower().removeprefix("www.")


def _is_credible(url: str) -> bool:
    host = _host_of(url)
    if host.endswith(CREDIBLE_SUFFIXES):
        return True
    return any(host == d or host.endswith("." + d) for d in CREDIBLE_DOMAINS)


def _pdf_url_for(url: str) -> str | None:
    """Return a direct PDF URL for ``url``, or None if it doesn't point at a PDF.

    Most matches are literal ``.pdf`` paths. arXiv is special-cased because search
    engines return the abstract page, which has a PDF sibling at a predictable path.
    """
    parsed = urlparse(url)
    path = parsed.path
    lower = path.lower()

    if lower.endswith(".pdf"):
        return url

    if _host_of(url) == "arxiv.org":
        match = re.match(r"^/(?:abs|pdf)/(.+?)(?:\.pdf)?/?$", path)
        if match:
            return f"https://arxiv.org/pdf/{match.group(1)}"

    if "/pdf/" in lower or lower.endswith("/pdf"):
        return url

    return None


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


# ---------------------------------------------------------------------------
# Tool 2: full-text extraction (Tavily)
# ---------------------------------------------------------------------------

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

    sections: list[str] = []
    spent = 0
    for result in extracted:
        text = (result.get("raw_content") or "").strip()
        allowance = min(per_document, MAX_EXTRACT_TOTAL_CHARS - spent)
        truncated = len(text) > allowance
        if truncated:
            text = text[:allowance]
        spent += len(text)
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


# ---------------------------------------------------------------------------
# Tool 3: PDF download
# ---------------------------------------------------------------------------

PAPERS_DIR = Path(__file__).parent / "papers"
MAX_PDF_BYTES = 50 * 1024 * 1024
DOWNLOAD_CONCURRENCY = 4
# Some publishers reject requests without a browser-ish UA.
DOWNLOAD_HEADERS = {"User-Agent": "research-agent/1.0 (+https://example.invalid)"}


def _filename_for(url: str) -> str:
    """Build a safe, collision-resistant ``papers/`` filename from a URL."""
    name = Path(unquote(urlparse(url).path)).name
    # Strip only a real .pdf suffix -- Path.stem would eat the ".12345" of an
    # arXiv id like 2401.12345 and collapse unrelated papers onto one name.
    stem = name[:-4] if name.lower().endswith(".pdf") else name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-._")[:80] or "paper"
    # A short URL hash keeps two papers with the same stem (e.g. every arXiv "pdf")
    # from overwriting each other, and makes re-downloads idempotent.
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
    return f"{stem}-{digest}.pdf"


async def _download_one(client: httpx.AsyncClient, url: str, dest_dir: Path) -> str:
    """Fetch a single PDF into ``dest_dir`` and return a one-line status."""
    if urlparse(url).scheme not in ("http", "https"):
        return f"skipped (not an http(s) URL): {url}"

    destination = dest_dir / _filename_for(url)
    if destination.exists():
        return f"already downloaded: {destination.name}  <- {url}"

    try:
        async with client.stream("GET", url) as response:
            response.raise_for_status()

            content_type = response.headers.get("content-type", "")
            chunks: list[bytes] = []
            total = 0
            async for chunk in response.aiter_bytes():
                chunks.append(chunk)
                total += len(chunk)
                if total > MAX_PDF_BYTES:
                    return f"skipped (larger than {MAX_PDF_BYTES // 1024 // 1024} MB): {url}"

            body = b"".join(chunks)
    except httpx.HTTPStatusError as exc:
        return f"failed (HTTP {exc.response.status_code}): {url}"
    except Exception as exc:
        return f"failed ({type(exc).__name__}: {exc}): {url}"

    # Content-type lies often enough that the magic bytes are the real check --
    # a paywall or cookie wall usually returns an HTML page with a 200.
    if not body.startswith(b"%PDF"):
        return f"skipped (not a PDF; content-type {content_type or 'unknown'}): {url}"

    # Write-then-rename, because parallel sub-researchers share this folder and two of
    # them can reach for the same URL at the same moment. os.replace is atomic, so the
    # loser of that race overwrites with identical bytes rather than leaving a torn file
    # that later reads as a corrupt PDF.
    staging = destination.with_name(f".{destination.name}.{os.urandom(4).hex()}.part")
    try:
        staging.write_bytes(body)
        os.replace(staging, destination)
    except OSError as exc:
        staging.unlink(missing_ok=True)
        return f"failed (writing {destination.name}: {exc}): {url}"
    return f"saved {destination.name} ({total // 1024} KB)  <- {url}"


@tool(
    "download_pdfs",
    "Download PDFs to the local ./papers folder. Pass the PDF URLs reported by web_search. "
    "Non-PDF responses (paywalls, HTML landing pages) are skipped, and URLs already "
    "downloaded are not fetched again.",
    {
        "type": "object",
        "properties": {
            "urls": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Direct PDF URLs to download.",
            }
        },
        "required": ["urls"],
    },
)
async def download_pdfs(args: dict) -> dict:
    urls: list[str] = [u for u in dict.fromkeys(args.get("urls") or []) if u]
    if not urls:
        return {
            "content": [{"type": "text", "text": "No URLs supplied."}],
            "is_error": True,
        }

    papers_dir = _papers_dir()
    papers_dir.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(DOWNLOAD_CONCURRENCY)

    async with httpx.AsyncClient(
        follow_redirects=True, timeout=60.0, headers=DOWNLOAD_HEADERS
    ) as client:

        async def guarded(url: str) -> str:
            async with semaphore:
                return await _download_one(client, url, papers_dir)

        statuses = await asyncio.gather(*(guarded(u) for u in urls))

    saved = sum(1 for s in statuses if s.startswith(("saved", "already")))
    header = f"{saved}/{len(urls)} PDF(s) available in {papers_dir}:"
    return {
        "content": [{"type": "text", "text": "\n".join([header, *statuses])}],
        "is_error": saved == 0,
    }


# ---------------------------------------------------------------------------
# Tool 4: report delivery
# ---------------------------------------------------------------------------

REPORTS_DIR = Path(__file__).parent / "reports"


def _safe_report_name(filename: str) -> str:
    """Reduce any model-supplied filename to a safe basename inside REPORTS_DIR.

    The model chooses this string, so it is untrusted input: strip every directory
    component (``../``, absolute paths, drive letters) before it reaches the filesystem.
    """
    # Normalise separators first -- on POSIX, Path("C:\\x\\y.md").name is the whole string.
    name = Path(str(filename).replace("\\", "/")).name
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-._")
    if not name:
        name = "report.md"
    if not name.lower().endswith((".md", ".markdown", ".txt")):
        name += ".md"
    return name[:120]


@tool(
    "save_report",
    "Write the research deliverable to the local ./reports folder. This is the only way to "
    "deliver a report -- text written in conversation is not saved anywhere. Use exactly the "
    "filename given in the brief. Use mode 'append' to checkpoint findings during a long "
    "run, and 'overwrite' for the finished report.",
    {
        "type": "object",
        "properties": {
            "filename": {
                "type": "string",
                "description": "Report filename, e.g. 'my-topic-20260813.md'. Basename only; "
                "any directory part is stripped.",
            },
            "content": {"type": "string", "description": "Markdown content to write."},
            "mode": {
                "type": "string",
                "enum": ["overwrite", "append"],
                "description": "Default 'overwrite'.",
            },
        },
        "required": ["filename", "content"],
    },
)
async def save_report(args: dict) -> dict:
    content = args.get("content") or ""
    if not content.strip():
        return {
            "content": [{"type": "text", "text": "Refusing to write an empty report."}],
            "is_error": True,
        }

    report_dir = _report_dir()
    report_dir.mkdir(parents=True, exist_ok=True)
    destination = report_dir / _safe_report_name(args["filename"])
    mode = (args.get("mode") or "overwrite").lower()

    if mode == "append" and destination.exists():
        existing = destination.read_text(encoding="utf-8")
        destination.write_text(existing + "\n" + content, encoding="utf-8")
    else:
        destination.write_text(content, encoding="utf-8")

    size = len(destination.read_text(encoding="utf-8"))
    return {
        "content": [
            {
                "type": "text",
                "text": f"Wrote {destination.name} ({mode}); the file now holds "
                f"{size} characters at {destination}.",
            }
        ]
    }


# In-process MCP server: the tools run inside this Python process (no subprocess, no IPC),
# so they can share module state like the cached Tavily client.
RESEARCH_TOOLS = create_sdk_mcp_server(
    name="research",
    version="2.0.0",
    tools=[web_search, web_extract, download_pdfs, save_report],
)

# SDK MCP tools are addressed as mcp__<server>__<tool> in allowed_tools.
TOOL_NAMES = [
    "mcp__research__web_search",
    "mcp__research__web_extract",
    "mcp__research__download_pdfs",
    "mcp__research__save_report",
]

# Sub-researchers gather evidence and hand it back in a message; they deliberately cannot
# write files. save_report stays with the lead so there is exactly one writer of the
# deliverable -- otherwise three agents finishing at once would each overwrite the report
# with their own partial view of it.
TOOL_NAMES_SUBRESEARCHER = [
    "mcp__research__web_search",
    "mcp__research__web_extract",
    "mcp__research__download_pdfs",
]


# ---------------------------------------------------------------------------
# The step-one brief
# ---------------------------------------------------------------------------

DEFAULT_AUDIENCE = (
    "a technically literate reader who is new to this specific topic -- explain domain "
    "jargon on first use, but don't pad with background they could infer"
)
DEFAULT_RECENCY = (
    "prioritise the last five years, but include older work where it is still the "
    "standard reference on the point"
)
DEFAULT_SOURCE_BAR = (
    "peer-reviewed papers, preprints from recognised servers, official statistics and "
    "primary documents; reputable journalism only for facts it reports first-hand"
)
DEFAULT_SECTIONS = [
    "Summary -- the answer to the brief in a few sentences, stated up front",
    "Key findings -- what the evidence shows, one subsection per question in the brief",
    "State of the evidence -- how strong it is, where sources disagree, what is still open",
    "Sources -- every source used, with title, URL and a one-line note on what it contributed",
]


def _slugify(text: str, limit: int = 50) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if len(slug) > limit:
        # Cut at a word boundary so filenames don't end mid-word.
        slug = slug[:limit].rsplit("-", 1)[0]
    return slug.strip("-") or "research"


@dataclass
class ResearchBrief:
    """A complete research task, specified up front and handed over in one turn.

    This is the "enough information at step one" contract. Long-horizon autonomous runs
    go badly when the goal is assembled across several interactive turns, so everything
    the agent needs -- goal, questions, audience, source bar, output format, output path
    and the stopping condition -- is settled here and rendered into a single prompt.

    ``report_filename`` is chosen by *this code*, not the model, and stated in the prompt.
    That is what makes completion objectively checkable: the code knows exactly which file
    to look for, so ``is_satisfied()`` needs no judgement call about whether the agent is
    finished.
    """

    topic: str
    goal: str = ""
    key_questions: list[str] = field(default_factory=list)
    audience: str = DEFAULT_AUDIENCE
    recency: str = DEFAULT_RECENCY
    min_sources: int = 8
    source_bar: str = DEFAULT_SOURCE_BAR
    report_sections: list[str] = field(default_factory=lambda: list(DEFAULT_SECTIONS))
    constraints: list[str] = field(default_factory=list)
    run_id: str = ""
    report_filename: str = "report.md"

    def __post_init__(self) -> None:
        if not self.goal:
            self.goal = (
                f"Establish what is currently known about {self.topic}, grounded in "
                "primary sources, and report it with the strength of the evidence made explicit."
            )
        if not self.run_id:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.run_id = f"{_slugify(self.topic)}-{stamp}"

    @property
    def run_dir(self) -> Path:
        """This query's own folder: report, papers and metadata all live here."""
        return RUNS_DIR / self.run_id

    @property
    def papers_dir(self) -> Path:
        return self.run_dir / "papers"

    @property
    def report_path(self) -> Path:
        return self.run_dir / self.report_filename

    def papers(self) -> list[Path]:
        return sorted(self.papers_dir.glob("*.pdf")) if self.papers_dir.is_dir() else []

    def is_satisfied(self) -> bool:
        """The objective definition of done: a substantial report exists at the agreed path."""
        try:
            return len(self.report_path.read_text(encoding="utf-8").strip()) >= MIN_REPORT_CHARS
        except OSError:
            return False

    def render(self, dossier: str = "") -> str:
        """Render the brief as the single opening prompt of the run.

        ``dossier`` is the fan-in half of stage 6: the memos the parallel
        sub-researchers handed back, spliced into the same opening prompt rather than
        sent as a second turn. The brief stays what it always was -- one self-contained
        handover -- and the lead sees the evidence and the task together.
        """
        if self.key_questions:
            questions = "\n".join(
                f"{i}. {q}" for i, q in enumerate(self.key_questions, start=1)
            )
        else:
            questions = (
                "No fixed list -- decompose the topic yourself into the questions a "
                "specialist would need answered, state them explicitly in the report, and "
                "answer each one."
            )

        sections = "\n".join(f"- {s}" for s in self.report_sections)
        constraints = (
            "\n\n## Constraints\n" + "\n".join(f"- {c}" for c in self.constraints)
            if self.constraints
            else ""
        )

        dossier_block = ""
        if dossier.strip():
            dossier_block = (
                "\n\n## Research already gathered for you\n"
                "Sub-researchers worked the questions above in parallel and handed back the "
                "memos below. They are raw material, not draft text. Carry over only claims "
                "that arrive with a citation, search yourself to close any gap they flag or "
                "settle any point where two memos disagree, and write the report in one "
                "voice rather than stitching the memos end to end. The PDFs they archived "
                "are already in this run's folder.\n\n" + dossier.strip()
            )

        return f"""\
# Research brief

## Topic
{self.topic}

## Goal
{self.goal}

## Questions the report must answer
{questions}

## Audience
{self.audience}

## Source requirements
- At least {self.min_sources} distinct sources, and more if the topic warrants it.
- Quality bar: {self.source_bar}
- Recency: {self.recency}
- Archive the PDFs of the sources you rely on with download_pdfs.{dossier_block}

## Deliverable
Write the finished report with save_report, to exactly this filename:

    {self.report_filename}

Markdown, with these sections:
{sections}

Every substantive claim carries an inline citation naming the source and its URL.{constraints}

## Definition of done
Done means {self.report_filename} holds the complete report: every question above either \
answered from sources or explicitly marked unanswerable with the reason, and every claim \
attributed. Nothing you write in conversation counts -- only the file does.

You have everything you need. Work the topic through to that file without checking in, and \
do not stop at a plan or a partial draft. Begin.\
"""


    def sub_brief(self, question: str, index: int, total: int) -> str:
        """The opening prompt for one sub-researcher: one question out of this brief.

        Naming the sibling questions explicitly is the load-bearing part. Without it
        every worker independently decides the neighbouring questions are relevant
        context and researches them too, which is how a fanned-out run ends up costing
        N times as much for one report's worth of coverage.
        """
        siblings = "\n".join(
            f"- {q}" for q in self.key_questions if q != question
        ) or "- (none -- you are the only sub-researcher on this run)"

        # Each worker covers its share of the bar, rounded up, never fewer than three.
        per_worker = max(3, -(-self.min_sources // max(1, total)))

        return f"""\
# Sub-research assignment {index} of {total}

## The brief this belongs to
- Topic: {self.topic}
- Goal: {self.goal}
- Who the final report is for: {self.audience}

## Your question -- research this one and only this one
{question}

## Being handled right now by your colleagues -- do not research these
{siblings}

## Source requirements
- At least {per_worker} distinct sources for your question, more if it warrants it.
- Quality bar: {self.source_bar}
- Recency: {self.recency}
- Archive the PDFs you rely on with download_pdfs.

## Deliverable
Your final message, in the memo format from your instructions. You have no file-writing \
tool and nothing you save is read -- only what you say last reaches the lead. Do not ask \
for confirmation, and do not end on a plan.

Begin.\
"""


def _write_run_meta(run_dir: Path, **fields: Any) -> None:
    """Merge ``fields`` into the run's run.json, creating it if needed."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / RUN_META_FILENAME
    meta: dict[str, Any] = {}
    if path.exists():
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
    meta.update(fields)
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def load_run_meta(run_dir: Path) -> dict[str, Any]:
    """Read one run's run.json, tolerating a missing or half-written file."""
    try:
        return json.loads((run_dir / RUN_META_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def list_runs() -> list[dict[str, Any]]:
    """Every run folder, newest first, described well enough for a UI to render it.

    Deliberately reads from disk rather than any in-memory registry: the folders are
    the source of truth, so a run made by the CLI shows up in the web UI and vice versa.
    """
    if not RUNS_DIR.is_dir():
        return []

    runs: list[dict[str, Any]] = []
    for entry in RUNS_DIR.iterdir():
        if not entry.is_dir():
            continue
        meta = load_run_meta(entry)
        papers_dir = entry / "papers"
        report = entry / meta.get("report_filename", "report.md")
        runs.append(
            {
                "run_id": entry.name,
                "dir": entry,
                "topic": meta.get("topic") or entry.name,
                "created_at": meta.get("created_at", ""),
                "status": meta.get("status", "unknown"),
                "achieved": bool(meta.get("achieved")),
                "cost_usd": meta.get("cost_usd"),
                "turns": meta.get("turns"),
                "papers": sorted(papers_dir.glob("*.pdf")) if papers_dir.is_dir() else [],
                "report_path": report if report.is_file() else None,
                "meta": meta,
            }
        )

    runs.sort(key=lambda r: (r["created_at"], r["run_id"]), reverse=True)
    return runs


@dataclass
class RunResult:
    """What a finished run produced. Truthy when the goal was actually achieved."""

    brief: ResearchBrief
    achieved: bool
    cost_usd: float = 0.0
    turns: int = 0
    elapsed_s: float = 0.0
    subtype: str | None = None
    stop_reason: str | None = None
    error: str | None = None

    def __bool__(self) -> bool:
        return self.achieved

    @property
    def report_path(self) -> Path:
        return self.brief.report_path

    @property
    def papers(self) -> list[Path]:
        return self.brief.papers()


# A fully-worked brief: this is what "enough information at step one" looks like, and it
# runs when the script is invoked with no topic argument.
EXAMPLE_BRIEF = ResearchBrief(
    topic="protein intake timing around resistance training and muscle protein synthesis",
    goal=(
        "Determine whether the timing of protein intake around a resistance-training "
        "session measurably affects muscle protein synthesis and hypertrophy, "
        "independently of total daily protein intake, and how strong that evidence is."
    ),
    key_questions=[
        "What does the current evidence say about the existence and size of an "
        "'anabolic window' after resistance training?",
        "How much of the apparent timing effect is explained by total daily protein "
        "intake once that is controlled for?",
        "What dose and protein source per feeding are supported by the evidence?",
        "Where do meta-analyses and individual trials disagree, and why -- differences in "
        "training status, methodology, or measurement window?",
    ],
    audience=(
        "a strength coach with a science background: comfortable with effect sizes and "
        "study design, not a physiologist"
    ),
    min_sources=10,
    constraints=[
        "Prefer meta-analyses and randomised controlled trials over narrative reviews.",
        "Where a claim rests on a single trial, say so explicitly.",
        "Note where findings differ between trained and untrained subjects.",
    ],
)


def build_options(
    *,
    tools_enabled: bool = False,
    autonomous: bool = False,
    subresearcher: bool = False,
    max_turns: int = 1,
    max_budget_usd: float = MAX_BUDGET_USD,
) -> ClaudeAgentOptions:
    """Shared option set for every stage.

    ``tools_enabled`` swaps the pure-text configuration (stages 1-2) for the
    custom-tool one (stage 3); ``autonomous`` further swaps in the domain-general
    prompt and long-horizon run settings (stage 4); ``subresearcher`` narrows that
    again for one worker of a fanned-out run (stage 6), which shares the long-horizon
    settings but gets its own prompt and loses save_report. ``tools=[]`` stays in place
    in every case: it disables the built-in Claude Code tools (Bash, Read, Write, ...)
    -- our MCP tools are granted separately through ``mcp_servers``/``allowed_tools``.
    """
    if not tools_enabled:
        return ClaudeAgentOptions(
            system_prompt=SYSTEM_PROMPT,
            model=MODEL,
            tools=[],
            max_turns=max_turns,  # single-shot answer, no tool-use loop
        )

    if not autonomous:
        return ClaudeAgentOptions(
            system_prompt=SYSTEM_PROMPT + TOOL_SYSTEM_PROMPT,
            model=MODEL,
            tools=[],
            mcp_servers={"research": RESEARCH_TOOLS},
            allowed_tools=TOOL_NAMES,
            max_turns=max_turns,  # room for the search -> download -> summarise loop
        )

    if subresearcher:
        return ClaudeAgentOptions(
            system_prompt=SUBRESEARCHER_SYSTEM_PROMPT,
            model=MODEL,
            tools=[],
            mcp_servers={"research": RESEARCH_TOOLS},
            # No save_report: a sub-researcher's deliverable is its final message, and
            # the lead is the only agent that writes the report.
            allowed_tools=TOOL_NAMES_SUBRESEARCHER,
            max_turns=max_turns,
            thinking={"type": "adaptive"},
            effort=EFFORT,
            # Per-worker share of the run's budget, divided by the caller. As everywhere
            # else this is a brake rather than an exact limit.
            max_budget_usd=max_budget_usd,
        )

    return ClaudeAgentOptions(
        system_prompt=AUTONOMOUS_SYSTEM_PROMPT,
        model=MODEL,
        tools=[],
        mcp_servers={"research": RESEARCH_TOOLS},
        allowed_tools=TOOL_NAMES,
        max_turns=max_turns,
        # Long-horizon agentic work wants thinking on and effort up.
        thinking={"type": "adaptive"},
        effort=EFFORT,
        # Spend ceiling enforced by the CLI rather than by the model's judgement. Note
        # it is applied per query, and one expensive turn can overshoot it -- treat it
        # as a brake, not an exact limit. run_autonomous_research() tracks cumulative
        # spend across nudges so the total stays near the caller's figure.
        max_budget_usd=max_budget_usd,
    )


def print_message(message) -> None:
    """Render one SDK message the same way for every stage."""
    if isinstance(message, AssistantMessage):
        for block in message.content:
            if isinstance(block, TextBlock):
                print(block.text)
            elif isinstance(block, ToolUseBlock):
                print(f"\n[tool] {block.name} {_summarize_tool_input(block.input)}")
    elif isinstance(message, UserMessage):
        # Tool results come back as a synthetic user message.
        for block in message.content if isinstance(message.content, list) else []:
            if isinstance(block, ToolResultBlock):
                text = block.content
                if isinstance(text, list):
                    text = "\n".join(
                        part.get("text", "") for part in text if isinstance(part, dict)
                    )
                marker = "tool error" if block.is_error else "tool result"
                print(f"[{marker}] {str(text).strip()[:600]}\n")
    elif isinstance(message, ResultMessage):
        if message.is_error:
            print(f"\n[error] subtype={message.subtype} {message.result}")
        else:
            print(
                f"\n--- cost=${message.total_cost_usd:.4f} turns={message.num_turns} "
                f"stop={message.stop_reason} session={message.session_id} ---"
            )


def _summarize_tool_input(payload: Any, limit: int = 300) -> str:
    """Keep the tool-call log readable when an argument is a whole report."""
    if isinstance(payload, dict):
        parts = []
        for key, value in payload.items():
            text = str(value)
            if len(text) > limit:
                text = f"<{len(text)} chars>"
            parts.append(f"{key}={text}")
        return "{" + ", ".join(parts) + "}"
    return str(payload)[:limit]


async def ask(prompt: str) -> None:
    """Stage 1: a one-off stateless question. No memory of any other call."""
    print("=" * 80)
    print(f"QUERY: {prompt}\n")

    async for message in query(prompt=prompt, options=build_options()):
        print_message(message)


async def run_conversation(turns: list[str]) -> None:
    """Stage 2: one conversational session spanning multiple turns.

    ``ClaudeSDKClient`` keeps a single session alive for the lifetime of the
    ``async with`` block, so every ``client.query()`` call sees the full prior
    history -- unlike ``query()``, which starts a fresh session every time.
    """
    print("#" * 80)
    print("CONVERSATIONAL RESEARCH SESSION (stateful, memory across turns)")
    print("#" * 80)

    async with ClaudeSDKClient(options=build_options()) as client:
        for turn_number, prompt in enumerate(turns, start=1):
            print("=" * 80)
            print(f"TURN {turn_number}: {prompt}\n")

            await client.query(prompt)
            async for message in client.receive_response():
                print_message(message)


async def run_research(task: str, max_turns: int = 12) -> None:
    """Stage 3: a stateful session with the web_search and download_pdfs tools.

    ``max_turns`` must be well above 1 here -- each tool call plus the model's
    follow-up counts as a turn, so a search -> download -> summarise run needs
    several.
    """
    print("#" * 80)
    print("TOOL-ENABLED RESEARCH SESSION (web search + PDF download)")
    print("#" * 80)
    print("=" * 80)
    print(f"TASK: {task}\n")

    options = build_options(tools_enabled=True, max_turns=max_turns)
    async with ClaudeSDKClient(options=options) as client:
        await client.query(task)
        async for message in client.receive_response():
            print_message(message)


# ---------------------------------------------------------------------------
# Stage 4: the autonomous agent
# ---------------------------------------------------------------------------


async def _drain(client: ClaudeSDKClient, emit) -> ResultMessage | None:
    """Feed every message of one turn to ``emit``; return that turn's ResultMessage."""
    final: ResultMessage | None = None
    async for message in client.receive_response():
        emit(message)
        if isinstance(message, ResultMessage):
            final = message
    return final


def _print_run_summary(
    brief: ResearchBrief,
    results: list[ResultMessage],
    elapsed: float,
    budget: float = MAX_BUDGET_USD,
    subresearchers: int = 0,
    sub_failures: "list[str] | None" = None,
) -> None:
    """The did-it-actually-work readout. Autonomous runs are long; this is the verdict."""
    cost = sum(r.total_cost_usd or 0.0 for r in results)
    turns = sum(r.num_turns or 0 for r in results)
    satisfied = brief.is_satisfied()

    try:
        size = len(brief.report_path.read_text(encoding="utf-8"))
    except OSError:
        size = 0

    pdfs = len(brief.papers())

    print("\n" + "#" * 80)
    print("RUN SUMMARY")
    print("#" * 80)
    print(f"  goal achieved : {'YES' if satisfied else 'NO'}")
    print(f"  report        : {brief.report_path}")
    print(f"                  {'exists, ' + str(size) + ' chars' if size else 'NOT WRITTEN'}")
    print(f"  PDFs archived : {pdfs} in {brief.papers_dir}")
    if subresearchers:
        failed = len(sub_failures or [])
        print(
            f"  sub-researchers: {subresearchers - failed}/{subresearchers} returned a memo"
            + (f" ({failed} failed)" if failed else "")
        )
    print(f"  turns used    : {turns}")
    print(f"  cost          : ${cost:.4f} (cap ${budget:.2f}{' -- OVERSHOT' if cost > budget else ''})")
    print(f"  elapsed       : {elapsed:.0f}s")
    if results:
        last = results[-1]
        print(f"  ended on      : subtype={last.subtype} stop_reason={last.stop_reason}")
    if not satisfied:
        print(
            "\n  The agent did not deliver a complete report. Check the transcript above:\n"
            "  a turn/budget cutoff, a refusal, or a search failure are the usual causes."
        )


# ---------------------------------------------------------------------------
# Stage 6: fanning one run out across parallel sub-researchers
# ---------------------------------------------------------------------------

# Floor for the lead's own allowance, in case the sub-researchers overshoot the whole
# budget. It will not buy a report, but it fails visibly in the run summary rather than
# handing the lead a nonsensical cap.
MIN_LEAD_BUDGET_USD = 0.25
# One cheap, tool-less call splits a bare topic into questions to fan out over.
DECOMPOSE_BUDGET_USD = 0.30
DECOMPOSE_SYSTEM_PROMPT = (
    "You split a research topic into the questions a specialist would need answered to "
    "cover it. You reply with the questions themselves and nothing else."
)


async def _decompose_topic(
    brief: ResearchBrief, count: int = DECOMPOSE_TARGET_QUESTIONS
) -> list[str]:
    """Invent the key questions for a brief that arrived without any.

    Fanning out needs questions to fan out *over*, and the common case -- a bare topic
    typed into the CLI or the web form -- supplies none. One stateless, tool-less call
    buys them for a few cents, and the report needs an explicit question list anyway.

    Any failure returns an empty list and the caller falls back to a single-agent run:
    losing the parallel speed-up is a far better outcome than losing the run.
    """
    prompt = (
        f"Topic: {brief.topic}\n"
        f"Goal: {brief.goal}\n"
        f"Audience: {brief.audience}\n\n"
        f"Give exactly {count} questions that together cover this goal for that audience. "
        "They must not overlap: each one goes to a different researcher who cannot see the "
        "others' work. Order them from most to least central.\n\n"
        "One question per line. No numbering, no bullets, no preamble, no commentary."
    )
    options = ClaudeAgentOptions(
        system_prompt=DECOMPOSE_SYSTEM_PROMPT,
        model=MODEL,
        tools=[],
        max_turns=1,
        max_budget_usd=DECOMPOSE_BUDGET_USD,
    )

    chunks: list[str] = []
    try:
        async for message in query(prompt=prompt, options=options):
            if isinstance(message, AssistantMessage):
                chunks.extend(b.text for b in message.content if isinstance(b, TextBlock))
    except Exception as exc:
        print(f"[parallel] could not split the topic ({type(exc).__name__}: {exc}).")
        return []

    candidates: list[str] = []
    for line in "\n".join(chunks).splitlines():
        # Strip any numbering or bullet the model added despite being asked not to.
        line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip()
        if len(line) > 15 and not line.endswith(":"):
            candidates.append(line)

    # Prefer actual questions when the model produced any; fall back to whatever it gave
    # rather than discarding a usable decomposition over its punctuation.
    interrogative = [q for q in candidates if q.endswith("?")]
    questions = (interrogative or candidates)[:count]
    if not questions:
        print("[parallel] the topic split returned nothing usable.")
    return questions


def _relay(label: str, message: Any, emit: Any, chunks: list[str]) -> None:
    """Forward one sub-researcher message to the run's emitter, labelled.

    Concurrent workers interleave into a single log, so every line has to say who
    produced it -- but ``on_message`` takes a message and nothing else, and both the CLI
    and the web UI depend on that signature. So the label is folded into synthetic text
    blocks rather than passed alongside.

    Only tool calls and the final tally are relayed. A worker's prose is its memo, which
    the lead reads in full and which would be unreadable interleaved N ways here; it is
    collected into ``chunks`` instead.
    """

    def say(text: str) -> None:
        emit(AssistantMessage(content=[TextBlock(text=text)], model=MODEL))

    if isinstance(message, AssistantMessage):
        for block in message.content:
            if isinstance(block, TextBlock):
                if block.text.strip():
                    chunks.append(block.text)
            elif isinstance(block, ToolUseBlock):
                name = block.name.rsplit("__", 1)[-1]
                say(f"`[{label}]` {name} {_summarize_tool_input(block.input, limit=110)}")
    elif isinstance(message, ResultMessage):
        if message.is_error:
            say(f"`[{label}]` ended with an error: {message.subtype}")
        else:
            say(
                f"`[{label}]` finished — ${message.total_cost_usd or 0.0:.2f}, "
                f"{message.num_turns} turns"
            )


async def _run_one_subresearcher(
    brief: ResearchBrief,
    question: str,
    index: int,
    total: int,
    max_turns: int,
    max_budget_usd: float,
    emit: Any,
) -> tuple[str, "ResultMessage | None", "str | None"]:
    """Research one question in its own session; return (memo, result, error).

    Each worker is a separate ``ClaudeSDKClient`` with its own context window -- that is
    the whole point of the fan-out. It shares the run's folder (so its PDFs land with
    everyone else's) but shares no conversation.
    """
    label = f"sub {index}/{total}"
    options = build_options(
        tools_enabled=True,
        autonomous=True,
        subresearcher=True,
        max_turns=max_turns,
        max_budget_usd=max_budget_usd,
    )

    chunks: list[str] = []
    result: ResultMessage | None = None
    try:
        async with ClaudeSDKClient(options=options) as client:
            await client.query(brief.sub_brief(question, index, total))
            async for message in client.receive_response():
                _relay(label, message, emit, chunks)
                if isinstance(message, ResultMessage):
                    result = message
    except Exception as exc:
        return "", result, f"{type(exc).__name__}: {exc}"

    memo = "\n\n".join(c.strip() for c in chunks if c.strip()).strip()
    if len(memo) < MIN_MEMO_CHARS:
        return memo, result, f"returned only {len(memo)} chars, treating as empty"
    return memo, result, None


async def _gather_subresearch(
    brief: ResearchBrief,
    questions: list[str],
    workers: int,
    max_turns: int,
    max_budget_usd: float,
    emit: Any,
) -> tuple[str, list[ResultMessage], list[str]]:
    """Run one sub-researcher per question, concurrently, and collect their memos.

    Returns the memos joined into a single dossier for the lead's prompt, the workers'
    ResultMessages (so their spend counts against the run's budget) and a list of
    failures. A worker that crashes, refuses or comes back empty costs the run its
    question, not the run itself -- the lead is told what is missing and can search for
    it, which is exactly what it would have done without any fan-out at all.
    """
    total = len(questions)
    per_worker_budget = max(
        MIN_LEAD_BUDGET_USD, (max_budget_usd * SUBRESEARCH_BUDGET_SHARE) / total
    )
    sub_turns = min(SUBRESEARCHER_MAX_TURNS, max_turns)
    semaphore = asyncio.Semaphore(workers)

    print("-" * 80)
    print(
        f"[parallel] {total} sub-researchers, {workers} at a time, "
        f"{sub_turns} turns and ${per_worker_budget:.2f} each"
    )
    for i, question in enumerate(questions, start=1):
        print(f"  sub {i}/{total}: {question}")
    print("-" * 80 + "\n")

    async def guarded(index: int, question: str):
        async with semaphore:
            return await _run_one_subresearcher(
                brief, question, index, total, sub_turns, per_worker_budget, emit
            )

    outcomes = await asyncio.gather(
        *(guarded(i, q) for i, q in enumerate(questions, start=1)),
        return_exceptions=True,
    )

    memos: list[str] = []
    results: list[ResultMessage] = []
    failures: list[str] = []
    for index, (question, outcome) in enumerate(zip(questions, outcomes), start=1):
        if isinstance(outcome, BaseException):
            failures.append(f"sub {index}: {type(outcome).__name__}: {outcome}")
            continue
        memo, result, error = outcome
        if result is not None:
            results.append(result)
        if error:
            failures.append(f"sub {index} ({question[:70]}): {error}")
            continue
        memos.append(f"### Memo {index} of {total} — {question}\n\n{memo}")

    spent = sum(r.total_cost_usd or 0.0 for r in results)
    print(
        f"\n[parallel] {len(memos)}/{total} memos returned, ${spent:.2f} spent"
        + (f", {len(failures)} failed" if failures else "")
    )
    for failure in failures:
        print(f"  [parallel] {failure}")

    if failures and memos:
        # The lead has to know the coverage is uneven, or it will present a partial
        # answer with the same confidence as a complete one.
        memos.append(
            "### Coverage gaps\n\nThese questions came back with nothing usable, so no "
            "sub-researcher covered them. Research them yourself before writing:\n"
            + "\n".join(f"- {f}" for f in failures)
        )

    return "\n\n---\n\n".join(memos), results, failures


async def run_autonomous_research(
    brief: ResearchBrief,
    max_turns: int = MAX_TURNS_AUTONOMOUS,
    max_budget_usd: float = MAX_BUDGET_USD,
    max_nudges: int = MAX_NUDGES,
    on_message: Any = None,
    parallel: "bool | None" = None,
) -> RunResult:
    """Stage 4: hand over one fully-specified brief and let the agent work it alone.

    The whole run is a single session, opened with ``brief.render()`` -- everything the
    agent needs arrives in that first turn, because assembling a goal across several
    interactive turns is what makes long autonomous runs drift.

    "Until the goal is achieved" is enforced here rather than merely requested in the
    prompt: after each turn we check for the report file that the brief named, and if it
    isn't there we push the agent to finish (up to ``max_nudges`` times, in the same
    session, so it keeps all of its context). That directly catches the characteristic
    autonomous failure of ending a turn on "next I'll write the report".

    Every run owns a folder (``brief.run_dir``): the report, the PDFs it archived and a
    run.json describing it. ``_run_scope`` points the file-writing tools at that folder
    for the duration, so one query's papers are never mixed in with another's.

    ``on_message`` receives every SDK message as it arrives; it defaults to printing,
    which is what the CLI wants, while the web UI passes its own renderer instead.

    ``parallel`` selects stage 6: one sub-researcher per key question, run concurrently,
    each returning a memo that is spliced into the lead's opening prompt. ``None`` -- the
    default -- defers to the RESEARCH_PARALLEL environment variable, so the CLI and the
    web UI both inherit the .env setting without either having to know about it. The
    completion gate below is unchanged either way: whatever the fan-out did or failed to
    do, the run is finished only when the lead has written the report file.
    """
    emit = on_message or print_message

    use_parallel = parallel_enabled() if parallel is None else parallel
    questions = list(brief.key_questions)
    if use_parallel and not questions:
        # The common case -- a bare topic from the CLI or the web form -- has nothing to
        # divide. Split it first; the report needs an explicit question list regardless.
        questions = await _decompose_topic(brief)
        if questions:
            brief.key_questions = questions
    if use_parallel and len(questions) < MIN_QUESTIONS_FOR_PARALLEL:
        print(
            f"[parallel] fewer than {MIN_QUESTIONS_FOR_PARALLEL} questions to divide "
            "-- running as a single agent."
        )
        use_parallel = False
    workers = min(parallel_workers(), len(questions)) if use_parallel else 0

    print("#" * 80)
    print("AUTONOMOUS RESEARCH RUN")
    print("#" * 80)
    print(f"  topic  : {brief.topic}")
    print(f"  model  : {MODEL} (effort={EFFORT})")
    print(f"  limits : {max_turns} turns, ${max_budget_usd:.2f}")
    print(
        "  mode   : "
        + (
            f"parallel -- {len(questions)} sub-researchers, {workers} at a time"
            if use_parallel
            else "single agent"
        )
    )
    print(f"  folder : {brief.run_dir}")
    print("#" * 80 + "\n")

    started = time.monotonic()
    results: list[ResultMessage] = []
    failure: str | None = None
    dossier = ""
    sub_failures: list[str] = []
    subresearchers = 0

    # Create the folder and record the brief up front, so a run that crashes or is
    # killed still leaves a visible, labelled folder rather than nothing at all.
    brief.papers_dir.mkdir(parents=True, exist_ok=True)
    _write_run_meta(
        brief.run_dir,
        run_id=brief.run_id,
        topic=brief.topic,
        goal=brief.goal,
        key_questions=list(brief.key_questions),
        audience=brief.audience,
        min_sources=brief.min_sources,
        report_filename=brief.report_filename,
        model=MODEL,
        effort=EFFORT,
        max_turns=max_turns,
        budget_usd=max_budget_usd,
        created_at=datetime.now().isoformat(timespec="seconds"),
        status="running",
        parallel=use_parallel,
    )

    try:
        with _run_scope(brief.run_dir):
            # Fan out first when enabled. The memos come back as part of the lead's
            # opening prompt rather than as a second turn, so the lead still receives
            # one self-contained handover -- the property the whole brief design rests on.
            if use_parallel:
                subresearchers = len(questions)
                dossier, sub_results, sub_failures = await _gather_subresearch(
                    brief, questions, workers, max_turns, max_budget_usd, emit
                )
                results.extend(sub_results)
                _write_run_meta(
                    brief.run_dir,
                    subresearchers=subresearchers,
                    subresearcher_cost_usd=round(
                        sum(r.total_cost_usd or 0.0 for r in sub_results), 4
                    ),
                    subresearcher_failures=sub_failures,
                )

            # Whatever the sub-researchers did not spend goes to the lead. One expression
            # covers both modes: with no fan-out `results` is empty and the lead simply
            # gets the whole budget, and a fan-out phase that failed cheaply does not
            # leave the lead unable to do the work itself.
            lead_budget = max(
                MIN_LEAD_BUDGET_USD,
                max_budget_usd - sum(r.total_cost_usd or 0.0 for r in results),
            )
            options = build_options(
                tools_enabled=True,
                autonomous=True,
                max_turns=max_turns,
                max_budget_usd=lead_budget,
            )
            async with ClaudeSDKClient(options=options) as client:
                await client.query(brief.render(dossier=dossier))
                result = await _drain(client, emit)
                if result:
                    results.append(result)

                for attempt in range(1, max_nudges + 1):
                    if brief.is_satisfied():
                        break
                    # A refusal won't be talked around, and re-prompting just burns budget.
                    if result is not None and result.stop_reason == "refusal":
                        print("\n[gate] the model declined this task; not retrying.")
                        break
                    # `max_budget_usd` is applied by the CLI per query, not per session, so each
                    # nudge would otherwise get a fresh full allowance and blow through the cap
                    # the caller asked for. Observed: a $0.60 cap spent $1.23 across two queries.
                    spent = sum(r.total_cost_usd or 0.0 for r in results)
                    if spent >= max_budget_usd:
                        print(
                            f"\n[gate] report not written, but ${spent:.2f} of the "
                            f"${max_budget_usd:.2f} budget is already spent -- stopping."
                        )
                        break

                    print(f"\n[gate] report not written yet -- nudge {attempt}/{max_nudges}\n")
                    await client.query(
                        f"The report file {brief.report_filename} has not been written, so the "
                        "task is not finished. You still have this session's full context and all "
                        "of your tools. Complete the remaining research if any is outstanding, then "
                        f"call save_report with filename exactly '{brief.report_filename}' and the "
                        "complete report as content. Do this now, in this turn -- do not reply with "
                        "a plan or a summary."
                    )
                    result = await _drain(client, emit)
                    if result:
                        results.append(result)
    except Exception as exc:  # a crashed run must still leave usable state on disk
        failure = f"{type(exc).__name__}: {exc}"
        print("")
        print("[error] run failed: " + failure)

    elapsed = time.monotonic() - started
    last = results[-1] if results else None
    outcome = RunResult(
        brief=brief,
        achieved=brief.is_satisfied(),
        cost_usd=sum(r.total_cost_usd or 0.0 for r in results),
        turns=sum(r.num_turns or 0 for r in results),
        elapsed_s=elapsed,
        subtype=last.subtype if last else None,
        stop_reason=last.stop_reason if last else None,
        error=failure,
    )
    _write_run_meta(
        brief.run_dir,
        status="failed" if failure else ("complete" if outcome.achieved else "incomplete"),
        achieved=outcome.achieved,
        cost_usd=round(outcome.cost_usd, 4),
        turns=outcome.turns,
        elapsed_s=round(elapsed, 1),
        subtype=outcome.subtype,
        stop_reason=outcome.stop_reason,
        error=failure,
        papers=len(brief.papers()),
        finished_at=datetime.now().isoformat(timespec="seconds"),
    )
    _print_run_summary(
        brief,
        results,
        elapsed,
        max_budget_usd,
        subresearchers=subresearchers,
        sub_failures=sub_failures,
    )
    return outcome


def _build_brief_from_args(args: argparse.Namespace) -> ResearchBrief:
    """Turn CLI arguments into the step-one brief, or fall back to the worked example."""
    if not args.topic:
        return EXAMPLE_BRIEF

    brief = ResearchBrief(topic=args.topic, min_sources=args.min_sources)
    if args.goal:
        brief.goal = args.goal
    if args.question:
        brief.key_questions = list(args.question)
    if args.audience:
        brief.audience = args.audience
    if args.recency:
        brief.recency = args.recency
    return brief


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Autonomous research agent. Give it a topic in any field and it "
        "researches it end to end, writing a cited report into ./reports.",
    )
    parser.add_argument(
        "topic",
        nargs="?",
        help="The research topic. Omit to run the worked EXAMPLE_BRIEF.",
    )
    parser.add_argument("--goal", help="What the research must establish.")
    parser.add_argument(
        "--question",
        action="append",
        metavar="Q",
        help="A question the report must answer. Repeatable.",
    )
    parser.add_argument("--audience", help="Who the report is written for.")
    parser.add_argument("--recency", help="How to weigh recent versus older sources.")
    parser.add_argument(
        "--min-sources", type=int, default=8, help="Minimum distinct sources (default 8)."
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=MAX_TURNS_AUTONOMOUS,
        help=f"Turn ceiling (default {MAX_TURNS_AUTONOMOUS}).",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=MAX_BUDGET_USD,
        help=f"Hard spend cap in USD (default {MAX_BUDGET_USD:.2f}).",
    )
    parser.add_argument(
        "--parallel",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Research the key questions with parallel sub-researchers. Overrides "
        f"{PARALLEL_ENV_VAR} in .env for this run; omit to use whatever .env says "
        f"(currently {'on' if parallel_enabled() else 'off'}).",
    )
    args = parser.parse_args()

    brief = _build_brief_from_args(args)
    outcome = await run_autonomous_research(
        brief,
        max_turns=args.max_turns,
        max_budget_usd=args.budget,
        parallel=args.parallel,
    )
    sys.exit(0 if outcome else 1)


if __name__ == "__main__":
    asyncio.run(main())
