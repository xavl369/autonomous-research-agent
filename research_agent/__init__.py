"""Research/analysis agent built on the Claude Agent SDK.

The package is organised by responsibility, so that changing one thing means opening one
file:

    config      tunable constants and the environment switches over them
    prompts     every system prompt
    briefs      the ResearchBrief -- the whole task, specified up front
    workspace   where artefacts land, and the run.json bookkeeping
    provenance  tracing a report's citations back to what the tools retrieved
    messaging   how messages reach a watcher (sinks)
    profiles    one agent profile per role the agent can play
    account     signing in and out of the Claude account the agent runs with
    background  running the agent in its own thread, for the web page
    tools/      the four custom tools and the in-process MCP server
    pipeline/   running a brief: strategies, the completion gate, the summary
    legacy      stages 1-3, kept as baselines
    cli         argument parsing

This module is the public surface. It re-exports what callers actually use, so importing
``research_agent`` gives the same names it always did regardless of how the internals are
laid out -- which is what lets app.py stay unchanged.

The stages, all still callable:

    ask()                      stage 1 -- stateless, one question at a time
    run_conversation()         stage 2 -- one session, memory across turns
    run_research()             stage 3 -- adds the custom tools
    run_autonomous_research()  stage 4 -- the autonomous agent, and what main() runs
                               stage 6 -- with parallel=True, fans out to sub-researchers

Run:
    python -m research_agent                    # the worked EXAMPLE_BRIEF
    python -m research_agent "your topic here"  # any field
"""

import sys
from pathlib import Path

from dotenv import load_dotenv

# Read .env next to the project root into the environment. Real environment variables win
# over .env values, so an already-exported key isn't clobbered. Done at package import so
# that every entry point -- CLI, Streamlit, a test -- gets it without having to remember.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

if hasattr(sys.stdout, "reconfigure"):  # pragma: no cover - stdout may be a pipe in tests
    sys.stdout.reconfigure(encoding="utf-8")

from . import account, background  # noqa: E402
from .briefs import (  # noqa: E402
    DEFAULT_AUDIENCE,
    DEFAULT_RECENCY,
    DEFAULT_SECTIONS,
    DEFAULT_SOURCE_BAR,
    EXAMPLE_BRIEF,
    ResearchBrief,
)
from .config import (  # noqa: E402
    EFFORT,
    MAX_BUDGET_USD,
    MAX_NUDGES,
    MAX_TURNS_AUTONOMOUS,
    MIN_REPORT_CHARS,
    MAX_PARALLEL_WORKERS,
    MODEL,
    MODEL_ENV_VAR,
    MODELS,
    PAPERS_DIR,
    PARALLEL_ENV_VAR,
    PARALLEL_WORKERS_ENV_VAR,
    REPORTS_DIR,
    RUNS_DIR,
    WORKER_MODEL_ENV_VAR,
    default_model,
    default_worker_model,
    model_label,
    parallel_enabled,
    parallel_workers,
)
from .legacy import (  # noqa: E402
    CONVERSATIONAL_RESEARCH_TURNS,
    HEALTH_RESEARCH_QUERIES,
    RESEARCH_TASK,
    ask,
    run_conversation,
    run_research,
)
from .messaging import print_message  # noqa: E402
from .pipeline.runner import RunResult, run_autonomous_research  # noqa: E402
from .provenance import CitationAudit, audit_citations  # noqa: E402
from .profiles import (  # noqa: E402
    CONVERSATIONALIST,
    LEAD,
    SUBRESEARCHER,
    TOOL_ASSISTED,
    AgentProfile,
    build_options,
)
from .prompts import (  # noqa: E402
    AUTONOMOUS_SYSTEM_PROMPT,
    SUBRESEARCHER_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    TOOL_SYSTEM_PROMPT,
)
from .tools import (  # noqa: E402
    RESEARCH_TOOLS,
    TOOL_NAMES,
    TOOL_NAMES_SUBRESEARCHER,
    download_pdfs,
    save_report,
    web_extract,
    web_search,
)
from .workspace import delete_run, list_runs, load_run_meta  # noqa: E402

__all__ = [
    # briefs
    "ResearchBrief",
    "EXAMPLE_BRIEF",
    "DEFAULT_AUDIENCE",
    "DEFAULT_RECENCY",
    "DEFAULT_SECTIONS",
    "DEFAULT_SOURCE_BAR",
    # running
    "run_autonomous_research",
    "RunResult",
    "ask",
    "run_conversation",
    "run_research",
    "HEALTH_RESEARCH_QUERIES",
    "CONVERSATIONAL_RESEARCH_TURNS",
    "RESEARCH_TASK",
    # runs on disk
    "list_runs",
    "delete_run",
    "load_run_meta",
    "background",
    "RUNS_DIR",
    "PAPERS_DIR",
    "REPORTS_DIR",
    # the Claude account the agent runs with
    "account",
    # citation provenance
    "audit_citations",
    "CitationAudit",
    # configuration
    "MODEL",
    "MODELS",
    "MODEL_ENV_VAR",
    "WORKER_MODEL_ENV_VAR",
    "default_model",
    "default_worker_model",
    "model_label",
    "EFFORT",
    "MAX_TURNS_AUTONOMOUS",
    "MAX_BUDGET_USD",
    "MAX_NUDGES",
    "MAX_PARALLEL_WORKERS",
    "MIN_REPORT_CHARS",
    "PARALLEL_ENV_VAR",
    "PARALLEL_WORKERS_ENV_VAR",
    "parallel_enabled",
    "parallel_workers",
    # agent configuration
    "AgentProfile",
    "CONVERSATIONALIST",
    "TOOL_ASSISTED",
    "LEAD",
    "SUBRESEARCHER",
    "build_options",
    # prompts
    "SYSTEM_PROMPT",
    "TOOL_SYSTEM_PROMPT",
    "AUTONOMOUS_SYSTEM_PROMPT",
    "SUBRESEARCHER_SYSTEM_PROMPT",
    # tools
    "RESEARCH_TOOLS",
    "TOOL_NAMES",
    "TOOL_NAMES_SUBRESEARCHER",
    "web_search",
    "web_extract",
    "download_pdfs",
    "save_report",
    # messaging
    "print_message",
]
