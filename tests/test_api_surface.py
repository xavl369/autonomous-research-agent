"""The package's public surface.

``research_agent/__init__.py`` is a facade: callers import from the package and stay
insulated from how the modules are arranged. That only holds if the facade is maintained,
so the contract is asserted rather than assumed — this is the test that fails when someone
moves a name that ``app.py`` depends on.
"""

import importlib

import pytest

import research_agent


# Everything app.py, the CLI and the README reach for by name.
PUBLIC = [
    "ResearchBrief", "EXAMPLE_BRIEF", "RunResult",
    "run_autonomous_research", "ask", "run_conversation", "run_research",
    "list_runs", "delete_run", "load_run_meta", "print_message", "build_options",
    "audit_citations", "CitationAudit",
    "parallel_enabled", "parallel_workers",
    "MODELS", "MODEL_ENV_VAR", "MAX_PARALLEL_WORKERS", "default_model", "model_label",
    "WORKER_MODEL_ENV_VAR", "default_worker_model",
    "account",
    "MODEL", "EFFORT", "MAX_TURNS_AUTONOMOUS", "MAX_BUDGET_USD", "MAX_NUDGES",
    "MIN_REPORT_CHARS", "PARALLEL_ENV_VAR", "PARALLEL_WORKERS_ENV_VAR",
    "RUNS_DIR", "PAPERS_DIR", "REPORTS_DIR",
    "RESEARCH_TOOLS", "TOOL_NAMES", "TOOL_NAMES_SUBRESEARCHER",
    "web_search", "web_extract", "download_pdfs", "save_report",
    "SYSTEM_PROMPT", "TOOL_SYSTEM_PROMPT", "AUTONOMOUS_SYSTEM_PROMPT",
    "SUBRESEARCHER_SYSTEM_PROMPT",
    "AgentProfile", "CONVERSATIONALIST", "TOOL_ASSISTED", "LEAD", "SUBRESEARCHER",
]

# Internal tuning constants deliberately left off the facade: their address is the module
# that owns them, which is the point of the split.
OWNED = {
    "research_agent.config": [
        "DECOMPOSE_BUDGET_USD", "DECOMPOSE_TARGET_QUESTIONS", "DEFAULT_PARALLEL_WORKERS",
        "DOWNLOAD_CONCURRENCY", "DOWNLOAD_HEADERS", "MAX_PARALLEL_WORKERS", "MAX_PDF_BYTES",
        "MIN_LEAD_BUDGET_USD", "MIN_MEMO_CHARS", "MIN_QUESTIONS_FOR_PARALLEL",
        "RUN_META_FILENAME", "SUBRESEARCHER_MAX_TURNS", "SUBRESEARCH_BUDGET_SHARE",
        "MAX_CITATION_NUDGES", "SOURCES_FILENAME",
    ],
    "research_agent.prompts": ["DECOMPOSE_SYSTEM_PROMPT"],
    "research_agent.tools.credibility": ["CREDIBLE_DOMAINS", "CREDIBLE_SUFFIXES"],
    "research_agent.tools.search": ["WEB_SEARCH_SCHEMA"],
    "research_agent.tools.extract": [
        "MAX_EXTRACT_CHARS", "MAX_EXTRACT_TOTAL_CHARS", "MAX_EXTRACT_URLS",
        "MIN_EXTRACT_CHARS",
    ],
}


@pytest.mark.parametrize("name", PUBLIC)
def test_the_facade_exports_what_callers_use(name):
    assert hasattr(research_agent, name), f"{name} vanished from the package facade"


@pytest.mark.parametrize("name", PUBLIC)
def test_everything_public_is_declared_in_dunder_all(name):
    assert name in research_agent.__all__


@pytest.mark.parametrize(
    "module,name",
    [(m, n) for m, names in OWNED.items() for n in names],
)
def test_internal_constants_live_with_the_code_that_uses_them(module, name):
    assert hasattr(importlib.import_module(module), name)


def test_dunder_all_has_no_dangling_names():
    missing = [n for n in research_agent.__all__ if not hasattr(research_agent, n)]
    assert missing == []


@pytest.mark.parametrize(
    "module",
    ["account", "config", "prompts", "briefs", "workspace", "provenance", "messaging", "profiles",
     "legacy",
     "cli", "tools", "tools.credibility", "tools.search", "tools.extract",
     "tools.downloads", "tools.reports", "pipeline", "pipeline.gate",
     "pipeline.summary", "pipeline.strategies", "pipeline.decompose", "pipeline.runner"],
)
def test_every_module_imports_on_its_own(module):
    """A module that only works when imported in a particular order is a latent cycle."""
    importlib.import_module(f"research_agent.{module}")
