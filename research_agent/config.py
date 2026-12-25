"""Tunable constants and the environment switches that override them.

Everything here is a policy decision rather than a mechanism: model, effort, the ceilings
that keep a long-horizon run bounded, and where artefacts land on disk. They live in one
module so that changing what the agent costs never means reading what the agent does.
"""

import os
from dataclasses import dataclass
from pathlib import Path

# The project root -- the directory holding .env, runs/ and the legacy pools.
ROOT = Path(__file__).resolve().parent.parent

# The default model, and the one the prompts were tuned against.
MODEL = "claude-opus-5"
MODEL_ENV_VAR = "RESEARCH_MODEL"
# The model for sub-researchers alone. Unset means the same one as the rest of the run.
WORKER_MODEL_ENV_VAR = "RESEARCH_WORKER_MODEL"


@dataclass(frozen=True)
class ModelChoice:
    """One model a run may use, described well enough for a picker."""

    id: str
    label: str
    note: str


# What the web UI and --model offer. An allow-list rather than free text: a typo would
# otherwise only surface as an API error after the run folder exists. Every entry must
# accept adaptive thinking and EFFORT, which the long-horizon profiles always send.
MODELS = (
    ModelChoice(MODEL, "Opus 5", "Default. The prompts were tuned for this one."),
    ModelChoice("claude-opus-5-6", "Opus 5.6", "Newest Opus, priced below Opus 5."),
    ModelChoice("claude-opus-5-5", "Opus 5.5", "Previous Opus, same price as 5.6."),
    ModelChoice("claude-sonnet-5-6", "Sonnet 5.6", "Faster, about half the price of Opus 5.6."),
    ModelChoice("claude-haiku-5-5", "Haiku 5.5", "Cheapest and fastest; expect thinner reports."),
)

# Stage 4 run configuration. `effort` trades quality against tokens/latency; "xhigh" is
# the documented starting point for agentic work, "high" is the cheaper default. The
# budget is enforced by the CLI itself, so a runaway loop cannot spend past it.
EFFORT = "high"
MAX_TURNS_AUTONOMOUS = 40
# A brake, not an exact limit. The CLI checks spend *between* model requests, so a single
# expensive request can carry a run past it. Watch for "OVERSHOT" in the run summary.
MAX_BUDGET_USD = 5.00
# How many times the completion gate may push the agent to finish (see run_autonomous_research).
MAX_NUDGES = 2
# A report shorter than this is treated as a stub, not a deliverable.
MIN_REPORT_CHARS = 1500
# How many times the gate may send the agent back to repair citations that trace to nothing
# it retrieved. One: a repair rewrites the whole report, and a second attempt at the same
# links rarely does better than the first. Advisory either way -- see pipeline/gate.py.
MAX_CITATION_NUDGES = 1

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


def default_model() -> str:
    """The model a run uses when nobody picks one: RESEARCH_MODEL, else ``MODEL``.

    Read at call time, like the parallel switches. An id that is not on the list falls
    back rather than raising, as every other setting here does.
    """
    raw = (os.getenv(MODEL_ENV_VAR) or "").strip()
    return raw if raw in {m.id for m in MODELS} else MODEL


def default_worker_model() -> str | None:
    """RESEARCH_WORKER_MODEL, or ``None`` for "the same model as the rest of the run"."""
    raw = (os.getenv(WORKER_MODEL_ENV_VAR) or "").strip()
    return raw if raw in {m.id for m in MODELS} else None


def resolve_model(model: str | None) -> str:
    """An explicitly chosen model, checked against the list; ``None`` takes the default.

    Unlike the environment variable, an explicit choice that cannot be honoured is an
    error: quietly running a different model from the one asked for would be worse.
    """
    if model is None:
        return default_model()
    if model not in {m.id for m in MODELS}:
        raise ValueError(
            f"unknown model {model!r}; choose one of " + ", ".join(m.id for m in MODELS)
        )
    return model


def resolve_worker_model(worker_model: str | None, model: str) -> str:
    """The sub-researchers' model: the one asked for, else .env's, else the run's own."""
    return resolve_model(worker_model or default_worker_model() or model)


def model_label(model: str | None) -> str:
    """The short display name for a model id, or the id itself for one not on the list."""
    return next((m.label for m in MODELS if m.id == model), model or "unknown model")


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


def resolve_workers(workers: int | None) -> int:
    """An explicit worker count clamped to what is allowed; ``None`` defers to .env."""
    if workers is None:
        return parallel_workers()
    return max(1, min(MAX_PARALLEL_WORKERS, workers))


# Every autonomous run gets its own folder under runs/: runs/<run_id>/report.md plus
# runs/<run_id>/papers/*.pdf. PAPERS_DIR and REPORTS_DIR remain the fallback for stages
# 1-3, which have no run of their own.
RUNS_DIR = ROOT / "runs"
RUN_META_FILENAME = "run.json"
# Held open while a run is going; see workspace.hold_run.
RUN_LOCK_FILENAME = ".lock"
# Every URL the tools showed the agent, and how close it got to each (see provenance).
SOURCES_FILENAME = "sources.json"
PAPERS_DIR = ROOT / "papers"
REPORTS_DIR = ROOT / "reports"

# Floor for the lead's own allowance, in case the sub-researchers overshoot the whole
# budget. It will not buy a report, but it fails visibly in the run summary rather than
# handing the lead a nonsensical cap.
MIN_LEAD_BUDGET_USD = 0.25
# One cheap, tool-less call splits a bare topic into questions to fan out over.
DECOMPOSE_BUDGET_USD = 0.30

# --- PDF archiving ------------------------------------------------------------------
MAX_PDF_BYTES = 50 * 1024 * 1024
DOWNLOAD_CONCURRENCY = 4
# Some publishers reject requests without a browser-ish UA.
DOWNLOAD_HEADERS = {"User-Agent": "research-agent/1.0 (+https://example.invalid)"}
