"""The command line: arguments in, a brief out, an exit code back.

Kept thin on purpose. Everything it does is translate -- it owns no research logic, so the
agent can be driven from the web UI or a test without going near this module.
"""

import argparse
import asyncio
import sys

from .briefs import EXAMPLE_BRIEF, ResearchBrief
from .config import (
    MAX_BUDGET_USD,
    MAX_PARALLEL_WORKERS,
    MAX_TURNS_AUTONOMOUS,
    MODEL_ENV_VAR,
    MODELS,
    PARALLEL_ENV_VAR,
    PARALLEL_WORKERS_ENV_VAR,
    WORKER_MODEL_ENV_VAR,
    default_model,
    parallel_enabled,
    parallel_workers,
)
from .pipeline.runner import run_autonomous_research

def build_brief_from_args(args: argparse.Namespace) -> ResearchBrief:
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
        prog="python -m research_agent",
        description="Autonomous research agent. Give it a topic in any field and it "
        "researches it end to end, writing a cited report and the PDFs it relied on "
        "into runs/<run_id>/.",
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
        help=f"Spend cap in USD, checked between requests (default {MAX_BUDGET_USD:.2f}).",
    )
    parser.add_argument(
        "--model",
        choices=[m.id for m in MODELS],
        default=None,
        help=f"Model for the run. Overrides {MODEL_ENV_VAR} in .env "
        f"(currently {default_model()}).",
    )
    parser.add_argument(
        "--parallel",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Research the key questions with parallel sub-researchers. Overrides "
        f"{PARALLEL_ENV_VAR} in .env for this run; omit to use whatever .env says "
        f"(currently {'on' if parallel_enabled() else 'off'}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=f"How many sub-researchers run at once, 1-{MAX_PARALLEL_WORKERS}. Overrides "
        f"{PARALLEL_WORKERS_ENV_VAR} in .env (currently {parallel_workers()}); only "
        "matters for a parallel run.",
    )
    parser.add_argument(
        "--worker-model",
        choices=[m.id for m in MODELS],
        default=None,
        help="Model for the sub-researchers of a parallel run. Overrides "
        f"{WORKER_MODEL_ENV_VAR} in .env; without either, they use the run's own model.",
    )
    args = parser.parse_args()

    brief = build_brief_from_args(args)
    outcome = await run_autonomous_research(
        brief,
        max_turns=args.max_turns,
        max_budget_usd=args.budget,
        parallel=args.parallel,
        model=args.model,
        workers=args.workers,
        worker_model=args.worker_model,
    )
    sys.exit(0 if outcome else 1)
