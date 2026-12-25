"""The autonomous run: hand over one brief and let the agent work it alone.

The whole run is a single lead session, opened with the brief. Everything the agent needs
arrives in that first turn, because assembling a goal across several interactive turns is
what makes long autonomous runs drift.

"Until the goal is achieved" is enforced here rather than requested in a prompt: after
each turn the ``CompletionGate`` looks for the report file the brief named, and pushes the
agent again while it is missing.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from claude_agent_sdk import ClaudeSDKClient, ResultMessage

from ..briefs import ResearchBrief
from ..config import (
    EFFORT,
    MAX_BUDGET_USD,
    MAX_NUDGES,
    MAX_TURNS_AUTONOMOUS,
    MIN_LEAD_BUDGET_USD,
    MIN_QUESTIONS_FOR_PARALLEL,
    SOURCES_FILENAME,
    model_label,
    parallel_enabled,
    resolve_model,
    resolve_worker_model,
    resolve_workers,
)
from ..messaging import drain, resolve_sink, session_cost
from ..profiles import LEAD
from ..provenance import CitationAudit
from ..workspace import RunWorkspace, activate, hold_run, write_run_meta
from .decompose import decompose_topic
from .gate import CompletionGate
from .strategies import Dossier, ParallelStrategy, ResearchStrategy, SoloStrategy
from .summary import RunSummary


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
    # How the report's links trace back to what the tools returned. Advisory: it never
    # affects ``achieved``.
    citations: CitationAudit | None = None

    def __bool__(self) -> bool:
        return self.achieved

    @property
    def report_path(self) -> Path:
        return self.brief.report_path

    @property
    def papers(self) -> list[Path]:
        return self.brief.papers()


async def choose_strategy(
    brief: ResearchBrief,
    *,
    parallel: bool | None,
    max_turns: int,
    max_budget_usd: float,
    model: str,
    worker_model: str | None = None,
    workers: int | None = None,
) -> tuple[ResearchStrategy, float]:
    """Pick how this run will gather evidence, and say so if it cannot fan out.

    ``parallel=None`` defers to RESEARCH_PARALLEL, so neither the CLI nor the web UI has
    to know the variable exists; ``workers=None`` likewise defers to
    RESEARCH_PARALLEL_WORKERS. ``worker_model`` is what the sub-researchers run on, when it
    is not ``model``; splitting the topic stays on ``model``. Also returns what choosing cost, because splitting a bare
    topic into questions is a paid call.
    """
    if not (parallel_enabled() if parallel is None else parallel):
        return SoloStrategy(), 0.0

    split_cost = 0.0
    questions = list(brief.key_questions)
    if not questions:
        # The common case -- a bare topic from the CLI or the web form -- has nothing to
        # divide. Split it first; the report needs an explicit question list regardless.
        split = await decompose_topic(brief, model=model)
        questions, split_cost = split.questions, split.cost_usd
        if questions:
            brief.key_questions = questions

    if len(questions) < MIN_QUESTIONS_FOR_PARALLEL:
        print(
            f"[parallel] fewer than {MIN_QUESTIONS_FOR_PARALLEL} questions to divide "
            "-- running as a single agent."
        )
        return SoloStrategy(), split_cost

    strategy = ParallelStrategy(
        questions,
        workers=min(resolve_workers(workers), len(questions)),
        max_turns=max_turns,
        budget_usd=max_budget_usd,
        model=worker_model or model,
    )
    return strategy, split_cost


def request_failure(result: ResultMessage | None) -> str | None:
    """Why the API turned the lead away, or None if the turn ended any normal way.

    A model the plan does not include, a used-up allowance and an expired sign-in all
    arrive as an *error result* rather than an exception. Re-prompting cannot fix any of
    them, and without this the run would read as "ended without a report" and no reason.
    Hitting our own turn or budget ceiling is not such a failure.
    """
    if result is None or not result.is_error:
        return None
    if (result.subtype or "").startswith("error_max"):
        return None
    detail = result.result or "; ".join(result.errors or []) or result.subtype
    status = f" (HTTP {result.api_error_status})" if result.api_error_status else ""
    return f"Claude could not run this request{status}: {detail}"


def _print_header(
    brief: ResearchBrief,
    strategy: ResearchStrategy,
    max_turns: int,
    max_budget_usd: float,
    model: str,
) -> None:
    print("#" * 80)
    print("AUTONOMOUS RESEARCH RUN")
    print("#" * 80)
    print(f"  topic  : {brief.topic}")
    print(f"  model  : {model_label(model)} ({model}, effort={EFFORT})")
    print(f"  limits : {max_turns} turns, ${max_budget_usd:.2f}")
    print(f"  mode   : {strategy.describe()}")
    print(f"  folder : {brief.run_dir}")
    print("#" * 80 + "\n")


async def run_autonomous_research(
    brief: ResearchBrief,
    max_turns: int = MAX_TURNS_AUTONOMOUS,
    max_budget_usd: float = MAX_BUDGET_USD,
    max_nudges: int = MAX_NUDGES,
    on_message: Callable[[Any], None] | None = None,
    parallel: bool | None = None,
    model: str | None = None,
    workers: int | None = None,
    worker_model: str | None = None,
) -> RunResult:
    """Research ``brief`` end to end and return what actually happened.

    ``on_message`` receives every SDK message as it arrives; it defaults to printing,
    which is what the CLI wants, while the web UI passes its own renderer instead.

    ``model`` applies to every session of the run, except that ``worker_model`` may put the
    sub-researchers on a different one. ``model``, ``worker_model``, ``parallel`` and
    ``workers`` all take their .env setting when left as None.

    Cancelling the task stops the run: the folder is marked "stopped", then the
    cancellation is passed on.
    """
    model = resolve_model(model)
    worker_model = resolve_worker_model(worker_model, model)
    sink = resolve_sink(on_message)

    started = time.monotonic()
    strategy: ResearchStrategy | None = None
    split_cost = 0.0
    lead_results: list[ResultMessage] = []
    dossier = Dossier()
    failure: str | None = None
    cancelled: asyncio.CancelledError | None = None

    def spent() -> float:
        """Everything this run has cost so far: separate sessions add up, turns do not."""
        return split_cost + dossier.cost_usd + session_cost(lead_results)

    workspace = RunWorkspace(brief.run_dir)
    gate = CompletionGate(
        brief,
        max_nudges=max_nudges,
        max_budget_usd=max_budget_usd,
        sources=workspace.sources,
    )

    with hold_run(brief.run_dir):
        # Create the folder and record the brief before spending anything, so a run that
        # crashes, is stopped or is killed still leaves a visible, labelled folder.
        brief.papers_dir.mkdir(parents=True, exist_ok=True)
        write_run_meta(
            brief.run_dir,
            run_id=brief.run_id,
            topic=brief.topic,
            goal=brief.goal,
            key_questions=list(brief.key_questions),
            audience=brief.audience,
            min_sources=brief.min_sources,
            report_filename=brief.report_filename,
            model=model,
            effort=EFFORT,
            max_turns=max_turns,
            budget_usd=max_budget_usd,
            created_at=datetime.now().isoformat(timespec="seconds"),
            status="running",
        )

        try:
            strategy, split_cost = await choose_strategy(
                brief,
                parallel=parallel,
                max_turns=max_turns,
                max_budget_usd=max_budget_usd,
                model=model,
                worker_model=worker_model,
                workers=workers,
            )
            fans_out = isinstance(strategy, ParallelStrategy)
            write_run_meta(
                brief.run_dir,
                key_questions=list(brief.key_questions),
                parallel=fans_out,
                workers=strategy.workers if fans_out else None,
                worker_model=strategy.model if fans_out else None,
            )
            _print_header(brief, strategy, max_turns, max_budget_usd, model)

            with activate(workspace):
                # Gather first. The memos come back as part of the lead's opening prompt
                # rather than as a second turn, so the lead still receives one self-contained
                # handover -- the property the whole brief design rests on.
                dossier = await strategy.gather(brief, sink)
                if dossier.subresearchers:
                    write_run_meta(
                        brief.run_dir,
                        subresearchers=dossier.subresearchers,
                        subresearcher_cost_usd=round(dossier.cost_usd, 4),
                        subresearcher_failures=dossier.failures,
                    )

                # Whatever the gathering did not spend goes to the lead. One expression covers
                # both strategies: solo spends nothing, so the lead simply gets the whole
                # budget, and a fan-out that failed cheaply does not leave the lead unable to
                # do the work itself.
                lead_budget = max(MIN_LEAD_BUDGET_USD, max_budget_usd - spent())
                options = LEAD.options(
                    max_turns=max_turns, max_budget_usd=lead_budget, model=model
                )

                async with ClaudeSDKClient(options=options) as client:
                    await client.query(brief.render(dossier=dossier.text))
                    result = await drain(client, sink)
                    if result:
                        lead_results.append(result)

                    # The gate counts its own nudges -- for a missing report and for untraced
                    # citations -- so this bound is only a backstop, sized so the gate always
                    # gets the last word on why the run stopped.
                    for _ in range(gate.max_nudges + gate.max_citation_nudges + 1):
                        refused = request_failure(result)
                        if refused:
                            # A finished report stands even if a later repair was turned away.
                            failure = None if gate.satisfied() else refused
                            print(f"\n[error] {refused}")
                            break
                        decision = gate.decide(result, spent())
                        if not decision.should_nudge:
                            if decision.reason:
                                print(f"\n[gate] {decision.reason}")
                            break

                        print(f"\n[gate] {decision.label}\n")
                        await client.query(decision.prompt)
                        result = await drain(client, sink)
                        if result:
                            lead_results.append(result)
        except asyncio.CancelledError as exc:
            # Stopped on purpose: the Stop button, or Ctrl+C. Passed on below, once the
            # folder says so.
            cancelled = exc
            print("\n[stopped] the run was stopped before it finished")
            if isinstance(strategy, ParallelStrategy) and not dossier.subresearchers:
                dossier = Dossier(results=strategy.finished)
        except Exception as exc:  # a crashed run must still leave usable state on disk
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                # Closing a session mid-request can raise something else on the way out.
                cancelled = asyncio.CancelledError()
            else:
                failure = f"{type(exc).__name__}: {exc}"
                print("")
                print("[error] run failed: " + failure)

        elapsed = time.monotonic() - started
        audit = gate.audit()
        try:
            workspace.sources.save(brief.run_dir / SOURCES_FILENAME)
        except OSError as exc:  # the record is a diagnostic; losing it must not lose the run
            print(f"[warn] could not write {SOURCES_FILENAME}: {exc}")
        results = [*dossier.results, *lead_results]
        last = results[-1] if results else None
        outcome = RunResult(
            brief=brief,
            achieved=gate.satisfied(),
            cost_usd=spent(),
            turns=sum(r.num_turns or 0 for r in results),
            elapsed_s=elapsed,
            subtype=last.subtype if last else None,
            stop_reason=last.stop_reason if last else None,
            error=failure,
            citations=audit,
        )
        if cancelled is not None:
            status = "stopped"
        elif failure:
            status = "failed"
        else:
            status = "complete" if outcome.achieved else "incomplete"
        write_run_meta(
            brief.run_dir,
            status=status,
            achieved=outcome.achieved,
            cost_usd=round(outcome.cost_usd, 4),
            # A session only reports its cost when a turn ends, so whatever was under way
            # when the run was stopped is missing from the total.
            cost_partial=cancelled is not None,
            turns=outcome.turns,
            elapsed_s=round(elapsed, 1),
            subtype=outcome.subtype,
            stop_reason=outcome.stop_reason,
            error=failure,
            papers=len(brief.papers()),
            citations=audit.as_meta() if audit else None,
            finished_at=datetime.now().isoformat(timespec="seconds"),
        )
        RunSummary(
            brief=brief,
            results=results,
            elapsed_s=elapsed,
            budget_usd=max_budget_usd,
            cost_usd=outcome.cost_usd,
            subresearchers=dossier.subresearchers,
            sub_failures=dossier.failures,
            audit=audit,
            stopped=cancelled is not None,
        ).print()
    if cancelled is not None:
        raise cancelled
    return outcome
