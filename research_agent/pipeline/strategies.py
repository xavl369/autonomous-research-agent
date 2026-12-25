"""How the evidence for a report gets gathered — the part that varies.

The lead session, the completion gate and the run bookkeeping are identical whether one
agent does the research or six do. What differs is only what happens *before* the lead is
prompted, so that is the piece behind an interface: a strategy returns a ``Dossier``, and
the runner does not know or care which one produced it.

That is what turned ``if use_parallel:`` inside the runner into a choice made once, at the
edge, and it is why a third approach would be a new class rather than another branch in the
middle of the run function.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Protocol

from claude_agent_sdk import ClaudeSDKClient, ResultMessage

from ..briefs import ResearchBrief
from ..config import (
    MIN_LEAD_BUDGET_USD,
    MIN_MEMO_CHARS,
    MODEL,
    SUBRESEARCH_BUDGET_SHARE,
    SUBRESEARCHER_MAX_TURNS,
    model_label,
)
from ..messaging import MessageSink, SubresearcherSink
from ..profiles import SUBRESEARCHER


@dataclass
class Dossier:
    """What a gathering strategy hands to the lead agent."""

    text: str = ""
    results: list[ResultMessage] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    #: How many sub-researchers were launched (0 for a solo run), not how many ran at once.
    subresearchers: int = 0

    @property
    def cost_usd(self) -> float:
        return sum(r.total_cost_usd or 0.0 for r in self.results)


class ResearchStrategy(Protocol):
    """Gathers evidence before the lead agent writes."""

    def describe(self) -> str:
        """One line for the run header, e.g. "single agent"."""
        ...

    async def gather(self, brief: ResearchBrief, sink: MessageSink) -> Dossier: ...


class SoloStrategy:
    """Gather nothing up front: the lead researches and writes by itself.

    Stage 4's original behaviour, and the fallback whenever a fan-out is impossible or
    fails. An empty dossier renders no extra section in the brief, so the lead receives
    exactly the prompt it always did.
    """

    def describe(self) -> str:
        return "single agent"

    async def gather(self, brief: ResearchBrief, sink: MessageSink) -> Dossier:
        return Dossier()


class ParallelStrategy:
    """One sub-researcher per question, run concurrently, memos handed to the lead.

    The point is context as much as speed: the lead never sees the pages a worker read,
    only the memo it hands back, so a run covers far more ground than one context window
    holds.
    """

    def __init__(
        self,
        questions: list[str],
        *,
        workers: int,
        max_turns: int,
        budget_usd: float,
        model: str = MODEL,
    ) -> None:
        self.questions = questions
        #: What the sub-researchers run on. The lead may be on another model.
        self.model = model
        #: Concurrency cap -- how many run at once, not how many there are.
        self.workers = workers
        #: Sessions that have ended, as they end. A stopped run never gets its dossier,
        #: and this is the only record of what those sessions cost.
        self.finished: list[ResultMessage] = []
        self.max_turns = min(SUBRESEARCHER_MAX_TURNS, max_turns)
        # Workers divide their share; the lead keeps the rest, and gets back whatever they
        # do not actually spend (see the runner).
        self.budget_each = max(
            MIN_LEAD_BUDGET_USD, (budget_usd * SUBRESEARCH_BUDGET_SHARE) / len(questions)
        )

    def describe(self) -> str:
        return (
            f"parallel -- {len(self.questions)} sub-researchers, "
            f"{self.workers} at a time, on {model_label(self.model)}"
        )

    async def _one(
        self, brief: ResearchBrief, question: str, index: int, sink: MessageSink
    ) -> tuple[str, ResultMessage | None, str | None]:
        """Research one question in its own session; return (memo, result, error).

        Each worker is a separate client with its own context window -- that is the whole
        point. It shares the run's folder, so its PDFs land with everyone else's, but it
        shares no conversation.
        """
        total = len(self.questions)
        labelled = SubresearcherSink(f"sub {index}/{total}", sink)
        options = SUBRESEARCHER.options(
            max_turns=self.max_turns,
            max_budget_usd=self.budget_each,
            model=self.model,
        )

        result: ResultMessage | None = None
        try:
            async with ClaudeSDKClient(options=options) as client:
                await client.query(brief.sub_brief(question, index, total))
                async for message in client.receive_response():
                    labelled(message)
                    if isinstance(message, ResultMessage):
                        result = message
                        self.finished.append(message)
        except Exception as exc:
            return "", result, f"{type(exc).__name__}: {exc}"

        memo = labelled.memo
        if len(memo) < MIN_MEMO_CHARS:
            return memo, result, f"returned only {len(memo)} chars, treating as empty"
        return memo, result, None

    async def gather(self, brief: ResearchBrief, sink: MessageSink) -> Dossier:
        total = len(self.questions)
        semaphore = asyncio.Semaphore(self.workers)

        print("-" * 80)
        print(
            f"[parallel] {total} sub-researchers, {self.workers} at a time, "
            f"{self.max_turns} turns and ${self.budget_each:.2f} each"
        )
        for i, question in enumerate(self.questions, start=1):
            print(f"  sub {i}/{total}: {question}")
        print("-" * 80 + "\n")

        async def guarded(index: int, question: str):
            async with semaphore:
                return await self._one(brief, question, index, sink)

        # return_exceptions: a worker that dies costs the run its question, not the run.
        outcomes = await asyncio.gather(
            *(guarded(i, q) for i, q in enumerate(self.questions, start=1)),
            return_exceptions=True,
        )

        memos: list[str] = []
        dossier = Dossier(subresearchers=total)
        for index, (question, outcome) in enumerate(zip(self.questions, outcomes), start=1):
            if isinstance(outcome, BaseException):
                # Name the question, not just the error: this text becomes the "Coverage
                # gaps" memo, and the lead can only research a gap it can identify.
                dossier.failures.append(
                    f"sub {index} ({question[:70]}): "
                    f"{type(outcome).__name__}: {outcome}"
                )
                continue
            memo, result, error = outcome
            if result is not None:
                dossier.results.append(result)
            if error:
                dossier.failures.append(f"sub {index} ({question[:70]}): {error}")
                continue
            memos.append(f"### Memo {index} of {total} — {question}\n\n{memo}")

        print(
            f"\n[parallel] {len(memos)}/{total} memos returned, ${dossier.cost_usd:.2f} spent"
            + (f", {len(dossier.failures)} failed" if dossier.failures else "")
        )
        for failure in dossier.failures:
            print(f"  [parallel] {failure}")

        if dossier.failures and memos:
            # The lead has to know the coverage is uneven, or it will present a partial
            # answer with the same confidence as a complete one.
            memos.append(
                "### Coverage gaps\n\nThese questions came back with nothing usable, so no "
                "sub-researcher covered them. Research them yourself before writing:\n"
                + "\n".join(f"- {f}" for f in dossier.failures)
            )

        dossier.text = "\n\n---\n\n".join(memos)
        return dossier
