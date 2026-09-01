"""The completion gate: what makes "work until it's done" a mechanism rather than a wish.

A prompt cannot make an agent finish, and a model that stops early will describe itself as
finished. So completion is not asked of the model at all — it is checked here, against the
filesystem, and the run does not end while the check fails and there is budget left to try
again.

Isolated in its own object because it is the load-bearing part of stage 4 and the part
most likely to be weakened by accident: everything it does is a refusal to take the
agent's word for something.
"""

from __future__ import annotations

from dataclasses import dataclass

from claude_agent_sdk import ResultMessage

from ..briefs import ResearchBrief
from ..config import MAX_NUDGES


@dataclass
class GateDecision:
    """Whether to push the agent again, and what to say about it either way."""

    should_nudge: bool
    reason: str | None = None


class CompletionGate:
    """Checks for the report the brief named, and re-prompts while it is missing."""

    def __init__(
        self,
        brief: ResearchBrief,
        *,
        max_nudges: int = MAX_NUDGES,
        max_budget_usd: float,
    ) -> None:
        self.brief = brief
        self.max_nudges = max_nudges
        self.max_budget_usd = max_budget_usd

    def satisfied(self) -> bool:
        """Done means the file exists at the agreed path and is not a stub."""
        return self.brief.is_satisfied()

    def decide(self, result: ResultMessage | None, spent: float) -> GateDecision:
        """Whether another nudge is worth making, given how the last turn ended."""
        if self.satisfied():
            return GateDecision(False)
        if result is not None and result.stop_reason == "refusal":
            # A refusal will not be talked around, and re-prompting just burns budget.
            return GateDecision(False, "the model declined this task; not retrying.")
        if spent >= self.max_budget_usd:
            # max_budget_usd is applied by the CLI *per query*, not per session, so each
            # nudge would otherwise draw a fresh full allowance and blow through the cap
            # the caller asked for. Observed: a $0.60 cap spent $1.23 across two queries.
            return GateDecision(
                False,
                f"report not written, but ${spent:.2f} of the "
                f"${self.max_budget_usd:.2f} budget is already spent -- stopping.",
            )
        return GateDecision(True)

    def nudge_prompt(self) -> str:
        """The push itself, sent in the *same* session so all context is retained.

        This exists to catch the characteristic autonomous failure: ending a turn on
        "next I'll write the report".
        """
        return (
            f"The report file {self.brief.report_filename} has not been written, so the "
            "task is not finished. You still have this session's full context and all of "
            "your tools. Complete the remaining research if any is outstanding, then call "
            f"save_report with filename exactly '{self.brief.report_filename}' and the "
            "complete report as content. Do this now, in this turn -- do not reply with a "
            "plan or a summary."
        )
