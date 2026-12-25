"""The completion gate: what makes "work until it's done" a mechanism rather than a wish.

A prompt cannot make an agent finish, and a model that stops early will describe itself as
finished. So completion is not asked of the model at all — it is checked here, against the
filesystem, and the run does not end while the check fails and there is budget left to try
again.

Once the report exists the gate makes one more check, just as mechanical: that every URL
the report cites turned up in a tool result during the run (see ``provenance``). A report
with untraced citations gets one repair nudge. That check is *advisory* -- it never
decides whether the goal was achieved, because a URL the model knows from training can be
perfectly real and still untraced, and a heuristic miss should not fail a good report.

Isolated in its own object because it is the load-bearing part of stage 4 and the part
most likely to be weakened by accident: everything it does is a refusal to take the
agent's word for something.
"""

from __future__ import annotations

from dataclasses import dataclass

from claude_agent_sdk import ResultMessage

from ..briefs import ResearchBrief
from ..config import MAX_CITATION_NUDGES, MAX_NUDGES
from ..provenance import CitationAudit, SourceLedger, audit_citations

# A repair prompt listing hundreds of links helps nobody; the count is always given in full.
MAX_URLS_IN_PROMPT = 30


@dataclass
class GateDecision:
    """Whether to push the agent again, what to push with, and what to say about it."""

    should_nudge: bool
    reason: str | None = None
    prompt: str | None = None
    label: str | None = None


class CompletionGate:
    """Checks for the report the brief named, then for citations that trace to nothing.

    The gate counts its own nudges, so the caller's loop only needs a backstop bound.
    """

    def __init__(
        self,
        brief: ResearchBrief,
        *,
        max_nudges: int = MAX_NUDGES,
        max_budget_usd: float,
        sources: SourceLedger | None = None,
        max_citation_nudges: int = MAX_CITATION_NUDGES,
    ) -> None:
        self.brief = brief
        self.max_nudges = max_nudges
        self.max_budget_usd = max_budget_usd
        self.sources = sources
        self.max_citation_nudges = max_citation_nudges
        self.nudges = 0
        self.citation_nudges = 0

    def satisfied(self) -> bool:
        """Done means the file exists at the agreed path and is not a stub."""
        return self.brief.is_satisfied()

    def audit(self) -> CitationAudit | None:
        """How the report's citations trace back to the run -- None without both of those."""
        if self.sources is None:
            return None
        try:
            text = self.brief.report_path.read_text(encoding="utf-8")
        except OSError:
            return None
        return audit_citations(text, self.sources)

    def decide(self, result: ResultMessage | None, spent: float) -> GateDecision:
        """Whether another nudge is worth making, given how the last turn ended."""
        refused = result is not None and result.stop_reason == "refusal"
        if self.satisfied():
            return self._decide_citations(refused, spent)
        if refused:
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
        if self.nudges >= self.max_nudges:
            return GateDecision(
                False, f"report still not written after {self.max_nudges} nudge(s) -- stopping."
            )
        self.nudges += 1
        return GateDecision(
            True,
            prompt=self.nudge_prompt(),
            label=f"report not written yet -- nudge {self.nudges}/{self.max_nudges}",
        )

    def _decide_citations(self, refused: bool, spent: float) -> GateDecision:
        """The report exists; push once more only if it cites links nothing retrieved."""
        audit = self.audit()
        if audit is None or audit.verified:
            return GateDecision(False)
        count = len(audit.untraced)
        flagged = f"{count} untraced citation(s) flagged in the run summary"
        if self.citation_nudges >= self.max_citation_nudges:
            return GateDecision(False, f"{flagged}; not blocking the run.")
        if refused:
            return GateDecision(False, f"{flagged}; the model declined to continue.")
        if spent >= self.max_budget_usd:
            # Same per-query budget reasoning as above: a repair would draw a fresh allowance.
            return GateDecision(False, f"{flagged}; the budget is spent, so no repair.")
        self.citation_nudges += 1
        return GateDecision(
            True,
            prompt=self.citation_prompt(audit.untraced),
            label=(
                f"{count} citation(s) trace to nothing retrieved -- repair nudge "
                f"{self.citation_nudges}/{self.max_citation_nudges}"
            ),
        )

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

    def citation_prompt(self, urls: list[str]) -> str:
        """The repair push: name each untraced link and the ways to fix it.

        "Change nothing else" is deliberate -- asked to revise a report, this model class
        tends to widen the edit well past what was asked.
        """
        listed = "\n".join(f"- {url}" for url in urls[:MAX_URLS_IN_PROMPT])
        if len(urls) > MAX_URLS_IN_PROMPT:
            listed += f"\n- ... and {len(urls) - MAX_URLS_IN_PROMPT} more"
        return (
            f"{self.brief.report_filename} is written, but it cites {len(urls)} URL(s) that "
            "did not appear in any search result or document you retrieved in this run:\n\n"
            f"{listed}\n\n"
            "A reader cannot check a citation that traces to nothing you retrieved. For each "
            "one: if you read that source under a different address, replace the link with "
            "the exact URL you retrieved; otherwise open it now with web_extract, support the "
            "claim with a source you did retrieve, or remove the claim. Then save the "
            f"corrected report with save_report, mode 'overwrite', filename exactly "
            f"'{self.brief.report_filename}'. Change nothing else in the report. Do this now, "
            "in this turn."
        )
