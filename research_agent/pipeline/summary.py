"""The did-it-actually-work readout.

Autonomous runs are long and their transcripts are longer, so this is the verdict a reader
should look at. **Trust it over the agent's closing message** -- it reports what is on disk
rather than what the agent said about itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from claude_agent_sdk import ResultMessage

from ..briefs import ResearchBrief
from ..config import MAX_BUDGET_USD
from ..provenance import CitationAudit

# Enough untraced links to act on without burying the rest of the verdict; run.json and
# sources.json hold the rest.
MAX_UNTRACED_SHOWN = 5


@dataclass
class RunSummary:
    """The facts of a finished run, separated from how they get printed."""

    brief: ResearchBrief
    results: list[ResultMessage]
    elapsed_s: float
    budget_usd: float = MAX_BUDGET_USD
    # Passed in, not summed from ``results``: a session's results carry running totals.
    cost_usd: float = 0.0
    subresearchers: int = 0
    sub_failures: list[str] = field(default_factory=list)
    audit: CitationAudit | None = None
    stopped: bool = False

    @property
    def satisfied(self) -> bool:
        return self.brief.is_satisfied()

    @property
    def turns(self) -> int:
        return sum(r.num_turns or 0 for r in self.results)

    @property
    def overshot(self) -> bool:
        return self.cost_usd > self.budget_usd

    @property
    def report_chars(self) -> int:
        try:
            return len(self.brief.report_path.read_text(encoding="utf-8"))
        except OSError:
            return 0

    def _cost(self) -> str:
        # What was under way when a run was stopped never reported its cost.
        if self.stopped and not self.cost_usd:
            return "not known"
        return f"{'at least ' if self.stopped else ''}${self.cost_usd:.4f}"

    def render(self) -> str:
        """The summary as text. Returning it rather than printing keeps it testable."""
        size = self.report_chars
        lines = [
            "",
            "#" * 80,
            "RUN SUMMARY",
            "#" * 80,
            f"  goal achieved : {'YES' if self.satisfied else 'NO'}",
            f"  report        : {self.brief.report_path}",
            f"                  {'exists, ' + str(size) + ' chars' if size else 'NOT WRITTEN'}",
            f"  PDFs archived : {len(self.brief.papers())} in {self.brief.papers_dir}",
        ]
        if self.audit is not None:
            lines += self._render_citations(self.audit)
        if self.subresearchers:
            failed = len(self.sub_failures)
            lines.append(
                f"  sub-researchers: {self.subresearchers - failed}/{self.subresearchers}"
                " returned a memo" + (f" ({failed} failed)" if failed else "")
            )
        lines += [
            f"  turns used    : {self.turns}",
            f"  cost          : {self._cost()} (cap ${self.budget_usd:.2f}"
            f"{' -- OVERSHOT' if self.overshot else ''})",
            f"  elapsed       : {self.elapsed_s:.0f}s",
        ]
        if self.results:
            last = self.results[-1]
            lines.append(
                f"  ended on      : subtype={last.subtype} stop_reason={last.stop_reason}"
            )
        if self.stopped:
            lines += ["", "  The run was stopped before it finished."]
        elif not self.satisfied:
            lines += [
                "",
                "  The agent did not deliver a complete report. Check the transcript above:",
                "  a turn/budget cutoff, a refusal, or a search failure are the usual causes.",
            ]
        return "\n".join(lines)

    @staticmethod
    def _render_citations(audit: CitationAudit) -> list[str]:
        """Where each cited source came from. Shouts only when something traces to nothing."""
        untraced = len(audit.untraced)
        lines = [
            f"  citations     : {audit.cited} cited -- {audit.read} read, "
            f"{audit.found} from search, {audit.mentioned} mentioned, "
            f"{untraced} {'UNTRACED' if untraced else 'untraced'}"
        ]
        for url in audit.untraced[:MAX_UNTRACED_SHOWN]:
            lines.append(f"                  untraced: {url}")
        if untraced > MAX_UNTRACED_SHOWN:
            lines.append(f"                  ... and {untraced - MAX_UNTRACED_SHOWN} more")
        return lines

    def print(self) -> None:
        print(self.render())
