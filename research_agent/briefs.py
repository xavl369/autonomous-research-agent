"""The research brief: a complete task, specified up front and handed over in one turn.

This is the "enough information at step one" contract. Long-horizon autonomous runs go
badly when the goal is assembled across several interactive turns, so everything the agent
needs -- goal, questions, audience, source bar, output format, output path and the stopping
condition -- is settled here and rendered into a single prompt.

``report_filename`` is chosen by *this code*, not the model, and stated in the prompt. That
is what makes completion objectively checkable: the code knows exactly which file to look
for, so ``is_satisfied()`` needs no judgement call about whether the agent is finished.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .config import MIN_REPORT_CHARS, RUNS_DIR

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
