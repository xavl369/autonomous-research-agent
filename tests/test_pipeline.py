"""The run pipeline: profiles, the completion gate, strategies and the fan-in.

The theme is that none of the agent's own claims are trusted. The gate checks the
filesystem, the workers cannot write the deliverable, and a worker that dies costs its
question rather than the run.
"""

import asyncio
import os

import pytest
from claude_agent_sdk import AssistantMessage, TextBlock, ToolUseBlock

from research_agent import config, profiles
from research_agent.briefs import ResearchBrief
from research_agent.messaging import SubresearcherSink, summarize_tool_input
from research_agent.pipeline.decompose import parse_questions
from research_agent.pipeline.gate import CompletionGate
from research_agent.pipeline.strategies import Dossier, ParallelStrategy, SoloStrategy
from research_agent.pipeline.summary import RunSummary
from research_agent.provenance import CitationAudit, SourceLedger, Tier


# --- profiles ----------------------------------------------------------------------

def test_only_the_lead_can_deliver():
    """One writer of the report, no matter how many agents are running."""
    assert "mcp__research__save_report" in profiles.LEAD.allowed_tools
    assert "mcp__research__save_report" not in profiles.SUBRESEARCHER.allowed_tools
    assert len(profiles.SUBRESEARCHER.allowed_tools) == 3


def test_built_in_tools_are_disabled_for_every_profile():
    """Empty `tools` is what leaves save_report as the only route to a file."""
    for profile in (profiles.CONVERSATIONALIST, profiles.TOOL_ASSISTED,
                    profiles.LEAD, profiles.SUBRESEARCHER):
        assert profile.options(max_turns=1).tools == []


def test_only_long_horizon_profiles_get_thinking_and_a_budget():
    plain = profiles.CONVERSATIONALIST.options(max_turns=1)
    lead = profiles.LEAD.options(max_turns=40, max_budget_usd=5.0)
    assert plain.effort is None and plain.thinking is None
    assert lead.effort == config.EFFORT and lead.thinking == {"type": "adaptive"}
    assert lead.max_budget_usd == 5.0


def test_stage_one_and_two_get_no_tools_at_all():
    assert not profiles.CONVERSATIONALIST.options().allowed_tools


def test_options_are_fresh_each_call():
    """Sharing one options object between sessions is a subtle way to leak state."""
    assert profiles.LEAD.options(max_turns=5) is not profiles.LEAD.options(max_turns=5)


# --- the environment gate ----------------------------------------------------------

@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv(config.PARALLEL_ENV_VAR, raising=False)
    monkeypatch.delenv(config.PARALLEL_WORKERS_ENV_VAR, raising=False)


def test_parallel_is_off_unless_asked_for(clean_env):
    assert config.parallel_enabled() is False


@pytest.mark.parametrize("raw", ["true", "TRUE", "1", "yes", "on", " True "])
def test_truthy_values_enable_parallel(clean_env, monkeypatch, raw):
    monkeypatch.setenv(config.PARALLEL_ENV_VAR, raw)
    assert config.parallel_enabled() is True


@pytest.mark.parametrize("raw", ["false", "0", "no", "off", "", "  ", "banana"])
def test_anything_else_leaves_it_off(clean_env, monkeypatch, raw):
    monkeypatch.setenv(config.PARALLEL_ENV_VAR, raw)
    assert config.parallel_enabled() is False


@pytest.mark.parametrize(
    "raw,expected",
    [("99", config.MAX_PARALLEL_WORKERS), ("0", 1), ("2", 2),
     ("not-a-number", config.DEFAULT_PARALLEL_WORKERS)],
)
def test_worker_count_is_clamped_and_never_raises(clean_env, monkeypatch, raw, expected):
    monkeypatch.setenv(config.PARALLEL_WORKERS_ENV_VAR, raw)
    assert config.parallel_workers() == expected


def test_the_switch_is_read_at_call_time(clean_env, monkeypatch):
    """A .env edit must take effect without anyone re-importing the module."""
    assert config.parallel_enabled() is False
    monkeypatch.setenv(config.PARALLEL_ENV_VAR, "true")
    assert config.parallel_enabled() is True


# --- the brief ---------------------------------------------------------------------

@pytest.fixture
def brief():
    return ResearchBrief(
        topic="congestion pricing",
        key_questions=["What does the ex-post evidence show?", "Where do studies disagree?"],
        min_sources=9,
    )


def test_a_dossier_is_only_rendered_when_there_is_one(brief):
    assert "Research already gathered for you" not in brief.render()
    assert brief.render(dossier="   \n ") == brief.render()
    assert "Research already gathered for you" in brief.render(dossier="### Memo 1\n\nx")


def test_the_dossier_reaches_the_lead_before_the_deliverable_section(brief):
    rendered = brief.render(dossier="### Memo 1\n\nfindings")
    assert rendered.index("Research already gathered") < rendered.index("## Deliverable")


def test_a_worker_is_told_what_not_to_research(brief):
    """Without this every worker researches the whole brief at N times the cost."""
    sub = brief.sub_brief(brief.key_questions[0], 1, 2)
    assert brief.key_questions[0] in sub
    assert brief.key_questions[1] in sub
    assert "do not research these" in sub


def test_the_source_bar_is_divided_between_workers(brief):
    assert "At least 5 distinct sources" in brief.sub_brief(brief.key_questions[0], 1, 2)


def test_a_sole_worker_is_not_given_an_empty_sibling_list():
    solo = ResearchBrief(topic="x", key_questions=["Only one?"])
    assert "you are the only sub-researcher" in solo.sub_brief("Only one?", 1, 1)


# --- the completion gate -----------------------------------------------------------

def test_done_means_a_file_on_disk_not_a_claim(tmp_path, monkeypatch):
    monkeypatch.setattr("research_agent.briefs.RUNS_DIR", tmp_path)
    b = ResearchBrief(topic="x", run_id="r")
    gate = CompletionGate(b, max_budget_usd=5.0)
    assert gate.satisfied() is False

    b.report_path.parent.mkdir(parents=True, exist_ok=True)
    b.report_path.write_text("y" * config.MIN_REPORT_CHARS, encoding="utf-8")
    assert gate.satisfied() is True


def test_a_stub_does_not_count_as_a_report(tmp_path, monkeypatch):
    monkeypatch.setattr("research_agent.briefs.RUNS_DIR", tmp_path)
    b = ResearchBrief(topic="x", run_id="r")
    b.report_path.parent.mkdir(parents=True, exist_ok=True)
    b.report_path.write_text("too short", encoding="utf-8")
    assert CompletionGate(b, max_budget_usd=5.0).satisfied() is False


def test_a_right_sized_report_under_the_wrong_name_is_not_done(tmp_path, monkeypatch):
    """The path is chosen by code, which is what makes the check objective."""
    monkeypatch.setattr("research_agent.briefs.RUNS_DIR", tmp_path)
    b = ResearchBrief(topic="x", run_id="r")
    b.run_dir.mkdir(parents=True, exist_ok=True)
    (b.run_dir / "something-else.md").write_text("y" * 5000, encoding="utf-8")
    assert CompletionGate(b, max_budget_usd=5.0).satisfied() is False


class FakeResult:
    def __init__(self, stop_reason=None):
        self.stop_reason = stop_reason


def test_the_gate_pushes_while_the_report_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("research_agent.briefs.RUNS_DIR", tmp_path)
    gate = CompletionGate(ResearchBrief(topic="x", run_id="r"), max_budget_usd=5.0)
    assert gate.decide(FakeResult(), spent=0.5).should_nudge is True


def test_a_refusal_is_not_argued_with(tmp_path, monkeypatch):
    monkeypatch.setattr("research_agent.briefs.RUNS_DIR", tmp_path)
    gate = CompletionGate(ResearchBrief(topic="x", run_id="r"), max_budget_usd=5.0)
    decision = gate.decide(FakeResult(stop_reason="refusal"), spent=0.1)
    assert decision.should_nudge is False and "declined" in decision.reason


def test_an_exhausted_budget_stops_the_nudging(tmp_path, monkeypatch):
    """A nudge past the cap would be cut off almost at once, so it is not sent."""
    monkeypatch.setattr("research_agent.briefs.RUNS_DIR", tmp_path)
    gate = CompletionGate(ResearchBrief(topic="x", run_id="r"), max_budget_usd=1.0)
    decision = gate.decide(FakeResult(), spent=1.0)
    assert decision.should_nudge is False and "already spent" in decision.reason


def test_the_nudge_names_the_exact_file(tmp_path, monkeypatch):
    monkeypatch.setattr("research_agent.briefs.RUNS_DIR", tmp_path)
    b = ResearchBrief(topic="x", run_id="r")
    assert b.report_filename in CompletionGate(b, max_budget_usd=5.0).nudge_prompt()


def test_the_gate_counts_its_own_nudges(tmp_path, monkeypatch):
    """The runner's loop is only a backstop; the cap on nudging lives here."""
    monkeypatch.setattr("research_agent.briefs.RUNS_DIR", tmp_path)
    gate = CompletionGate(ResearchBrief(topic="x", run_id="r"), max_nudges=2,
                          max_budget_usd=5.0)
    decisions = [gate.decide(FakeResult(), spent=0.1) for _ in range(3)]
    assert [d.should_nudge for d in decisions] == [True, True, False]
    assert decisions[0].prompt == gate.nudge_prompt()
    assert "after 2 nudge(s)" in decisions[2].reason


# --- citation provenance at the gate -----------------------------------------------

RETRIEVED = "https://pmc.ncbi.nlm.nih.gov/articles/PMC8382266"
MADE_UP = "https://journal.example/made-up-study-2025"


def _report_citing(brief, *urls):
    brief.run_dir.mkdir(parents=True, exist_ok=True)
    citations = "\n".join(f"- [source]({url})" for url in urls)
    brief.report_path.write_text("Findings. " * 200 + "\n" + citations, encoding="utf-8")


def _gate_over(brief, **kwargs):
    ledger = SourceLedger()
    ledger.record([RETRIEVED], Tier.READ)
    return CompletionGate(brief, max_budget_usd=5.0, sources=ledger, **kwargs)


def test_a_citation_nothing_retrieved_gets_a_repair_nudge(tmp_path, monkeypatch):
    monkeypatch.setattr("research_agent.briefs.RUNS_DIR", tmp_path)
    b = ResearchBrief(topic="x", run_id="r")
    _report_citing(b, RETRIEVED, MADE_UP)
    decision = _gate_over(b).decide(FakeResult(), spent=0.5)
    assert decision.should_nudge is True
    assert MADE_UP in decision.prompt and RETRIEVED not in decision.prompt
    assert b.report_filename in decision.prompt


def test_the_repair_is_tried_once_then_flagged_not_forced(tmp_path, monkeypatch):
    """Advisory: an untraced citation never un-achieves a written report."""
    monkeypatch.setattr("research_agent.briefs.RUNS_DIR", tmp_path)
    b = ResearchBrief(topic="x", run_id="r")
    _report_citing(b, MADE_UP)
    gate = _gate_over(b)
    first, second = gate.decide(FakeResult(), 0.5), gate.decide(FakeResult(), 0.9)
    assert first.should_nudge is True and second.should_nudge is False
    assert "not blocking" in second.reason
    assert gate.satisfied() is True


@pytest.mark.parametrize("stop_reason,spent", [("refusal", 0.5), (None, 5.0)])
def test_no_repair_after_a_refusal_or_once_the_budget_is_spent(
    tmp_path, monkeypatch, stop_reason, spent
):
    monkeypatch.setattr("research_agent.briefs.RUNS_DIR", tmp_path)
    b = ResearchBrief(topic="x", run_id="r")
    _report_citing(b, MADE_UP)
    decision = _gate_over(b).decide(FakeResult(stop_reason=stop_reason), spent=spent)
    assert decision.should_nudge is False and "untraced" in decision.reason


def test_a_fully_traced_report_ends_the_run_quietly(tmp_path, monkeypatch):
    monkeypatch.setattr("research_agent.briefs.RUNS_DIR", tmp_path)
    b = ResearchBrief(topic="x", run_id="r")
    _report_citing(b, RETRIEVED)
    gate = _gate_over(b)
    decision = gate.decide(FakeResult(), spent=0.5)
    assert decision.should_nudge is False and decision.reason is None
    assert gate.audit().verified


def test_without_a_ledger_the_gate_checks_only_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr("research_agent.briefs.RUNS_DIR", tmp_path)
    b = ResearchBrief(topic="x", run_id="r")
    _report_citing(b, MADE_UP)
    gate = CompletionGate(b, max_budget_usd=5.0)
    assert gate.decide(FakeResult(), spent=0.5).should_nudge is False
    assert gate.audit() is None


# --- message relaying --------------------------------------------------------------

def test_worker_prose_is_kept_for_the_lead_not_echoed():
    seen = []
    sink = SubresearcherSink("sub 2/3", seen.append)
    sink(AssistantMessage(content=[TextBlock(text="A cited finding.")], model="m"))
    assert sink.memo == "A cited finding."
    assert seen == [], "N interleaved memos would be unreadable in one log"


def test_tool_calls_are_relayed_with_a_label():
    seen = []
    sink = SubresearcherSink("sub 2/3", seen.append)
    sink(AssistantMessage(
        content=[ToolUseBlock(id="t", name="mcp__research__web_search",
                              input={"query": "congestion pricing"})],
        model="m"))
    text = seen[0].content[0].text
    assert "[sub 2/3]" in text and "web_search" in text and "mcp__" not in text
    assert "congestion pricing" in text


def test_a_whole_report_does_not_get_dumped_into_the_log():
    assert "<5000 chars>" in summarize_tool_input({"content": "x" * 5000})


# --- strategies --------------------------------------------------------------------

@pytest.mark.asyncio
async def test_solo_gathers_nothing_and_leaves_the_prompt_untouched(brief):
    dossier = await SoloStrategy().gather(brief, lambda m: None)
    assert dossier.text == "" and dossier.subresearchers == 0
    assert brief.render(dossier=dossier.text) == brief.render()


def test_each_strategy_describes_itself():
    assert SoloStrategy().describe() == "single agent"
    parallel = ParallelStrategy(["a?", "b?", "c?"], workers=2, max_turns=40, budget_usd=5.0)
    assert "3 sub-researchers" in parallel.describe() and "2 at a time" in parallel.describe()


def test_workers_divide_the_configured_share_of_the_budget():
    parallel = ParallelStrategy(["a?"] * 4, workers=3, max_turns=40, budget_usd=5.0)
    assert parallel.budget_each == pytest.approx(5.0 * config.SUBRESEARCH_BUDGET_SHARE / 4)


def test_worker_turns_never_exceed_the_run_ceiling():
    assert ParallelStrategy(["a?"], workers=1, max_turns=5, budget_usd=5.0).max_turns == 5


def _scripted(strategy, outcomes):
    """Replace the per-worker call with scripted results, keyed by 1-based index."""
    async def fake(brief, question, index, sink):
        out = outcomes[index - 1]
        if isinstance(out, BaseException):
            raise out
        return out
    strategy._one = fake
    return strategy


@pytest.mark.asyncio
async def test_a_dead_worker_costs_its_question_not_the_run(brief):
    questions = ["Q one?", "Q two?", "Q three?"]
    strategy = _scripted(
        ParallelStrategy(questions, workers=2, max_turns=40, budget_usd=5.0),
        [("memo one " * 60, None, None),
         ("", None, "returned only 0 chars, treating as empty"),
         RuntimeError("transport died")],
    )
    dossier = await strategy.gather(brief, lambda m: None)

    assert "memo one" in dossier.text
    assert len(dossier.failures) == 2
    assert any("transport died" in f for f in dossier.failures)


@pytest.mark.asyncio
async def test_the_lead_is_told_which_questions_nobody_covered(brief):
    """Otherwise it presents partial coverage with full confidence."""
    questions = ["Q one?", "Q two?"]
    strategy = _scripted(
        ParallelStrategy(questions, workers=2, max_turns=40, budget_usd=5.0),
        [("memo " * 200, None, None), RuntimeError("boom")],
    )
    dossier = await strategy.gather(brief, lambda m: None)
    assert "Coverage gaps" in dossier.text
    assert "Q two" in dossier.text


@pytest.mark.asyncio
async def test_total_worker_failure_degrades_to_an_empty_dossier(brief):
    questions = ["a?", "b?", "c?"]
    strategy = _scripted(
        ParallelStrategy(questions, workers=3, max_turns=40, budget_usd=5.0),
        [RuntimeError("a"), RuntimeError("b"), RuntimeError("c")],
    )
    dossier = await strategy.gather(brief, lambda m: None)
    assert dossier.text == "" and len(dossier.failures) == 3
    # An empty dossier means the lead simply gets the brief it always got.
    assert brief.render(dossier=dossier.text) == brief.render()


# --- the summary -------------------------------------------------------------------

def test_the_summary_reports_disk_not_optimism(tmp_path, monkeypatch):
    monkeypatch.setattr("research_agent.briefs.RUNS_DIR", tmp_path)
    b = ResearchBrief(topic="x", run_id="r")
    b.papers_dir.mkdir(parents=True, exist_ok=True)
    rendered = RunSummary(brief=b, results=[], elapsed_s=12.0, budget_usd=5.0).render()
    assert "goal achieved : NO" in rendered
    assert "NOT WRITTEN" in rendered
    assert "did not deliver a complete report" in rendered


def test_the_summary_flags_an_overshoot():
    class R:
        total_cost_usd, num_turns, subtype, stop_reason = 9.0, 3, "success", "end_turn"

    b = ResearchBrief(topic="x", run_id="r")
    assert "OVERSHOT" in RunSummary(brief=b, results=[R()], elapsed_s=1.0,
                                    budget_usd=5.0, cost_usd=9.0).render()


def test_the_summary_counts_returned_memos():
    b = ResearchBrief(topic="x", run_id="r")
    rendered = RunSummary(brief=b, results=[], elapsed_s=1.0, budget_usd=5.0,
                          subresearchers=3, sub_failures=["sub 2: boom"]).render()
    assert "2/3 returned a memo" in rendered and "(1 failed)" in rendered


def test_the_summary_shouts_about_untraced_citations():
    b = ResearchBrief(topic="x", run_id="r")
    audit = CitationAudit(cited=3, read=1, found=1, untraced=[MADE_UP])
    rendered = RunSummary(brief=b, results=[], elapsed_s=1.0, audit=audit).render()
    assert "3 cited -- 1 read, 1 from search, 0 mentioned, 1 UNTRACED" in rendered
    assert f"untraced: {MADE_UP}" in rendered


def test_a_fully_traced_report_does_not_shout():
    b = ResearchBrief(topic="x", run_id="r")
    audit = CitationAudit(cited=2, read=2)
    rendered = RunSummary(brief=b, results=[], elapsed_s=1.0, audit=audit).render()
    assert "0 untraced" in rendered and "UNTRACED" not in rendered


# --- decomposition parsing ---------------------------------------------------------

def test_numbering_and_bullets_are_stripped():
    got = parse_questions(
        "Here are the questions:\n1. What is the effect size?\n"
        "- Where do studies differ?\n• How durable is it?\nok", 4)
    assert got == ["What is the effect size?", "Where do studies differ?",
                   "How durable is it?"]


def test_a_usable_split_is_not_discarded_over_punctuation():
    assert parse_questions("Establish the mechanism of action.\n"
                           "Assess the long-run evidence.", 4) == [
        "Establish the mechanism of action.", "Assess the long-run evidence."]


def test_nothing_usable_yields_nothing():
    assert parse_questions("Sure!\nok\n", 4) == []
