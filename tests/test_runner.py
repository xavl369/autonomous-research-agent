"""A whole run against a scripted client: what it costs, and what each session is told.

Nothing here reaches the API. The fake stands in for ``ClaudeSDKClient`` and replays the
result messages a real session would send, including the detail that matters most --
``total_cost_usd`` is a running total, not the price of one turn.
"""

import json

import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock

from research_agent import config, profiles
from research_agent.briefs import ResearchBrief
from research_agent.messaging import session_cost
from research_agent.pipeline import decompose, runner, strategies
from research_agent.pipeline.decompose import TopicSplit


def result(cost, **kwargs):
    fields = dict(subtype="success", duration_ms=1, duration_api_ms=1, is_error=False,
                  num_turns=3, session_id="s", stop_reason="end_turn", total_cost_usd=cost)
    return ResultMessage(**{**fields, **kwargs})


class FakeClient:
    """Replays one scripted turn per query. ``turns`` is a list of message lists."""

    turns: list = []
    opened: list = []

    def __init__(self, options):
        self.options, self.queue, self.prompts = options, list(type(self).turns), []
        type(self).opened.append(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def query(self, prompt):
        self.prompts.append(prompt)

    async def receive_response(self):
        for message in self.queue.pop(0):
            if callable(message):
                message()
            else:
                yield message


@pytest.fixture
def brief(tmp_path, monkeypatch):
    monkeypatch.setattr("research_agent.briefs.RUNS_DIR", tmp_path)
    for name in (config.PARALLEL_ENV_VAR, config.PARALLEL_WORKERS_ENV_VAR, config.MODEL_ENV_VAR,
                 config.WORKER_MODEL_ENV_VAR):
        monkeypatch.delenv(name, raising=False)
    return ResearchBrief(topic="x", run_id="r")


def scripted(monkeypatch, module, turns):
    fake = type("Fake", (FakeClient,), {"turns": turns, "opened": []})
    monkeypatch.setattr(module, "ClaudeSDKClient", fake)
    return fake


def writes(brief):
    return lambda: brief.report_path.write_text("Findings. " * 300, encoding="utf-8")


def meta(brief):
    return json.loads((brief.run_dir / "run.json").read_text(encoding="utf-8"))


async def run(brief, **kwargs):
    return await runner.run_autonomous_research(brief, on_message=lambda m: None, **kwargs)


# --- cost --------------------------------------------------------------------------

def test_a_session_costs_its_latest_running_total():
    assert session_cost([result(4.05), result(4.77)]) == 4.77
    assert session_cost([result(4.05), result(0.0)]) == 4.05  # a crash can zero the last
    assert session_cost([result(None)]) == 0.0 and session_cost([]) == 0.0


async def test_a_nudged_run_is_not_charged_twice_for_its_first_turn(brief, monkeypatch):
    """The recorded case: turns ending at $4.05 and $4.77 were reported as $8.83."""
    scripted(monkeypatch, runner, [[result(4.05)], [writes(brief), result(4.77)]])
    outcome = await run(brief, max_budget_usd=5.0)
    assert outcome.achieved and outcome.cost_usd == pytest.approx(4.77)
    assert meta(brief)["cost_usd"] == pytest.approx(4.77)


async def test_an_affordable_nudge_is_still_sent(brief, monkeypatch):
    """Summing running totals made the gate give up with budget left: 2+3 looked like 5."""
    fake = scripted(monkeypatch, runner,
                    [[result(2.0)], [result(3.0)], [writes(brief), result(3.5)]])
    outcome = await run(brief, max_budget_usd=5.0)
    assert outcome.achieved and len(fake.opened[0].prompts) == 3


async def test_every_separate_session_is_counted(brief, monkeypatch):
    async def split(brief, *, model):
        return TopicSplit(["Q one?", "Q two?"], cost_usd=0.10)

    monkeypatch.setattr(runner, "decompose_topic", split)
    memo = AssistantMessage(content=[TextBlock(text="memo " * 200)], model="m")
    scripted(monkeypatch, strategies, [[memo, result(1.0)]])
    lead = scripted(monkeypatch, runner, [[writes(brief), result(2.0)]])
    outcome = await run(brief, parallel=True, max_budget_usd=5.0)

    assert outcome.cost_usd == pytest.approx(0.10 + 1.0 + 1.0 + 2.0)
    assert lead.opened[0].options.max_budget_usd == pytest.approx(5.0 - 2.10)


async def test_splitting_a_topic_reports_what_it_cost(brief, monkeypatch):
    seen = {}

    async def fake_query(*, prompt, options):
        seen["options"] = options
        yield AssistantMessage(content=[TextBlock(text="What is the effect size?")], model="m")
        yield result(0.07)

    monkeypatch.setattr(decompose, "query", fake_query)
    split = await decompose.decompose_topic(brief, model="claude-haiku-5-5")
    assert split.questions == ["What is the effect size?"] and split.cost_usd == 0.07
    assert seen["options"].model == "claude-haiku-5-5"
    assert_isolated(seen["options"])


# --- isolation ---------------------------------------------------------------------

def assert_isolated(options):
    assert options.strict_mcp_config is True
    assert options.setting_sources == []
    assert options.env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
    assert options.verbatim_prompts is True


@pytest.mark.parametrize("profile", [profiles.CONVERSATIONALIST, profiles.TOOL_ASSISTED,
                                     profiles.LEAD, profiles.SUBRESEARCHER])
def test_no_session_loads_the_users_own_setup(profile):
    """Otherwise their connected services are exposed to an agent reading the open web."""
    options = profile.options()
    assert_isolated(options)
    assert set(options.mcp_servers or {}) <= {"research"}


# --- choosing the model and the mode -----------------------------------------------

async def test_the_chosen_model_reaches_every_session(brief, monkeypatch):
    brief.key_questions = ["Q one?", "Q two?", "Q three?"]
    memo = AssistantMessage(content=[TextBlock(text="memo " * 200)], model="m")
    workers = scripted(monkeypatch, strategies, [[memo, result(0.1)]])
    lead = scripted(monkeypatch, runner, [[writes(brief), result(0.1)]])
    await run(brief, parallel=True, workers=2, model="claude-sonnet-5-6")

    assert len(workers.opened) == 3
    assert {c.options.model for c in workers.opened + lead.opened} == {"claude-sonnet-5-6"}
    recorded = meta(brief)
    assert (recorded["model"], recorded["parallel"], recorded["workers"]) == (
        "claude-sonnet-5-6", True, 2)


@pytest.mark.parametrize("asked,env,expected", [
    ("claude-sonnet-5-6", "", "claude-sonnet-5-6"),
    (None, "claude-haiku-5-5", "claude-haiku-5-5"),
    ("claude-sonnet-5-6", "claude-haiku-5-5", "claude-sonnet-5-6"),
    (None, "", "claude-opus-5-6"),
    (None, "claude-imaginary-9", "claude-opus-5-6"),
])
async def test_only_the_sub_researchers_use_the_worker_model(
    brief, monkeypatch, asked, env, expected
):
    monkeypatch.setenv(config.WORKER_MODEL_ENV_VAR, env)
    split_on = []

    async def split(brief, *, model):
        split_on.append(model)
        return TopicSplit(["Q one?", "Q two?"], cost_usd=0.10)

    monkeypatch.setattr(runner, "decompose_topic", split)
    memo = AssistantMessage(content=[TextBlock(text="memo " * 200)], model="m")
    workers = scripted(monkeypatch, strategies, [[memo, result(0.1)]])
    lead = scripted(monkeypatch, runner, [[writes(brief), result(0.1)]])
    await run(brief, parallel=True, model="claude-opus-5-6", worker_model=asked)

    assert {c.options.model for c in workers.opened} == {expected}
    assert split_on + [c.options.model for c in lead.opened] == ["claude-opus-5-6"] * 2
    assert (meta(brief)["model"], meta(brief)["worker_model"]) == ("claude-opus-5-6", expected)


async def test_a_single_agent_run_is_recorded_as_one(brief, monkeypatch):
    scripted(monkeypatch, runner, [[writes(brief), result(0.1)]])
    await run(brief, parallel=False)
    assert meta(brief)["parallel"] is False and meta(brief)["model"] == config.MODEL


async def test_an_unknown_model_is_refused_before_anything_is_created(brief):
    with pytest.raises(ValueError, match="unknown model"):
        await run(brief, model="claude-imaginary-9")
    with pytest.raises(ValueError, match="unknown model"):
        await run(brief, worker_model="claude-imaginary-9")
    assert not brief.run_dir.exists()


def test_the_default_model_comes_from_the_environment(brief, monkeypatch):
    assert config.default_model() == config.MODEL
    monkeypatch.setenv(config.MODEL_ENV_VAR, " claude-opus-5-6 ")
    assert config.resolve_model(None) == "claude-opus-5-6"
    monkeypatch.setenv(config.MODEL_ENV_VAR, "banana")
    assert config.resolve_model(None) == config.MODEL


@pytest.mark.parametrize("given,expected", [(None, 3), (0, 1), (4, 4), (99, 6)])
def test_an_explicit_worker_count_is_clamped(brief, given, expected):
    assert config.resolve_workers(given) == expected


# --- being turned away -------------------------------------------------------------

async def test_a_rejected_request_is_explained_and_not_retried(brief, monkeypatch):
    """e.g. a model the plan does not include: re-prompting cannot fix that."""
    turned_away = result(0.0, is_error=True, result="Your plan does not include this model.",
                         api_error_status=403)
    fake = scripted(monkeypatch, runner, [[turned_away]])
    outcome = await run(brief)
    assert "does not include this model" in outcome.error and "403" in outcome.error
    assert len(fake.opened[0].prompts) == 1 and meta(brief)["status"] == "failed"


async def test_a_finished_report_survives_a_rejected_repair(brief, monkeypatch):
    def with_a_made_up_link():
        brief.report_path.write_text(
            "Findings. " * 300 + "[s](https://journal.example/made-up)", encoding="utf-8")

    limit = result(1.0, is_error=True, result="Usage limit reached.")
    scripted(monkeypatch, runner, [[with_a_made_up_link, result(1.0)], [limit]])
    outcome = await run(brief)
    assert outcome.achieved and outcome.error is None


def test_our_own_ceilings_are_not_rejections():
    assert runner.request_failure(
        result(1.0, is_error=True, subtype="error_max_budget_usd")) is None
