"""The web page itself, driven headlessly. The account and the agent are stand-ins."""

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit as st
from claude_agent_sdk import AssistantMessage, TextBlock
from streamlit.testing.v1 import AppTest

import research_agent as agent
from research_agent.account import AccountStatus

APP = str(Path(__file__).resolve().parent.parent / "app.py")
SAID = AssistantMessage(content=[TextBlock(text="Reading a paper")], model="m")
SIGNED_IN = AccountStatus(True, method="claude.ai", plan="team", email="a@b.c")


@pytest.fixture
def page(tmp_path, monkeypatch):
    """Open the page with a given account; ``asked()`` is what the agent was told to do."""
    for name in (agent.PARALLEL_ENV_VAR, agent.PARALLEL_WORKERS_ENV_VAR, agent.MODEL_ENV_VAR,
                 agent.WORKER_MODEL_ENV_VAR):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    monkeypatch.setattr("research_agent.workspace.RUNS_DIR", tmp_path)
    monkeypatch.setattr("research_agent.briefs.RUNS_DIR", tmp_path)
    monkeypatch.setattr(agent.background, "_runs", {})
    runs = []

    async def fake_run(brief, **kwargs):
        runs.append((brief, kwargs))
        with agent.workspace.hold_run(brief.run_dir):
            agent.workspace.write_run_meta(
                brief.run_dir, topic=brief.topic, status="running", created_at="2026-12-24")
            try:
                while open_page.keep_going:
                    kwargs["on_message"](SAID)
                    await asyncio.sleep(0.02)
                ended = "complete"
            except asyncio.CancelledError:
                ended = "stopped"
                raise
            finally:
                agent.workspace.write_run_meta(
                    brief.run_dir, status=ended, cost_usd=0.5, cost_partial=ended == "stopped"
                )
        return SimpleNamespace(achieved=True)

    def asked():
        (run,) = agent.background._runs.values()
        assert run.wait(5) and run.error is None
        (only,) = runs
        return only

    monkeypatch.setattr(agent.background, "run_autonomous_research", fake_run)

    def open_page(status=SIGNED_IN, ip_address=None):
        st.cache_data.clear()
        # The test harness reports a mock address; None is what localhost looks like.
        monkeypatch.setattr(type(st.context), "ip_address", ip_address)
        monkeypatch.setattr(agent.account, "status", lambda: status)
        at = AppTest.from_file(APP, default_timeout=20).run()
        assert not at.exception
        return at

    open_page.asked, open_page.keep_going = asked, False
    yield open_page
    open_page.keep_going = False
    for run in agent.background._runs.values():
        run.wait(5)
    st.cache_data.clear()


def button(at, label):
    return next((b for b in at.button if b.label == label), None)


def widget(at, kind, label):
    return next((w for w in at.get(kind) if w.label == label), None)


def test_every_offered_model_can_be_chosen(page):
    at = page()
    assert widget(at, "selectbox", "Model").options == [m.label for m in agent.MODELS]
    assert not any("fable" in m.id for m in agent.MODELS)


def test_the_choices_reach_the_agent(page):
    at = page()
    assert widget(at, "slider", "How many at once") is None
    widget(at, "selectbox", "Model").select("claude-sonnet-5-6").run()
    at.sidebar.button_group[0].set_value("Multiple agents").run()
    widget(at, "slider", "How many at once").set_value(5).run()
    widget(at, "text_area", "Topic").input("congestion pricing")
    button(at, "Start research").click().run()

    assert not at.exception
    brief, kwargs = page.asked()
    assert brief.topic == "congestion pricing"
    assert (kwargs["model"], kwargs["parallel"], kwargs["workers"]) == (
        "claude-sonnet-5-6", True, 5)


@pytest.mark.parametrize("env,pick,expected", [
    ("", None, "claude-opus-5"),
    ("claude-haiku-5-5", None, "claude-haiku-5-5"),
    ("", "Sonnet 5.6", "claude-sonnet-5-6"),
    # Choosing "same" has to win over .env, not fall back to it.
    ("claude-haiku-5-5", "Same as the main model", "claude-opus-5"),
])
def test_the_sub_researchers_can_have_their_own_model(page, monkeypatch, env, pick, expected):
    monkeypatch.setenv(agent.WORKER_MODEL_ENV_VAR, env)
    at = page()
    label = "Model for the sub-researchers"
    assert widget(at, "selectbox", label) is None, "only matters with several agents"
    at.sidebar.button_group[0].set_value("Multiple agents").run()
    if pick:
        box = widget(at, "selectbox", label)
        box.select_index(box.options.index(pick)).run()
    widget(at, "text_area", "Topic").input("x")
    button(at, "Start research").click().run()
    _, kwargs = page.asked()
    assert (kwargs["model"], kwargs["worker_model"]) == ("claude-opus-5", expected)


def test_a_single_agent_is_the_default(page):
    at = page()
    widget(at, "text_area", "Topic").input("x")
    button(at, "Start research").click().run()
    _, kwargs = page.asked()
    assert (kwargs["model"], kwargs["parallel"], kwargs["workers"]) == (agent.MODEL, False, None)


def test_the_page_starts_from_the_env_settings(page, monkeypatch):
    monkeypatch.setenv(agent.PARALLEL_ENV_VAR, "true")
    monkeypatch.setenv(agent.PARALLEL_WORKERS_ENV_VAR, "2")
    monkeypatch.setenv(agent.MODEL_ENV_VAR, "claude-opus-5-5")
    at = page()
    assert widget(at, "selectbox", "Model").value == "claude-opus-5-5"
    assert widget(at, "slider", "How many at once").value == 2


def test_signed_out_offers_sign_in_and_blocks_starting(page):
    at = page(AccountStatus(False, method="none"))
    assert button(at, "Sign in") and button(at, "Start research").disabled


def test_a_visitor_from_another_machine_cannot_change_the_login(page):
    """The browser would open here, and signing out would hit this machine's Claude Code."""
    assert button(page(ip_address="192.168.1.5"), "Sign out") is None
    signed_out = page(AccountStatus(False, method="none"), ip_address="192.168.1.5")
    assert button(signed_out, "Sign in") is None
    assert button(signed_out, "Start research").disabled


def test_an_unknown_status_warns_but_does_not_block(page):
    at = page(AccountStatus(None, error="Claude Code did not answer in time."))
    assert any("did not answer" in w.value for w in at.warning)
    assert not button(at, "Start research").disabled


def test_signing_in_and_finishing(page, monkeypatch):
    class FakeLogin:
        state, url, codes = "waiting", "https://claude.ai/oauth", []

        def __init__(self, console):
            self.console = console

        def submit_code(self, code):
            self.codes.append(code)

    monkeypatch.setattr(agent.account, "LoginAttempt", FakeLogin)
    at = page(AccountStatus(False, method="none"))
    button(at, "Sign in").click().run()
    assert at.session_state.login.console is False
    widget(at, "text_input", "Code").input("abc#1").run()
    button(at, "Submit code").click().run()
    assert FakeLogin.codes == ["abc#1"]

    monkeypatch.setattr(agent.account, "status", lambda: SIGNED_IN)
    at.session_state.login.state = "signed in"
    at.run()
    assert not at.exception and at.session_state.login is None
    assert button(at, "Sign out") and not button(at, "Start research").disabled


def test_signing_out_asks_first(page, monkeypatch):
    calls = []
    monkeypatch.setattr(agent.account, "logout", lambda: calls.append(1))
    at = page()
    button(at, "Sign out").click().run()
    # The harness cannot rerun a dialog on its own, so this stops at the question.
    assert calls == [] and button(at, "Sign out everywhere") and not at.exception


def test_deleting_a_run_asks_first(page, tmp_path):
    agent.workspace.write_run_meta(tmp_path / "old-1", topic="old topic", status="complete")
    at = page()
    button(at, "Delete run").click().run()
    assert not at.exception and button(at, "Delete permanently")
    assert (tmp_path / "old-1").is_dir()


# --- a run in progress --------------------------------------------------------------

def shown(at):
    """Every bit of text on the page."""
    return " ".join(str(e.value) for kind in ("markdown", "caption", "info", "subheader", "toast")
                    for e in at.get(kind))


@pytest.fixture
def running(page, tmp_path):
    """The page just after starting a run that goes on until told otherwise."""
    agent.workspace.write_run_meta(
        tmp_path / "old-1", topic="old topic", status="complete", report_filename="report.md")
    (tmp_path / "old-1" / "report.md").write_text("old findings", encoding="utf-8")
    page.keep_going = True
    at = page()
    widget(at, "text_area", "Topic").input("new topic")
    button(at, "Start research").click().run()
    assert not at.exception
    while not agent.background.current().log:
        time.sleep(0.01)
    return at


def test_a_run_goes_on_while_the_page_is_used(running):
    at, run = running, agent.background.current()
    assert "new topic" in shown(at) and button(at, "Stop")

    button(at, "report.md").click().run()
    assert "old findings" in shown(at) and run.running
    button(at, "View").click().run()
    assert "Reading a paper" in shown(at) and button(at, "Stop") and not at.exception


def test_nothing_that_would_break_a_run_can_be_clicked(running):
    assert button(running, "Start research").disabled
    assert button(running, "Sign out").disabled
    # The new run is listed first.
    assert [b.disabled for b in running.button if b.label == "Delete run"] == [True, False]


def test_another_tab_sees_the_run_too(running, page):
    other = page()
    assert "new topic" in shown(other) and button(other, "Start research").disabled
    button(other, "View").click().run()
    assert button(other, "Stop") and not other.exception


def test_stopping_asks_first(running):
    button(running, "Stop").click().run()
    assert button(running, "Stop the run") and not running.exception
    assert not agent.background.current().stop_requested


def test_a_stopped_run_is_shown_as_stopped(running):
    run = agent.background.current()
    run.stop()
    assert run.wait(5)
    running.run()
    text = shown(running)
    assert "Run stopped" in text and "Stopped" in text and button(running, "Stop") is None
    assert widget(running, "metric", "Cost").value == "≥ $0.50"
    assert not button(running, "Start research").disabled and not running.exception


def test_a_finished_run_opens_its_report(running, page):
    page.keep_going = False
    assert agent.background.current().wait(5)
    running.run()
    assert "Report ready" in shown(running) and "Complete" in shown(running)
    assert "Reading a paper" in shown(running), "the log stays available"
    assert not running.exception
