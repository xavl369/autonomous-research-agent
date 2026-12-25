"""The web page itself, driven headlessly. The account and the agent are stand-ins."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import research_agent as agent
from research_agent.account import AccountStatus

APP = str(Path(__file__).resolve().parent.parent / "app.py")
SIGNED_IN = AccountStatus(True, method="claude.ai", plan="team", email="a@b.c")


@pytest.fixture
def page(tmp_path, monkeypatch):
    """Open the page with a given account; ``runs`` collects what the agent was asked."""
    for name in (agent.PARALLEL_ENV_VAR, agent.PARALLEL_WORKERS_ENV_VAR, agent.MODEL_ENV_VAR,
                 agent.WORKER_MODEL_ENV_VAR):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    monkeypatch.setattr("research_agent.workspace.RUNS_DIR", tmp_path)
    runs = []

    async def fake_run(brief, **kwargs):
        runs.append((brief, kwargs))
        return SimpleNamespace(achieved=True)

    monkeypatch.setattr(agent, "run_autonomous_research", fake_run)

    def open_page(status=SIGNED_IN, ip_address=None):
        st.cache_data.clear()
        # The test harness reports a mock address; None is what localhost looks like.
        monkeypatch.setattr(type(st.context), "ip_address", ip_address)
        monkeypatch.setattr(agent.account, "status", lambda: status)
        at = AppTest.from_file(APP, default_timeout=20).run()
        assert not at.exception
        return at

    open_page.runs = runs
    yield open_page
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
    (brief, kwargs), = page.runs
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
    (_, kwargs), = page.runs
    assert (kwargs["model"], kwargs["worker_model"]) == ("claude-opus-5", expected)


def test_a_single_agent_is_the_default(page):
    at = page()
    widget(at, "text_area", "Topic").input("x")
    button(at, "Start research").click().run()
    (_, kwargs), = page.runs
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
