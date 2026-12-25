"""Signing in and out, against a stand-in CLI: a small Python script, never the real one."""

import subprocess
import sys
import time

import pytest

from research_agent import account


@pytest.fixture
def cli(tmp_path, monkeypatch):
    """Replace the CLI with a script; its arguments arrive as sys.argv."""
    def install(body):
        script = tmp_path / "cli.py"
        script.write_text("import sys, time\n" + body, encoding="utf-8")
        real_run, real_popen = subprocess.run, subprocess.Popen

        class Popen(real_popen):
            def __init__(self, command, **kwargs):
                if command[0] == "CLI":
                    command = [sys.executable, "-u", str(script), *command[1:]]
                super().__init__(command, **kwargs)

        monkeypatch.setattr(account, "cli_path", lambda: "CLI")
        monkeypatch.setattr(subprocess, "Popen", Popen)
        assert subprocess.run is real_run
    return install


def settled(login, seconds=10):
    deadline = time.monotonic() + seconds
    while login.state == "waiting" and time.monotonic() < deadline:
        time.sleep(0.02)
    return login.state


def test_a_signed_in_status_is_read(cli):
    cli("""print('{"loggedIn": true, "authMethod": "claude.ai", "subscriptionType": "team",'
      ' "email": "a@b.c"}')""")
    status = account.status()
    assert status.signed_in is True and status.summary == "Team plan" and status.email == "a@b.c"


def test_signed_out_is_an_answer_even_though_the_cli_exits_1(cli):
    cli("""print('{"loggedIn": false, "authMethod": "none"}'); sys.exit(1)""")
    status = account.status()
    assert status.signed_in is False and status.error is None


@pytest.mark.parametrize("body", ["print('not json')", "print('{}')", "print('[]')", ""])
def test_an_unreadable_status_is_unknown_not_signed_out(cli, body):
    cli(body)
    status = account.status()
    assert status.signed_in is None and status.error


def test_a_slow_cli_is_unknown(cli, monkeypatch):
    cli("time.sleep(30)")
    monkeypatch.setattr(account, "COMMAND_TIMEOUT_S", 0.5)
    assert "in time" in account.status().error


def test_a_missing_cli_is_unknown(monkeypatch):
    def missing():
        raise FileNotFoundError("the Claude Code CLI was not found")

    monkeypatch.setattr(account, "cli_path", missing)
    assert "not found" in account.status().error
    assert "not found" in account.logout()


def test_the_agents_own_cli_is_preferred():
    assert "_bundled" in account.cli_path()


@pytest.mark.parametrize("console,flag", [(False, "--claudeai"), (True, "--console")])
def test_a_browser_sign_in_finishes_by_itself(cli, console, flag):
    cli(f"assert sys.argv[1:] == ['auth', 'login', '{flag}']\n"
        "print('visit:\\nhttps://claude.ai/oauth/authorize?x=1'); time.sleep(0.3)")
    login = account.LoginAttempt(console=console)
    assert settled(login) == "signed in"
    assert login.url == "https://claude.ai/oauth/authorize?x=1"


def test_a_pasted_code_is_passed_on(cli):
    cli("sys.exit(0 if input() == 'abc#123' else 1)")
    login = account.LoginAttempt()
    login.submit_code("  \n")
    login.submit_code(" abc#123 \nsecond line")
    assert settled(login) == "signed in"


def test_the_ways_a_sign_in_can_end_badly(cli):
    cli("sys.exit(2)")
    assert settled(account.LoginAttempt()) == "failed"
    cli("time.sleep(30)")
    abandoned, stopped = account.LoginAttempt(timeout_s=0.3), account.LoginAttempt()
    stopped.cancel()
    assert settled(stopped) == "cancelled" and settled(abandoned) == "timed out"
    stopped.submit_code("late")  # must not raise


def test_a_failed_sign_out_says_why(cli):
    cli("print('nope', file=sys.stderr); sys.exit(1)")
    assert account.logout() == "nope"
    cli("assert sys.argv[1:] == ['auth', 'logout']")
    assert account.logout() is None
