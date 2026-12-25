"""Stopping a run, and telling a live one from one that died."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import time

import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock

from research_agent import background, config, workspace
from research_agent.briefs import ResearchBrief
from research_agent.pipeline import runner, strategies
from research_agent.pipeline.decompose import TopicSplit


@pytest.fixture
def brief(tmp_path, monkeypatch):
    monkeypatch.setattr("research_agent.briefs.RUNS_DIR", tmp_path)
    monkeypatch.setattr(workspace, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(background, "_runs", {})
    for name in (config.PARALLEL_ENV_VAR, config.MODEL_ENV_VAR, config.WORKER_MODEL_ENV_VAR):
        monkeypatch.delenv(name, raising=False)
    return ResearchBrief(topic="x", run_id="r")


def result(cost):
    return ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1, is_error=False,
                         num_turns=3, session_id="s", stop_reason="end_turn", total_cost_usd=cost)


class Client:
    """A session that says one thing, then either finishes or hangs until cancelled."""

    hang = True
    closed: list = []

    def __init__(self, options):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        # Real cleanup takes a moment, and must survive being cancelled.
        await asyncio.sleep(0.05)
        type(self).closed.append(self)

    async def query(self, prompt):
        self.prompt = prompt

    async def receive_response(self):
        yield AssistantMessage(content=[TextBlock(text="memo " * 200)], model="m")
        if self.hangs():
            await asyncio.sleep(60)
        yield result(0.25)

    def hangs(self):
        return type(self).hang


def client(monkeypatch, module, **attributes):
    made = type("Made", (Client,), {"closed": [], **attributes})
    monkeypatch.setattr(module, "ClaudeSDKClient", made)
    return made


def meta(brief):
    return json.loads((brief.run_dir / "run.json").read_text(encoding="utf-8"))


def start(brief, **options):
    return background.start(brief, lambda message: [type(message).__name__], **options)


def until(condition):
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def stop(run):
    run.stop()
    run.stop()  # an impatient second click must not interrupt the cleanup
    assert run.wait(5) and run.error is None and run.outcome is None


def status():
    (only,) = workspace.list_runs()
    return only["status"]


# --- stopping, at each point a run can be in ---------------------------------------

def test_stopping_the_lead(brief, monkeypatch):
    made = client(monkeypatch, runner)
    run = start(brief, parallel=False)
    until(lambda: run.log)
    assert status() == "running" and background.current() is run
    stop(run)

    assert status() == "stopped" and background.current() is None
    assert len(made.closed) == 1, "the session was closed properly"
    assert meta(brief)["cost_partial"] is True and meta(brief)["error"] is None
    assert not (brief.run_dir / config.RUN_LOCK_FILENAME).exists()


def test_stopping_while_the_topic_is_split(brief, monkeypatch):
    splitting = []

    async def split(brief, *, model):
        splitting.append(1)
        await asyncio.sleep(60)

    monkeypatch.setattr(runner, "decompose_topic", split)
    run = start(brief, parallel=True)
    until(lambda: splitting)
    assert status() == "running", "the folder is there before anything is spent"
    stop(run)
    assert status() == "stopped" and meta(brief)["topic"] == "x"


def test_stopping_the_sub_researchers_keeps_what_the_finished_ones_cost(brief, monkeypatch):
    async def split(brief, *, model):
        return TopicSplit(["Q one?", "Q two?", "Q three?"], cost_usd=0.10)

    monkeypatch.setattr(runner, "decompose_topic", split)
    # Each prompt names its own question first, then the ones to leave to the others.
    made = client(monkeypatch, strategies, hangs=lambda self: "Q one?" not in
                  self.prompt.split("## Being handled")[0])
    lead = client(monkeypatch, runner)
    run = start(brief, parallel=True, workers=3)
    until(lambda: len(made.closed) == 1 and len(run.log) >= 1)
    stop(run)

    assert len(made.closed) == 3 and lead.closed == []
    assert status() == "stopped"
    assert meta(brief)["cost_usd"] == pytest.approx(0.35)


def test_stopping_before_it_got_going(brief, monkeypatch):
    client(monkeypatch, runner)
    run = background.BackgroundRun(brief, lambda message: [], parallel=False)
    run.stop()
    run._thread.start()
    assert run.wait(5) and run.error is None and not brief.run_dir.exists()


def test_a_stop_that_surfaces_as_another_error_is_still_a_stop(brief, monkeypatch):
    async def breaks_on_exit(self, *exc):
        raise RuntimeError("pipe closed")

    client(monkeypatch, runner, __aexit__=breaks_on_exit)
    run = start(brief, parallel=False)
    until(lambda: run.log)
    stop(run)
    assert status() == "stopped" and meta(brief)["error"] is None


# --- one at a time -----------------------------------------------------------------

def test_a_second_run_is_refused_until_the_first_ends(brief, monkeypatch):
    client(monkeypatch, runner)
    first = start(brief, parallel=False)
    second = ResearchBrief(topic="y", run_id="s")
    with pytest.raises(RuntimeError, match="in progress"):
        start(second)
    assert not second.run_dir.exists()
    stop(first)
    stop(start(second, parallel=False))


def test_a_run_that_ends_by_itself(brief, monkeypatch):
    client(monkeypatch, runner, hang=False)
    run = start(brief, parallel=False, max_nudges=0)
    assert run.wait(5) and run.outcome is not None and not run.outcome.achieved
    assert status() == "incomplete" and meta(brief)["cost_partial"] is False
    assert background.get("r") is run and "ResultMessage" in run.log
    run.stop()  # too late, and harmless
    assert status() == "incomplete"


def test_a_failure_to_start_is_kept(brief):
    run = start(brief, model="claude-imaginary-9")
    assert run.wait(5) and "unknown model" in run.error


# --- live or not -------------------------------------------------------------------

HOLD = """
import os, sys, time, pathlib
from research_agent import workspace
folder = pathlib.Path(sys.argv[1])
with workspace.hold_run(folder):
    workspace.write_run_meta(folder, topic="t", status="running")
    print(os.getpid(), flush=True)
    time.sleep(60)
"""


def test_a_run_whose_process_died_is_not_running(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "RUNS_DIR", tmp_path)
    other = subprocess.Popen(
        [sys.executable, "-c", HOLD, str(tmp_path / "r")], cwd=config.ROOT,
        stdout=subprocess.PIPE, text=True)
    # In a Windows virtual environment python.exe is a launcher, and the run is its child.
    pid = int(other.stdout.readline())
    try:
        assert status() == "running"
        with pytest.raises(ValueError, match="in progress"):
            workspace.delete_run("r")
    finally:
        os.kill(pid, signal.SIGTERM if os.name == "nt" else signal.SIGKILL)
        other.wait()
        other.stdout.close()

    until(lambda: status() != "running")
    assert status() == "interrupted"
    workspace.delete_run("r")
    assert workspace.list_runs() == []


def test_one_folder_cannot_have_two_runs(tmp_path):
    with workspace.hold_run(tmp_path):
        assert workspace.is_live(tmp_path)
        with pytest.raises(RuntimeError, match="already running"):
            with workspace.hold_run(tmp_path):
                pass
        assert workspace.is_live(tmp_path), "the failed attempt must not release it"
    assert not workspace.is_live(tmp_path)


def test_a_run_from_before_locks_existed_is_not_running(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "RUNS_DIR", tmp_path)
    workspace.write_run_meta(tmp_path / "r", topic="t", status="running")
    assert status() == "interrupted"


CTRL_C = """
import asyncio, pathlib, runpy, signal, sys, threading
import research_agent.briefs, research_agent.pipeline.runner as runner

class Client:
    def __init__(self, options): pass
    async def __aenter__(self): return self
    async def __aexit__(self, *exc): print("session closed")
    async def query(self, prompt): pass
    async def receive_response(self):
        threading.Timer(0.3, signal.raise_signal, [signal.SIGINT]).start()
        for _ in range(500):
            await asyncio.sleep(0.02)
        yield

runner.ClaudeSDKClient = Client
research_agent.briefs.RUNS_DIR = pathlib.Path(sys.argv[1])
sys.argv = ["research_agent", "a topic", "--no-parallel"]
runpy.run_module("research_agent", run_name="__main__")
"""


def test_ctrl_c_on_the_command_line_is_a_stop(tmp_path):
    done = subprocess.run([sys.executable, "-c", CTRL_C, str(tmp_path)], cwd=config.ROOT,
                          capture_output=True, text=True, timeout=30, encoding="utf-8")
    assert done.returncode == 130 and "Traceback" not in done.stderr
    assert "session closed" in done.stdout and "cost          : not known" in done.stdout
    (folder,) = tmp_path.iterdir()
    assert workspace.load_run_meta(folder)["status"] == "stopped"
