"""Running the agent behind the web page, so the page stays usable and a run can be stopped.

Streamlit reruns its script on every click, and a click used to abort whatever the script
was in the middle of -- including a run. Here the run has a thread and an event loop of its
own, and the page only looks at it.

State lives in this module rather than in a browser session, so every tab sees the same
run and reloading the page does not lose it. **One run at a time**, because the folder the
tools write into is shared by the whole process (see workspace).
"""

from __future__ import annotations

import asyncio
import atexit
import threading
import time
from typing import Any, Callable, Iterable

from .briefs import ResearchBrief
from .config import RUN_META_FILENAME
from .pipeline.runner import RunResult, run_autonomous_research

# Closing a session gives the CLI time to finish writing, which the SDK bounds at ~20s.
EXIT_GRACE_S = 25


class BackgroundRun:
    """One run in its own thread. Create it with ``start()``."""

    def __init__(
        self,
        brief: ResearchBrief,
        describe: Callable[[Any], Iterable[Any]],
        **options: Any,
    ) -> None:
        self.brief = brief
        #: What to show of the run so far: whatever ``describe`` made of each message.
        self.log: list[Any] = []
        self.outcome: RunResult | None = None
        #: Why the run could not even report for itself. Ordinary failures are in run.json.
        self.error: str | None = None
        self.stop_requested = False
        self.started = time.monotonic()
        self._describe = describe
        self._options = options
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task | None = None
        self._thread = threading.Thread(
            target=self._work, name=f"run-{brief.run_id}", daemon=True
        )

    @property
    def run_id(self) -> str:
        return self.brief.run_id

    @property
    def running(self) -> bool:
        return self._thread.is_alive()

    def stop(self) -> None:
        """Ask the run to end. Returns at once; ``running`` turns false when it has."""
        with self._lock:
            # Once only: a second cancellation would interrupt the cleanup of the first
            # and could leave a CLI process behind.
            if self.stop_requested:
                return
            self.stop_requested = True
            if self._loop is not None and self._task is not None:
                try:
                    self._loop.call_soon_threadsafe(self._task.cancel)
                except RuntimeError:  # it finished by itself a moment ago
                    pass

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for the run to end. Returns whether it has."""
        self._thread.join(timeout)
        return not self.running

    def _work(self) -> None:
        try:
            self.outcome = asyncio.run(self._run())
        except asyncio.CancelledError:
            pass  # stopped; run.json says so
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    async def _run(self) -> RunResult:
        with self._lock:
            if self.stop_requested:
                raise asyncio.CancelledError
            self._loop = asyncio.get_running_loop()
            self._task = asyncio.current_task()
        return await run_autonomous_research(
            self.brief,
            on_message=lambda message: self.log.extend(self._describe(message)),
            **self._options,
        )


_start_lock = threading.Lock()
_runs: dict[str, BackgroundRun] = {}


def current() -> BackgroundRun | None:
    """The run in progress in this process, if there is one."""
    return next((run for run in list(_runs.values()) if run.running), None)


def get(run_id: str | None) -> BackgroundRun | None:
    """A run started since the app was, finished or not. Its log lives only here."""
    return _runs.get(run_id) if run_id else None


def start(
    brief: ResearchBrief, describe: Callable[[Any], Iterable[Any]], **options: Any
) -> BackgroundRun:
    """Start researching ``brief``. ``options`` are those of ``run_autonomous_research``.

    Raises ``RuntimeError`` while another run is in progress.
    """
    with _start_lock:
        if current() is not None:
            raise RuntimeError("another run is still in progress")
        run = BackgroundRun(brief, describe, **options)
        _runs[run.run_id] = run
        run._thread.start()
    # The caller redraws its list of runs next, and that is read from disk.
    listed = brief.run_dir / RUN_META_FILENAME
    deadline = time.monotonic() + 2
    while run.running and not listed.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    return run


@atexit.register
def _stop_on_exit() -> None:
    """Closing the app ends its run properly: recorded as stopped, no CLI left behind."""
    run = current()
    if run is not None:
        print("Stopping the run in progress…")
        run.stop()
        run.wait(EXIT_GRACE_S)
