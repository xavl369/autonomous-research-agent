"""Where a run's artefacts live, and how the file-writing tools find that place.

The tools do not take a destination argument. Which folder a run writes to is our
decision, not the model's, and an in-process MCP server means the handlers can read this
module's state directly instead of being told.

This used to be a bare module-level ``Path`` global. It is now an object behind a small
interface, which buys three things: the fallback for stages 1-3 becomes a subclass rather
than a conditional inside two helpers, a test can activate a temporary workspace without
touching module internals, and the one-run-at-a-time constraint has somewhere to be
written down rather than being folklore.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any, Iterable, Iterator

from .config import (
    PAPERS_DIR,
    REPORTS_DIR,
    RUN_LOCK_FILENAME,
    RUN_META_FILENAME,
    RUNS_DIR,
)
from .provenance import SourceLedger, Tier

if os.name == "nt":
    import msvcrt

    def _lock(handle: IO[bytes]) -> None:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(handle: IO[bytes]) -> None:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock(handle: IO[bytes]) -> None:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(handle: IO[bytes]) -> None:
        fcntl.flock(handle, fcntl.LOCK_UN)


class Workspace:
    """The destinations one unit of work writes to."""

    @property
    def papers_dir(self) -> Path:
        raise NotImplementedError

    @property
    def reports_dir(self) -> Path:
        raise NotImplementedError

    def record_sources(self, urls: Iterable[str | None], tier: Tier) -> None:
        """Note URLs a tool showed the agent. Only a run keeps them -- see RunWorkspace."""


class LegacyWorkspace(Workspace):
    """The flat pools used by stages 1-3, which have no run folder of their own.

    Files already in papers/ and reports/ predate the per-run scheme; nothing migrates
    them and the web UI does not show them.
    """

    @property
    def papers_dir(self) -> Path:
        return PAPERS_DIR

    @property
    def reports_dir(self) -> Path:
        return REPORTS_DIR


class RunWorkspace(Workspace):
    """One autonomous run's folder: ``runs/<run_id>/`` holding the report and its PDFs."""

    def __init__(self, root: Path) -> None:
        self.root = root
        # Every URL the tools handed the agent during this run, so the report's citations
        # can be traced back to something actually retrieved (see provenance).
        self.sources = SourceLedger()

    @property
    def papers_dir(self) -> Path:
        return self.root / "papers"

    @property
    def reports_dir(self) -> Path:
        return self.root

    def record_sources(self, urls: Iterable[str | None], tier: Tier) -> None:
        self.sources.record(urls, tier)

    def __repr__(self) -> str:  # shows up in test failures and debugging
        return f"RunWorkspace({self.root.name!r})"


# The ambient workspace the tools resolve against. Module state, so **one run at a time
# per process** -- two concurrent runs would write into each other's folders. That is fine
# for a local single-user app (background.start refuses a second run), and it is *not* what stage 6 does: every sub-researcher in a fan-out belongs to the same
# run and shares its folder deliberately. Adding background or parallel *runs* means
# replacing this with a per-task context.
_active: Workspace = LegacyWorkspace()


def active_workspace() -> Workspace:
    """The workspace the file-writing tools should target right now."""
    return _active


@contextmanager
def activate(workspace: Workspace) -> Iterator[Workspace]:
    """Point the file-writing tools at ``workspace`` for the duration of a run."""
    global _active
    previous = _active
    _active = workspace
    try:
        yield workspace
    finally:
        _active = previous


# --- run.json ----------------------------------------------------------------------
# The filesystem is the source of truth for what runs exist. Metadata is written before
# the agent starts and updated when it finishes, so a run that crashes or is killed still
# leaves a labelled folder rather than nothing at all -- and a run made from the CLI shows
# up in the web UI without either knowing about the other.

# The page reads run.json while the run's own thread writes it.
_meta_lock = threading.Lock()


@contextmanager
def hold_run(run_dir: Path) -> Iterator[None]:
    """Mark ``run_dir`` as having a live run, for as long as the block lasts.

    A lock rather than a file that merely exists: the system lets go of it however the
    process ends, so a run that was killed cannot go on looking alive.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / RUN_LOCK_FILENAME
    with open(path, "a+b") as handle:
        for attempt in range(20):
            try:
                _lock(handle)
                break
            except OSError:  # perhaps only is_live() taking a look, which is brief
                if attempt == 19:
                    raise RuntimeError(f"{run_dir.name} is already running") from None
                time.sleep(0.05)
        try:
            yield
        finally:
            _unlock(handle)
    try:
        path.unlink()
    except OSError:  # someone is looking at it; an unlocked file means nothing anyway
        pass


def is_live(run_dir: Path) -> bool:
    """Whether some process, this one or another, is working on this run right now."""
    try:
        with open(run_dir / RUN_LOCK_FILENAME, "r+b") as handle:
            try:
                _lock(handle)
            except OSError:
                return True
            _unlock(handle)
    except OSError:
        pass
    return False


def write_run_meta(run_dir: Path, **fields: Any) -> None:
    """Merge ``fields`` into the run's run.json, creating it if needed."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / RUN_META_FILENAME
    with _meta_lock:
        meta = _read_meta(path)
        meta.update(fields)
        path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_meta(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def load_run_meta(run_dir: Path) -> dict[str, Any]:
    """Read one run's run.json, tolerating a missing or half-written file."""
    with _meta_lock:
        return _read_meta(run_dir / RUN_META_FILENAME)


def _current_meta(run_dir: Path) -> dict[str, Any]:
    """run.json, except that a run nobody is working on any more is not "running"."""
    meta = load_run_meta(run_dir)
    if meta.get("status") == "running" and not is_live(run_dir):
        # Read again: a run records how it ended just before it lets go of the lock.
        meta = load_run_meta(run_dir)
        if meta.get("status") == "running":
            meta["status"] = "interrupted"
    return meta


def list_runs() -> list[dict[str, Any]]:
    """Every run folder, newest first, described well enough for a UI to render it."""
    if not RUNS_DIR.is_dir():
        return []

    runs: list[dict[str, Any]] = []
    for entry in RUNS_DIR.iterdir():
        # A dot-folder is a deletion that did not finish, not a run (see delete_run).
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        meta = _current_meta(entry)
        papers_dir = entry / "papers"
        report = entry / meta.get("report_filename", "report.md")
        runs.append(
            {
                "run_id": entry.name,
                "dir": entry,
                "topic": meta.get("topic") or entry.name,
                "created_at": meta.get("created_at", ""),
                "status": meta.get("status", "unknown"),
                "achieved": bool(meta.get("achieved")),
                "cost_usd": meta.get("cost_usd"),
                "turns": meta.get("turns"),
                "papers": sorted(papers_dir.glob("*.pdf")) if papers_dir.is_dir() else [],
                "report_path": report if report.is_file() else None,
                "meta": meta,
            }
        )

    runs.sort(key=lambda r: (r["created_at"], r["run_id"]), reverse=True)
    return runs


def delete_run(run_id: str) -> None:
    """Permanently remove one run's folder: report, PDFs and records.

    Raises ``ValueError`` when ``run_id`` does not name a run, or names the one in progress,
    and ``OSError`` when a file cannot be removed. The id must be the exact name of a folder
    directly inside ``runs/``, so that no id can point this at anything else.
    """
    folder = next(
        (e for e in RUNS_DIR.iterdir() if e.name == run_id) if RUNS_DIR.is_dir() else iter(()),
        None,
    )
    if folder is None or run_id.startswith(".") or folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"there is no run called {run_id!r}")
    if is_live(folder) or (isinstance(_active, RunWorkspace) and _active.root == folder):
        raise ValueError("this run is still in progress")

    # Rename, then remove. Windows refuses the rename while any file inside is open, which
    # turns a half-deleted run into one that is untouched and can be tried again.
    doomed = folder.with_name(f".deleting-{os.urandom(4).hex()}")
    os.replace(folder, doomed)
    shutil.rmtree(doomed)
