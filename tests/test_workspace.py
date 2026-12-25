"""Deleting runs. The one operation here that cannot be undone, so mostly what it refuses."""

import os
import shutil

import pytest

from research_agent import workspace


@pytest.fixture
def runs(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    for name in ("keep-1", "old-1"):
        workspace.write_run_meta(root / name, topic=name)
        (root / name / "papers").mkdir()
        (root / name / "papers" / "a.pdf").write_bytes(b"%PDF")
    (tmp_path / "outside").mkdir()
    (root / "loose.txt").write_text("x")
    monkeypatch.setattr(workspace, "RUNS_DIR", root)
    return root


def names():
    return {r["run_id"] for r in workspace.list_runs()}


def test_only_the_named_run_is_deleted(runs):
    workspace.delete_run("old-1")
    assert names() == {"keep-1"}
    assert sorted(p.name for p in runs.iterdir()) == ["keep-1", "loose.txt"]


@pytest.mark.parametrize("run_id", [
    "", ".", "..", "../outside", "..\\outside", "old-1/papers", "old-1/../keep-1",
    "loose.txt", "missing", "old-1/", ".deleting-1234",
])
def test_nothing_but_an_exact_run_name_is_accepted(runs, run_id):
    (runs / ".deleting-1234").mkdir()
    with pytest.raises(ValueError):
        workspace.delete_run(run_id)
    with pytest.raises(ValueError):
        workspace.delete_run(str(runs / "old-1"))
    assert names() == {"keep-1", "old-1"} and (runs.parent / "outside").is_dir()


def test_the_run_in_progress_is_refused(runs):
    with workspace.activate(workspace.RunWorkspace(runs / "old-1")):
        with pytest.raises(ValueError, match="in progress"):
            workspace.delete_run("old-1")
    assert "old-1" in names()


@pytest.mark.skipif(os.name != "nt", reason="only Windows locks open files")
def test_an_open_file_leaves_the_run_whole(runs):
    with open(runs / "old-1" / "papers" / "a.pdf", "rb"):
        with pytest.raises(OSError):
            workspace.delete_run("old-1")
    assert (runs / "old-1" / "papers" / "a.pdf").is_file() and "old-1" in names()


def test_an_unfinished_deletion_is_not_listed_as_a_run(runs, monkeypatch):
    def stuck(path):
        raise PermissionError("in use")

    monkeypatch.setattr(shutil, "rmtree", stuck)
    with pytest.raises(OSError):
        workspace.delete_run("old-1")
    assert names() == {"keep-1"}


def test_no_runs_folder_at_all(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "RUNS_DIR", tmp_path / "none")
    with pytest.raises(ValueError):
        workspace.delete_run("x")
