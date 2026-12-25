"""The Claude account this machine runs the agent with: who is signed in, and changing that.

The SDK authenticates through the Claude Code CLI's own login, so these are thin wrappers
over ``claude auth status | login | logout``. The browser and Anthropic's page handle the
credentials: nothing here sees, asks for or stores one.

Two consequences worth knowing before touching this:

- **The login is shared.** Claude Code in the terminal and in VS Code uses the same one, so
  ``logout()`` signs those out too. The UI has to say so before calling it.
- **The browser opens on the machine running this process**, which only makes sense when
  that is also the machine the user is sitting at.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import claude_agent_sdk

#: ``status`` starts a whole CLI process, so it takes a second or two even when healthy.
COMMAND_TIMEOUT_S = 30
#: How long a sign-in may sit unfinished before its process is cleaned up.
LOGIN_TIMEOUT_S = 300

_PLAIN_METHODS = {"claude.ai": "Claude subscription", "none": "not signed in"}


@dataclass(frozen=True)
class AccountStatus:
    """What the CLI says about its login.

    ``signed_in`` is ``None`` when it could not be determined, which is not the same as
    being signed out: an unreadable status should warn, not block the app.
    """

    signed_in: bool | None
    method: str = ""
    plan: str = ""
    email: str = ""
    error: str | None = None

    @property
    def summary(self) -> str:
        """One short line, e.g. ``Team plan``."""
        if self.plan:
            return f"{self.plan.capitalize()} plan"
        return _PLAIN_METHODS.get(self.method, "API billing")


def cli_path() -> str:
    """The CLI the SDK itself runs, so the login shown is the login the agent uses."""
    bundled = Path(claude_agent_sdk.__file__).parent / "_bundled"
    for name in ("claude.exe", "claude"):
        if (bundled / name).is_file():
            return str(bundled / name)
    found = shutil.which("claude")
    if not found:
        raise FileNotFoundError("the Claude Code CLI was not found")
    return found


def _popen_flags() -> dict:
    # Without this, Windows flashes a console window for every call.
    flag = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return {"creationflags": flag} if flag else {}


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [cli_path(), "auth", *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=COMMAND_TIMEOUT_S,
        **_popen_flags(),
    )


def status() -> AccountStatus:
    """Who is signed in. Never raises: a failure to find out is itself a status."""
    try:
        # The exit code is 1 when signed out, so the JSON is the answer, not the code.
        data = json.loads(_run("status", "--json").stdout)
        signed_in = data["loggedIn"]
    except subprocess.TimeoutExpired:
        return AccountStatus(None, error="Claude Code did not answer in time.")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return AccountStatus(None, error=f"Could not read the sign-in status: {exc}")
    return AccountStatus(
        signed_in=bool(signed_in),
        method=data.get("authMethod") or "",
        plan=data.get("subscriptionType") or "",
        email=data.get("email") or "",
    )


def logout() -> str | None:
    """Sign out everywhere this login is used; return an error message or ``None``."""
    try:
        done = _run("logout")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)
    if done.returncode:
        return (done.stderr or done.stdout).strip() or "Signing out failed."
    return None


class LoginAttempt:
    """One ``claude auth login``, running while the user finishes in the browser.

    The command opens the browser and exits by itself once the page reports back. When the
    page cannot reach it, the page shows a code instead, and ``submit_code`` passes that on.
    """

    def __init__(self, *, console: bool = False, timeout_s: float = LOGIN_TIMEOUT_S) -> None:
        self._output: list[str] = []
        self._ended_by: str | None = None
        self._process = subprocess.Popen(
            [cli_path(), "auth", "login", "--console" if console else "--claudeai"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            **_popen_flags(),
        )
        # Drained on a thread: an unread pipe would eventually block the CLI.
        threading.Thread(target=self._drain, daemon=True).start()
        # A timer rather than a check while polling, because closing the tab stops the
        # polling and would otherwise leave the process behind.
        self._timer = threading.Timer(timeout_s, self._stop, args=("timed out",))
        self._timer.daemon = True
        self._timer.start()

    def _drain(self) -> None:
        for line in self._process.stdout:
            self._output.append(line)

    def _stop(self, reason: str) -> None:
        if self._process.poll() is None:
            self._ended_by = reason
            self._process.kill()

    @property
    def state(self) -> str:
        """``waiting``, ``signed in``, ``cancelled``, ``timed out`` or ``failed``."""
        code = self._process.poll()
        if code is None:
            return "waiting"
        self._timer.cancel()
        if self._ended_by:
            return self._ended_by
        return "signed in" if code == 0 else "failed"

    @property
    def url(self) -> str | None:
        """The sign-in page, for when the browser did not open by itself."""
        match = re.search(r"https://\S+", "".join(self._output))
        return match.group(0) if match else None

    def submit_code(self, code: str) -> None:
        """Hand over the code the sign-in page showed. Only its first line is used."""
        lines = code.strip().splitlines()
        if not lines or self._process.poll() is not None:
            return
        try:
            self._process.stdin.write(lines[0].strip() + "\n")
            self._process.stdin.flush()
        except OSError:
            pass  # it exited in the meantime; `state` says how

    def cancel(self) -> None:
        self._stop("cancelled")
