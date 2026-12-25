"""Streamlit front end for the autonomous research agent.

Layout: the sidebar is the run browser -- it mirrors the on-disk folder structure
(``runs/<run_id>/report.md`` plus ``runs/<run_id>/papers/*.pdf``), one expander per
query. The main area shows whatever is selected: a report, a PDF, or the live log of a
run in progress.

Run:
    conda activate claude-agent-sdk
    streamlit run app.py
"""

import os
import time
from pathlib import Path
from urllib.parse import urlsplit

import streamlit as st
from claude_agent_sdk import (
    AssistantMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

import research_agent as agent

st.set_page_config(
    page_title="Research agent",
    page_icon=":material/science:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Every tool call the agent can make, mapped to how it should read in the live log.
TOOL_LABELS = {
    "web_search": (":material/search:", "Searching"),
    "web_extract": (":material/article:", "Reading sources"),
    "download_pdfs": (":material/download:", "Downloading PDFs"),
    "save_report": (":material/description:", "Writing the report"),
}

STATUS_BADGES = {
    "complete": ("Complete", ":material/check_circle:", "green"),
    "incomplete": ("Incomplete", ":material/warning:", "orange"),
    "failed": ("Failed", ":material/error:", "red"),
    "running": ("Running", ":material/pending:", "blue"),
    "stopped": ("Stopped", ":material/stop_circle:", "orange"),
    "interrupted": ("Interrupted", ":material/power_off:", "red"),
}


SINGLE, MULTIPLE = "Single agent", "Multiple agents"
SAME_MODEL = "Same as the main model"


# --- state ------------------------------------------------------------------------

def init_state() -> None:
    """All session state is created here, so there is one place to look for it."""
    defaults = {
        "watching": None,  # run_id this page is following, until it reports how it ended
        "selected_run": None,  # run_id currently open in the main area
        "selected_pdf": None,  # absolute path of the PDF being viewed
        "login": None,  # the LoginAttempt in progress, if any
        "login_note": None,  # how the last attempt ended, when it did not end well
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


init_state()


def open_report(run_id: str) -> None:
    st.session_state.selected_run = run_id
    st.session_state.selected_pdf = None


def open_pdf(run_id: str, path: Path) -> None:
    st.session_state.selected_run = run_id
    st.session_state.selected_pdf = str(path)


def human_size(path: Path) -> str:
    try:
        kb = path.stat().st_size / 1024
    except OSError:
        return "?"
    return f"{kb / 1024:.1f} MB" if kb >= 1024 else f"{kb:.0f} KB"


def pretty_date(raw: str) -> str:
    """run.json stores ISO timestamps; show something a person can scan."""
    if not raw:
        return "unknown date"
    return raw.replace("T", " ")[:16]


def models_used(meta: dict) -> str:
    """The run's model, and the sub-researchers' too when theirs was different."""
    main, worker = meta.get("model"), meta.get("worker_model")
    if worker and worker != main:
        return f"{agent.model_label(main)} + {agent.model_label(worker)}"
    return agent.model_label(main)


# --- sidebar: the Claude account ---------------------------------------------------

@st.cache_data(ttl=60, show_spinner=False)
def account_status() -> agent.account.AccountStatus:
    """Cached because asking starts a CLI process, and every click reruns this script."""
    return agent.account.status()


def opened_on_this_computer() -> bool:
    """Whether the browser and the app share a machine.

    Signing in opens a browser wherever the *app* runs, and signing out affects that
    machine's Claude Code, so neither belongs in front of someone visiting over a network.
    This decides what is shown; it is not an access control.
    """
    host = urlsplit(f"//{st.context.headers.get('Host') or 'localhost'}").hostname
    return st.context.ip_address is None and host in ("localhost", "127.0.0.1", "::1")


def start_login(console: bool = False) -> None:
    st.session_state.login_note = None
    try:
        st.session_state.login = agent.account.LoginAttempt(console=console)
    except OSError as exc:
        st.session_state.login_note = f"Could not start signing in: {exc}"


@st.fragment(run_every=2)
def render_login_progress() -> None:
    """Polls the sign-in on its own, so the rest of the page does not rerun meanwhile."""
    login = st.session_state.login
    if login is None:
        return
    state = login.state
    if state != "waiting":
        st.session_state.login = None
        if state in ("failed", "timed out"):
            st.session_state.login_note = f"Sign-in {state}. Try again."
        account_status.clear()
        st.rerun()

    st.caption("Finish signing in on the page that opened in your browser.")
    if login.url:
        st.link_button("Open the sign-in page", login.url, width="stretch")
    code = st.text_input(
        "Code", placeholder="Only if the page shows you one", key="login_code"
    )
    with st.container(horizontal=True):
        if st.button("Submit code", disabled=not code):
            login.submit_code(code)
        if st.button("Cancel"):
            login.cancel()


@st.dialog("Sign out of Claude?")
def confirm_sign_out() -> None:
    st.write(
        "This computer has one Claude Code login. Signing out here also signs out "
        "Claude Code in VS Code and the terminal."
    )
    if st.button("Sign out everywhere", type="primary"):
        error = agent.account.logout()
        account_status.clear()
        if error:
            st.error(error, icon=":material/error:")
        else:
            st.rerun()


def render_account() -> bool:
    """Show who the agent runs as. Returns whether starting a run makes sense."""
    status = account_status()
    if not opened_on_this_computer():
        return status.signed_in is not False

    with st.sidebar.container(border=True):
        if st.session_state.login is not None:
            render_login_progress()
        elif status.signed_in:
            st.markdown(f":material/account_circle: **{status.summary}**")
            if status.email:
                st.caption(status.email)
            if st.button(
                "Sign out",
                icon=":material/logout:",
                type="tertiary",
                disabled=agent.background.current() is not None,
                help="Not while a run is going: it uses this login.",
            ):
                confirm_sign_out()
        elif status.signed_in is None:
            st.warning(status.error, icon=":material/warning:")
            st.button("Check again", on_click=account_status.clear)
        else:
            st.markdown("**Not signed in to Claude**")
            if st.session_state.login_note:
                st.caption(st.session_state.login_note)
            st.button(
                "Sign in", icon=":material/login:", width="stretch", on_click=start_login
            )
            st.button(
                "Use API billing instead",
                type="tertiary",
                on_click=start_login,
                kwargs={"console": True},
            )
    return status.signed_in is not False


# --- sidebar: new run + the folder tree -------------------------------------------

def render_run_settings() -> dict:
    """Model and agent mode. Outside the form, because one choice reveals another."""
    notes = {m.id: m.note for m in agent.MODELS}
    ids = list(notes)
    with st.sidebar:
        st.subheader("New research", anchor=False)
        model = st.selectbox(
            "Model", ids, index=ids.index(agent.default_model()), format_func=agent.model_label
        )
        st.caption(notes[model])
        mode = st.segmented_control(
            "Agents",
            [SINGLE, MULTIPLE],
            default=MULTIPLE if agent.parallel_enabled() else SINGLE,
            required=True,
            width="stretch",
            help=(
                "Multiple gives each question its own agent, then has a lead agent write "
                "the report from their notes. It covers more ground, but uses several "
                "times as much of your allowance."
            ),
        )
        workers = worker_model = None
        if mode == MULTIPLE:
            workers = st.slider(
                "How many at once", 1, agent.MAX_PARALLEL_WORKERS, agent.parallel_workers()
            )
            choices = [SAME_MODEL, *ids]
            worker_model = st.selectbox(
                "Model for the sub-researchers",
                choices,
                index=choices.index(agent.default_worker_model() or SAME_MODEL),
                format_func=agent.model_label,
                help="They do the searching and reading. The main model writes the report.",
            )
            # Spelled out, because leaving it empty would mean "whatever .env says".
            worker_model = model if worker_model == SAME_MODEL else worker_model
    return {
        "model": model,
        "parallel": mode == MULTIPLE,
        "workers": workers,
        "worker_model": worker_model,
    }


def render_new_run_form(settings: dict, signed_in: bool) -> None:
    """A form batches the inputs so nothing reruns until the user actually submits."""
    with st.sidebar.form("new_run", clear_on_submit=False, border=False):
        topic = st.text_area(
            "Topic",
            placeholder="e.g. the economics of congestion pricing in cities",
            height=80,
        )
        with st.expander("Brief details", icon=":material/tune:"):
            st.caption(
                "The agent works from a single up-front brief. The more you specify "
                "here, the less it has to guess."
            )
            questions = st.text_area(
                "Questions it must answer (one per line)",
                placeholder="What does the ex-post evidence show?\nWhere do studies disagree?",
                height=90,
            )
            audience = st.text_input(
                "Audience", placeholder="e.g. a policy analyst, not a specialist"
            )
            min_sources = st.slider("Minimum sources", 4, 25, 8)
            max_turns = st.slider("Turn limit", 5, 60, agent.MAX_TURNS_AUTONOMOUS)
            budget = st.slider(
                "Budget (USD)", 0.5, 15.0, float(agent.MAX_BUDGET_USD), step=0.5
            )
            st.caption(
                "Budget is a brake, not a hard stop: spend is checked between requests, "
                "so a run can go somewhat past it."
            )

        busy = agent.background.current() is not None
        reason = None if signed_in else "Sign in to Claude first."
        if busy:
            reason = "One run at a time. Wait for this one, or stop it."
        submitted = st.form_submit_button(
            "Start research",
            icon=":material/play_arrow:",
            type="primary",
            width="stretch",
            disabled=busy or not signed_in,
            help=reason,
        )

    if submitted:
        if not topic.strip():
            st.sidebar.error("Give it a topic first.", icon=":material/error:")
            return
        brief = agent.ResearchBrief(
            topic=topic.strip(),
            key_questions=[q.strip() for q in questions.splitlines() if q.strip()],
            min_sources=min_sources,
        )
        if audience.strip():
            brief.audience = audience.strip()
        try:
            agent.background.start(
                brief, log_entries, max_turns=max_turns, max_budget_usd=budget, **settings
            )
        except RuntimeError:  # another tab got there first
            st.sidebar.error("Another run is still in progress.", icon=":material/error:")
            return
        open_report(brief.run_id)
        st.rerun()


@st.dialog("Delete this run?")
def confirm_delete(run: dict) -> None:
    files = [f for f in run["dir"].rglob("*") if f.is_file()]
    megabytes = sum(f.stat().st_size for f in files) / 1024 / 1024
    contents = "the report and " if run["report_path"] else ""
    st.markdown(f"**{run['topic']}**")
    st.write(
        f"This permanently deletes {contents}{len(run['papers'])} PDF(s), "
        f"{megabytes:.1f} MB in all. It cannot be undone."
    )
    if st.button("Delete permanently", type="primary", icon=":material/delete:"):
        try:
            agent.delete_run(run["run_id"])
        except (OSError, ValueError) as exc:
            st.error(
                f"Could not delete it: {exc}. If one of its files is open in another "
                "program, close it and try again.",
                icon=":material/error:",
            )
            return
        if st.session_state.selected_run == run["run_id"]:
            st.session_state.selected_run = None
            st.session_state.selected_pdf = None
        st.rerun()


def render_run_tree() -> None:
    """The left panel: one expander per query folder, listing what is inside it."""
    st.sidebar.subheader("Runs", anchor=False)
    runs = agent.list_runs()

    if not runs:
        st.sidebar.caption("No runs yet. Start one above.")
        return

    for run in runs:
        selected = run["run_id"] == st.session_state.selected_run
        label, icon, color = STATUS_BADGES.get(
            run["status"], ("Unknown", ":material/help:", "gray")
        )
        with st.sidebar.expander(
            run["topic"][:60], expanded=selected, icon=":material/folder:"
        ):
            st.badge(label, icon=icon, color=color)
            st.caption(f"{pretty_date(run['created_at'])} · {run['run_id']}")

            if run["report_path"]:
                st.button(
                    "report.md",
                    key=f"rep_{run['run_id']}",
                    icon=":material/description:",
                    width="stretch",
                    on_click=open_report,
                    args=(run["run_id"],),
                )
            else:
                st.caption("no report written")

            papers = run["papers"]
            st.caption(f"papers/ ({len(papers)})")
            for paper in papers:
                st.button(
                    paper.name[:34],
                    key=f"pdf_{run['run_id']}_{paper.name}",
                    icon=":material/picture_as_pdf:",
                    width="stretch",
                    help=paper.name,
                    on_click=open_pdf,
                    args=(run["run_id"], paper),
                )
            if st.button(
                "Delete run",
                key=f"del_{run['run_id']}",
                icon=":material/delete:",
                type="tertiary",
                disabled=run["status"] == "running",
            ):
                confirm_delete(run)


# --- live run ---------------------------------------------------------------------

def log_entries(message) -> list[tuple[str, str]]:
    """What one SDK message adds to the log, as (kind, text) pairs.

    Called from the run's own thread, so it only builds text and never touches the page.
    """
    entries: list[tuple[str, str]] = []
    if isinstance(message, AssistantMessage):
        for block in message.content:
            if isinstance(block, TextBlock) and block.text.strip():
                entries.append(("text", block.text.strip()[:1500]))
            elif isinstance(block, ToolUseBlock):
                name = block.name.rsplit("__", 1)[-1]
                icon, label = TOOL_LABELS.get(name, (":material/build:", name))
                detail = summarize_tool_call(name, block.input)
                entries.append(
                    ("text", f"{icon} **{label}** — {detail}" if detail else f"{icon} **{label}**")
                )
    elif isinstance(message, UserMessage):
        content = message.content if isinstance(message.content, list) else []
        for block in content:
            if isinstance(block, ToolResultBlock):
                text = block.content
                if isinstance(text, list):
                    text = " ".join(
                        part.get("text", "") for part in text if isinstance(part, dict)
                    )
                lines = str(text or "").strip().splitlines()
                if lines:
                    entries.append(("detail", f"↳ {lines[0][:160]}"))
    return entries


def render_log(entries: list[tuple[str, str]]) -> None:
    for kind, text in entries:
        if kind == "detail":
            st.caption(text)
        else:
            st.markdown(text)


def summarize_tool_call(name: str, payload) -> str:
    """One short line describing what the agent just asked a tool to do."""
    if not isinstance(payload, dict):
        return ""
    if name == "web_search":
        return f"“{payload.get('query', '')}”"
    if name == "web_extract":
        return f"{len(payload.get('urls') or [])} source(s)"
    if name == "download_pdfs":
        return f"{len(payload.get('urls') or [])} file(s)"
    if name == "save_report":
        return f"{len(payload.get('content') or '')} characters"
    return ""


def elapsed_label(run) -> str:
    seconds = int(time.monotonic() - run.started)
    return f"{seconds // 60}:{seconds % 60:02d}"


@st.fragment(run_every=2)
def render_running_panel() -> None:
    """Which run is going, on every page. Also what notices that it has ended."""
    run = agent.background.get(st.session_state.watching)
    if run is None or not run.running:
        st.rerun()
    with st.container(border=True):
        doing = "Stopping" if run.stop_requested else "Researching"
        st.markdown(f":material/pending: **{doing}** · {elapsed_label(run)}")
        st.caption(run.brief.topic[:80])
        # Not on_click: from a fragment, that would redraw this panel and nothing else.
        if st.button("View", icon=":material/visibility:", width="stretch"):
            open_report(run.run_id)
            st.rerun()


def follow_runs() -> None:
    """Keep up with the run in progress, whichever tab started it, and say how it ended."""
    run = agent.background.current()
    watched = agent.background.get(st.session_state.watching)
    if watched is not None and watched is not run:
        if watched.error:
            st.toast(f"The run failed: {watched.error}", icon=":material/error:")
        elif watched.outcome is None:
            st.toast("Run stopped", icon=":material/stop_circle:")
        elif watched.outcome.achieved:
            st.toast("Report ready", icon=":material/check:")
        else:
            st.toast("Run ended without a report", icon=":material/warning:")
    st.session_state.watching = run.run_id if run else None
    if run:
        with st.sidebar:
            render_running_panel()


@st.dialog("Stop this run?")
def confirm_stop(run) -> None:
    st.write(
        "The run ends without finishing its report. Papers and any draft already saved "
        "are kept, and what it has spent so far is not refunded. It can't be resumed."
    )
    if st.button("Stop the run", type="primary", icon=":material/stop_circle:"):
        run.stop()
        st.rerun()


# Enough to see what it is doing; the whole log is there once the run ends.
LIVE_LOG_ENTRIES = 80


@st.fragment(run_every=2)
def render_live_log(run) -> None:
    entries = list(run.log)
    if len(entries) > LIVE_LOG_ENTRIES:
        st.caption(f"Showing the last {LIVE_LOG_ENTRIES} of {len(entries)} entries.")
    with st.container(height=480, autoscroll=True):
        if not entries:
            st.caption("Starting…")
        render_log(entries[-LIVE_LOG_ENTRIES:])


def render_live_run(run) -> None:
    meta = agent.load_run_meta(run.brief.run_dir)
    st.subheader(run.brief.topic, anchor=False)
    with st.container(horizontal=True, vertical_alignment="center"):
        label, icon, color = STATUS_BADGES["running"]
        st.badge(label, icon=icon, color=color)
        details = [models_used(meta)] if meta else []
        if meta.get("parallel") is not None:
            details.append(MULTIPLE if meta["parallel"] else SINGLE)
        if meta.get("budget_usd"):
            details.append(f"${meta['budget_usd']:.2f} budget")
        st.caption(" · ".join([*details, f"runs/{run.run_id}/"]))
    if run.stop_requested:
        st.info("Stopping. This can take up to 20 seconds.", icon=":material/stop_circle:")
    elif st.button("Stop", icon=":material/stop_circle:"):
        confirm_stop(run)
    st.caption("You can use the rest of the app meanwhile. The run keeps going.")
    render_live_log(run)


# --- main area views --------------------------------------------------------------

def render_pdf_view(run: dict) -> None:
    path = Path(st.session_state.selected_pdf)
    if not path.is_file():
        st.warning("That file is no longer on disk.", icon=":material/warning:")
        st.session_state.selected_pdf = None
        return

    with st.container(horizontal=True, vertical_alignment="center"):
        st.button(
            "Back to report",
            icon=":material/arrow_back:",
            on_click=open_report,
            args=(run["run_id"],),
        )
        st.download_button(
            "Download",
            data=path.read_bytes(),
            file_name=path.name,
            mime="application/pdf",
            icon=":material/download:",
        )
    st.caption(f"{path.name} · {human_size(path)}")
    st.pdf(str(path), height=780)


def render_report_view(run: dict) -> None:
    meta = run["meta"]
    st.subheader(run["topic"], anchor=False)

    label, icon, color = STATUS_BADGES.get(run["status"], ("Unknown", ":material/help:", "gray"))
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(label, icon=icon, color=color)
        details = [pretty_date(run["created_at"]), models_used(meta)]
        # Runs made before the mode was recorded have no "parallel" entry.
        if meta.get("parallel") is not None:
            details.append(MULTIPLE if meta["parallel"] else SINGLE)
        st.caption(" · ".join([*details, f"runs/{run['run_id']}/"]))

    if meta.get("error"):
        st.error(meta["error"], icon=":material/error:")
    if run["status"] == "running":
        st.info("This run is going in another window or terminal.", icon=":material/pending:")
    elif run["status"] == "interrupted":
        st.warning(
            "The app closed or crashed during this run. What it had saved is below.",
            icon=":material/power_off:",
        )

    cols = st.columns(5)
    cols[0].metric("Papers", len(run["papers"]))
    cols[1].metric("Turns", meta.get("turns", "—"))
    cost = meta.get("cost_usd")
    partial = meta.get("cost_partial")
    if not isinstance(cost, (int, float)) or (partial and not cost):
        shown = "—"
    else:
        shown = f"≥ ${cost:.2f}" if partial else f"${cost:.2f}"
    cols[2].metric(
        "Cost",
        shown,
        help="The run was stopped, and what it was doing at that moment never reported "
        "its cost. The real figure is higher."
        if partial
        else None,
    )
    elapsed = meta.get("elapsed_s")
    cols[3].metric(
        "Elapsed", f"{elapsed / 60:.1f} min" if isinstance(elapsed, (int, float)) else "—"
    )
    # Runs made before citation provenance existed have no "citations" block.
    citations = meta.get("citations") or {}
    cited = citations.get("cited")
    untraced_count = citations.get("untraced", 0)
    cols[4].metric(
        "Citations",
        f"{cited - untraced_count}/{cited}" if isinstance(cited, int) else "—",
        help="Cited sources that trace back to a search result or page the agent "
        "retrieved during the run.",
    )

    untraced = citations.get("untraced_urls") or []
    if untraced:
        st.warning(
            f"{untraced_count} cited source(s) never appeared in any search result or page "
            "the agent read. Check them before relying on the claims they support.",
            icon=":material/link_off:",
        )
        with st.expander("Untraced citations"):
            for url in untraced:
                st.markdown(f"- {url}")
            if untraced_count > len(untraced):
                st.caption(f"…and {untraced_count - len(untraced)} more not listed here.")

    background = agent.background.get(run["run_id"])
    log_lines = background.log if background else None
    tab_names = ["Report", f"Papers ({len(run['papers'])})", "Brief"]
    if log_lines:
        tab_names.append("Run log")
    tabs = st.tabs(tab_names)

    with tabs[0]:
        if run["report_path"]:
            text = run["report_path"].read_text(encoding="utf-8")
            st.download_button(
                "Download report",
                data=text,
                file_name=f"{run['run_id']}.md",
                mime="text/markdown",
                icon=":material/download:",
            )
            st.markdown(text)
        else:
            st.warning(
                "There is no report for this run. Any papers it saved are in the "
                "Papers tab.",
                icon=":material/warning:",
            )

    with tabs[1]:
        if not run["papers"]:
            st.caption("No PDFs were archived for this run.")
        for paper in run["papers"]:
            with st.container(border=True, horizontal=True, vertical_alignment="center"):
                st.markdown(f":material/picture_as_pdf: {paper.name}")
                st.caption(human_size(paper))
                st.button(
                    "View",
                    key=f"view_{run['run_id']}_{paper.name}",
                    icon=":material/visibility:",
                    on_click=open_pdf,
                    args=(run["run_id"], paper),
                )

    with tabs[2]:
        st.caption("What the agent was told, in a single opening turn.")
        if meta.get("goal"):
            st.markdown(f"**Goal** — {meta['goal']}")
        if meta.get("key_questions"):
            st.markdown("**Questions**")
            for question in meta["key_questions"]:
                st.markdown(f"- {question}")
        if meta.get("audience"):
            st.markdown(f"**Audience** — {meta['audience']}")
        st.caption(
            f"model {meta.get('model', '?')} · effort {meta.get('effort', '?')} · "
            f"turn limit {meta.get('max_turns', '?')} · budget ${meta.get('budget_usd', '?')}"
        )

    if log_lines:
        with tabs[3]:
            render_log(log_lines)


def render_welcome() -> None:
    st.subheader("Autonomous research agent", anchor=False)
    st.markdown(
        "Give it a topic in any field. It plans its own searches, reads the sources it "
        "finds, archives the PDFs and writes a cited report — without asking you "
        "anything along the way."
    )
    st.caption(
        "Each query gets its own folder under runs/, holding that query's report and "
        "papers. Pick one from the left, or start a new run."
    )


# --- page -------------------------------------------------------------------------

st.sidebar.title("Research agent")
signed_in = render_account()
follow_runs()
render_new_run_form(render_run_settings(), signed_in)
render_run_tree()

if not os.environ.get("TAVILY_API_KEY"):
    st.error(
        "TAVILY_API_KEY is not set, so the agent cannot search. Add it to the .env file "
        "next to this app and restart.",
        icon=":material/key_off:",
    )

live = agent.background.current()
runs = {run["run_id"]: run for run in agent.list_runs()}
selected = runs.get(st.session_state.selected_run)
if live and live.run_id == st.session_state.selected_run and not st.session_state.selected_pdf:
    render_live_run(live)
elif selected is None:
    render_welcome()
elif st.session_state.selected_pdf:
    render_pdf_view(selected)
else:
    render_report_view(selected)
