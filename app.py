"""Streamlit front end for the autonomous research agent.

Layout: the sidebar is the run browser -- it mirrors the on-disk folder structure
(``runs/<run_id>/report.md`` plus ``runs/<run_id>/papers/*.pdf``), one expander per
query. The main area shows whatever is selected: a report, a PDF, or the live log of a
run in progress.

Run:
    conda activate claude-agent-sdk
    streamlit run app.py
"""

import asyncio
import os
from pathlib import Path

import streamlit as st
from claude_agent_sdk import (
    AssistantMessage,
    ResultMessage,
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
}


# --- state ------------------------------------------------------------------------

def init_state() -> None:
    """All session state is created here, so there is one place to look for it."""
    defaults = {
        "pending": None,  # a brief waiting to be run, set by the form
        "selected_run": None,  # run_id currently open in the main area
        "selected_pdf": None,  # absolute path of the PDF being viewed
        "logs": {},  # run_id -> list of log lines, kept so the log survives reruns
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


# --- sidebar: new run + the folder tree -------------------------------------------

def render_new_run_form() -> None:
    """A form batches the inputs so nothing reruns until the user actually submits."""
    with st.sidebar.form("new_run", clear_on_submit=False, border=False):
        st.subheader("New research", anchor=False)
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
                "Budget is a brake, not a hard stop -- a run can overshoot it by roughly 2x."
            )
            parallel = st.checkbox(
                "Parallel sub-researchers",
                value=agent.parallel_enabled(),
                help=(
                    "Give each question its own agent, run them all at once, then have a "
                    "lead agent synthesise their memos into the report. Covers more ground "
                    "and finishes sooner, but spends several times as much. Starts wherever "
                    f"{agent.PARALLEL_ENV_VAR} in .env leaves it; ticking it here overrides "
                    "that for this run only."
                ),
            )

        submitted = st.form_submit_button(
            "Start research", icon=":material/play_arrow:", type="primary", width="stretch"
        )

    if submitted:
        if not topic.strip():
            st.sidebar.error("Give it a topic first.", icon=":material/error:")
            return
        st.session_state.pending = {
            "topic": topic.strip(),
            "questions": [q.strip() for q in questions.splitlines() if q.strip()],
            "audience": audience.strip(),
            "min_sources": min_sources,
            "max_turns": max_turns,
            "budget": budget,
            "parallel": parallel,
        }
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


# --- live run ---------------------------------------------------------------------

def make_renderer(log, lines: list[str]):
    """Turn raw SDK messages into readable log entries as the run streams."""

    def render(message) -> None:
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock) and block.text.strip():
                    text = block.text.strip()
                    lines.append(text)
                    log.markdown(text[:1500])
                elif isinstance(block, ToolUseBlock):
                    name = block.name.rsplit("__", 1)[-1]
                    icon, label = TOOL_LABELS.get(name, (":material/build:", name))
                    detail = summarize_tool_call(name, block.input)
                    entry = f"{icon} **{label}** — {detail}" if detail else f"{icon} **{label}**"
                    lines.append(entry)
                    log.markdown(entry)
        elif isinstance(message, UserMessage):
            content = message.content if isinstance(message.content, list) else []
            for block in content:
                if isinstance(block, ToolResultBlock):
                    text = block.content
                    if isinstance(text, list):
                        text = " ".join(
                            part.get("text", "") for part in text if isinstance(part, dict)
                        )
                    first = str(text).strip().splitlines()[0] if str(text).strip() else ""
                    if first:
                        entry = f"↳ {first[:160]}"
                        lines.append(entry)
                        log.caption(entry)

    return render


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


def execute_pending_run(spec: dict) -> None:
    """Run the agent inline, streaming its progress into a status container."""
    brief = agent.ResearchBrief(
        topic=spec["topic"],
        key_questions=spec["questions"],
        min_sources=spec["min_sources"],
    )
    if spec["audience"]:
        brief.audience = spec["audience"]

    st.subheader(spec["topic"], anchor=False)
    st.caption(
        f"Writing to runs/{brief.run_id}/ · {agent.MODEL} · "
        f"{spec['max_turns']} turns · ${spec['budget']:.2f} budget"
        + (" · parallel sub-researchers" if spec.get("parallel") else "")
    )

    lines: list[str] = []
    with st.status("Researching…", expanded=True) as status:
        log = st.container(height=420)
        try:
            outcome = asyncio.run(
                agent.run_autonomous_research(
                    brief,
                    max_turns=spec["max_turns"],
                    max_budget_usd=spec["budget"],
                    on_message=make_renderer(log, lines),
                    # spec.get, not spec[...]: a pending dict from a session that
                    # predates this option should fall back to the .env setting.
                    parallel=spec.get("parallel"),
                )
            )
        except Exception as exc:  # surfaced in the UI rather than only in the terminal
            status.update(label=f"Run failed: {exc}", state="error")
            st.error(f"{type(exc).__name__}: {exc}", icon=":material/error:")
            return

        if outcome.achieved:
            status.update(label="Research complete", state="complete")
        else:
            status.update(label="Finished without a report", state="error")

    st.session_state.logs[brief.run_id] = lines
    st.session_state.selected_run = brief.run_id
    st.session_state.selected_pdf = None
    st.toast(
        "Report ready" if outcome.achieved else "Run ended without a report",
        icon=":material/check:" if outcome.achieved else ":material/warning:",
    )
    st.rerun()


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
        st.caption(f"{pretty_date(run['created_at'])} · runs/{run['run_id']}/")

    if meta.get("error"):
        st.error(meta["error"], icon=":material/error:")

    cols = st.columns(5)
    cols[0].metric("Papers", len(run["papers"]))
    cols[1].metric("Turns", meta.get("turns", "—"))
    cost = meta.get("cost_usd")
    cols[2].metric("Cost", f"${cost:.2f}" if isinstance(cost, (int, float)) else "—")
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

    log_lines = st.session_state.logs.get(run["run_id"])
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
                "This run did not produce a report. The run log and papers below may "
                "still be useful.",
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
            for line in log_lines:
                st.markdown(line)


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
render_new_run_form()
render_run_tree()
st.sidebar.caption(f"{agent.MODEL} · effort {agent.EFFORT}")

if not os.environ.get("TAVILY_API_KEY"):
    st.error(
        "TAVILY_API_KEY is not set, so the agent cannot search. Add it to the .env file "
        "next to this app and restart.",
        icon=":material/key_off:",
    )

pending = st.session_state.pending
if pending:
    # Cleared before the run so a crash surfaces once instead of looping forever.
    st.session_state.pending = None
    execute_pending_run(pending)
else:
    runs = {run["run_id"]: run for run in agent.list_runs()}
    current = runs.get(st.session_state.selected_run)
    if current is None:
        render_welcome()
    elif st.session_state.selected_pdf:
        render_pdf_view(current)
    else:
        render_report_view(current)
