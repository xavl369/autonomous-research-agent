# Research agent

An autonomous research agent built on the [Claude Agent SDK](https://docs.claude.com/en/api/agent-sdk/overview). Give it a topic in any field — science, history, law, economics, policy — and it works the topic end to end on its own: searching the web, reading primary sources, archiving the PDFs it relied on, and writing a cited markdown report.

It does not ask you anything once it starts. Everything it needs arrives in a single opening brief, and "finished" is defined as a file on disk that the code checks for — not as the agent's own claim to have finished.

![A finished report in the web interface, with its sources, cost and citation check](docs/images/report.png)

- **It finishes on its own.** Code checks that the report exists and sends the agent back to work if it doesn't. See [Why it actually finishes](#why-it-actually-finishes).
- **Its citations are traced.** Every link in a report is compared with what the agent actually retrieved, and links that match nothing are flagged. See [Citations](#citations-are-checked-against-what-was-retrieved).
- **One agent or several.** A single agent works through the brief, or each question gets its own agent and a lead writes up the results. See [Parallel sub-researchers](#parallel-sub-researchers).

```
python -m research_agent "how noise-cancelling headphones work" \
    --question "What is the signal-processing principle?" \
    --question "What are its physical limits?"
```

```
runs/how-noise-cancelling-headphones-work-20260820-232909/
├── report.md          # cited, ~3,700 words
├── run.json           # the brief, the cost, the outcome
├── sources.json       # every URL the agent retrieved, and how closely
└── papers/            # 10 archived PDFs
```

## Requirements

- **Python 3.11**
- A **Claude account**. The SDK bundles the Claude Code CLI and uses its login, so there is no `ANTHROPIC_API_KEY` to set. Sign in from the web interface, or with `claude auth login`.
- A **Tavily API key** for web search. [1,000 free credits/month](https://app.tavily.com).

```
git clone https://github.com/xavl369/autonomous-research-agent.git
cd autonomous-research-agent
conda create -n claude-agent-sdk python=3.11
conda activate claude-agent-sdk
pip install -r requirements.txt
cp .env.example .env        # then paste your Tavily key into it
```

Any Python 3.11 virtual environment works in place of conda.

Without the Tavily key the search tools return an explanatory error and the rest of the agent still runs — it just has nothing to research with.

## Running it

**Command line:**

```
python -m research_agent                          # runs the worked EXAMPLE_BRIEF
python -m research_agent "the 1848 revolutions"   # any field
python -m research_agent "topic" --question "..." --question "..." --min-sources 12
```

| Flag | Default | What it does |
| --- | --- | --- |
| `--goal` | derived from the topic | What the research must establish |
| `--question` | none | A question the report must answer. Repeatable |
| `--audience` | technically literate non-specialist | Who the report is written for |
| `--recency` | last five years, older where standard | How to weigh recent against older sources |
| `--min-sources` | 8 | Minimum distinct sources |
| `--max-turns` | 40 | Turn ceiling |
| `--budget` | 5.00 | Spend cap in USD — see the caveat below |
| `--parallel` / `--no-parallel` | from `.env` | Fan out across sub-researchers |
| `--workers` | from `.env` | How many sub-researchers run at once (1–6) |
| `--model` | from `.env` | Model for the run |
| `--worker-model` | from `.env` | Model for the sub-researchers of a parallel run |

It exits `0` when the report was written, `1` when it wasn't and `130` when it was stopped, so runs can be scripted.

**Tests** (offline; they need no keys and spend nothing):

```
pip install pytest pytest-asyncio
python -m pytest
```

**Web interface:**

```
streamlit run app.py
```

![The start screen: account, model, agent mode and topic in the sidebar](docs/images/start.png)

A single page: a sidebar form for starting a run, and a browser for every run on disk — each report and each archived PDF, rendered in place. It reads the `runs/` folder directly, so runs started from the command line show up there too.

A run goes on in the background for the few minutes it takes: read other reports, reload the page or open a second tab meanwhile. **Stop** ends it early and keeps whatever it had saved. On the command line, Ctrl+C does the same.

The sidebar also has:

- **Account** — who the agent runs as, with sign in and sign out. The login is Claude Code's own, so signing out here signs out VS Code and the terminal too. Shown only when the page is opened on the machine running the app. Anthropic does not allow products offered to other people to use claude.ai login without approval; serve anyone but yourself with an API key.
- **Runs** — every run on disk. **Delete run**, inside each one, removes its folder permanently after asking. A run cut off by a crash shows as **Interrupted**.
- **Model** — Opus 5 (default), Opus 5.6, Opus 5.5, Sonnet 5.6 or Haiku 5.5.
- **Agents** — single or multiple, how many at once, and which model the sub-researchers use.

## Configuration

`.env` at the project root, loaded when the package is imported. A real exported environment variable takes precedence, so you can shadow any of these per shell.

| Variable | Default | Purpose |
| --- | --- | --- |
| `TAVILY_API_KEY` | — | Required for the search and extract tools |
| `RESEARCH_PARALLEL` | `false` | Turn on parallel sub-researchers |
| `RESEARCH_PARALLEL_WORKERS` | `3` | How many run at once (1–6) |
| `RESEARCH_MODEL` | `claude-opus-5` | Model used when none is picked |
| `RESEARCH_WORKER_MODEL` | same as the run | Model for the sub-researchers |

`.env` is gitignored because it holds a real key. `.env.example` documents the shape.

## Parallel sub-researchers

Off by default. When enabled, each question in the brief gets its own agent, all running at once, each returning a cited memo; a lead agent then synthesises the memos into the report.

The point is **context** as much as speed. The lead never sees the pages a sub-researcher read — only the memo it hands back — so a run covers considerably more ground than a single context window holds. A worker that fails costs its question, not the run: the gap is reported to the lead, which researches it directly.

Enable it in `.env`, per run with `--parallel`, or with the **Agents** switch in the web UI.

**It costs several times as much**, because every question gets an agent of its own. Budget accordingly. Putting the sub-researchers on a cheaper model (`--worker-model claude-sonnet-5-6`, or in the web UI) lowers that, while the main model still splits the topic and writes the report.

## Cost, and what the numbers mean

`--budget` is a **brake, not a hard stop.** The CLI checks spend *between* model requests, so one expensive request can carry a run past the cap. Watch for `OVERSHOT` in the run summary. In parallel mode that applies *per worker*.

Costs are the SDK's own estimate at API list prices. On a Claude subscription, runs use your plan's allowance instead.

A typical single-agent run is $2–4 and a few minutes. Every run prints a summary — goal achieved yes/no, report size, PDFs archived, turns, cost against cap, and why it stopped.

**Trust the summary, not the agent's closing message.** An agent that stopped early will happily describe itself as finished; the summary reflects what is actually on disk.

## How it works

The agent was built in stages, and every stage is still present and callable — the earlier ones are kept deliberately as baselines to compare against:

| Stage | Entry point | What it demonstrates |
| --- | --- | --- |
| 1 | `ask()` | Stateless one-off queries via `query()` |
| 2 | `run_conversation()` | Multi-turn memory via one `ClaudeSDKClient` session |
| 3 | `run_research()` | Custom tools on an in-process SDK MCP server |
| 4 | `run_autonomous_research()` | The autonomous agent — **this is what the CLI runs** |
| 5 | `app.py` | Per-run folders and the Streamlit UI |
| 6 | `--parallel` | Fan-out across sub-researchers, off by default |

Four custom tools, all on one in-process MCP server. The built-in Claude Code tools (Bash, Read, Write) are disabled, so `save_report` is the agent's only way to write anything at all:

- **`web_search`** — Tavily, with results ranked by a credibility heuristic (journals, preprint servers, `.edu`/`.gov`) and PDF links surfaced separately
- **`web_extract`** — pulls a source's full text, so arguments rest on documents rather than search snippets
- **`download_pdfs`** — archives sources, validating magic bytes because paywalls return HTML with a `200`. It connects only to public internet addresses, checked again on every redirect, so a malicious page cannot point it at your local network
- **`save_report`** — the only delivery channel; filenames are treated as untrusted input

### Why it actually finishes

"Keep working until the goal is achieved" is not a mechanism — a prompt cannot make it true. Three pieces do the work:

1. **The whole task is specified up front.** A `ResearchBrief` packs goal, questions, audience, source bar, structure, output path and the definition of done into one opening prompt. Long-horizon runs drift when the goal is assembled across several interactive turns.
2. **The output path is chosen by code, not the model.** So "is it done?" is a file check — objective, needing no second model to judge it.
3. **A completion gate.** After each turn the code checks for the report and, if it is missing, re-prompts in the same session. This catches the characteristic autonomous failure: ending a turn on "next I'll write the report".

### Citations are checked against what was retrieved

Every URL the tools show the agent is recorded. Once the report exists, each link in it is traced back to that record — matched on DOI, PMC, PubMed and arXiv ids as well as the address, so the same paper under two hosts still counts. Links that trace to nothing get one repair prompt; any that remain are flagged as `UNTRACED` in the run summary and as a warning under the web UI's **Citations** metric. The check is advisory: it never fails a run, because a real URL the model remembered can still be untraced.

## Repository layout

```
research_agent/
├── config.py         tunable constants and the env switches over them
├── prompts.py        every system prompt
├── briefs.py         ResearchBrief — the whole task, specified up front
├── workspace.py      where artefacts land, and the run.json bookkeeping
├── provenance.py     tracing the report's citations back to what was retrieved
├── messaging.py      how messages reach a watcher (sinks)
├── account.py        signing in and out of the Claude account
├── background.py     running the agent behind the web page, and stopping it
├── profiles.py       one profile per role the agent can play
├── legacy.py         stages 1–3, kept as baselines
├── cli.py            argument parsing
├── tools/            the four custom tools and the MCP server
└── pipeline/         running a brief: strategies, gate, summary, runner
app.py                the Streamlit interface
docs/images/          screenshots for this README
tests/                the pytest suite
.env.example          configuration template
.streamlit/           theme
runs/                 output, one folder per run (gitignored)
```

Modules are organised so that changing one thing means opening one file: prompts live only in `prompts.py`, spend limits only in `config.py`, and the definition of "done" only in `pipeline/gate.py`. `research_agent/__init__.py` is the public surface — importing `research_agent` gives you the API whatever moves underneath.

The code is heavily commented, and the comments carry the reasoning rather than restating the code — why `tools=[]` stays empty, why the extract character budget is not optional, why there is deliberately no "double-check your work" instruction in the system prompt. Read the comment before changing the line under it; several of them look arbitrary and are not.

## Known limits

- **One run at a time per process.** The active run folder is module state, so the web UI refuses to start a second run. Don't allow several at once without replacing it with a per-task context.
- **No linter configured.** There is a pytest suite (`python -m pytest`), but it covers offline logic only — nothing that spends money runs automatically.
- The legacy flat `papers/` and `reports/` directories are still used by stages 1–3, which have no run folder of their own. The web UI does not show them.

## License

[MIT](LICENSE)
