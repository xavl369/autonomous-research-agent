"""Agent profiles: one object per role the agent can play.

``build_options`` used to be a four-branch if/elif chain, and every new role meant editing
it -- the shape that Open/Closed exists to warn about. A role is now a value: prompt,
permitted tools, and whether it needs the long-horizon settings. Adding one means adding a
profile, and the assembly of ``ClaudeAgentOptions`` is written once.

The settings that stay constant across every profile are the interesting ones:

- ``tools=[]`` disables the built-in Claude Code tools (Bash, Read, Write, ...). It is set
  for *every* profile, deliberately -- the custom tools are granted separately through
  ``mcp_servers``/``allowed_tools``, and the emptiness is what leaves ``save_report`` as
  the agent's only route to writing a file.
- ``model`` is always set rather than left to the CLI default, because the prompts are
  written against ``MODEL``'s behaviour. A run may choose another one from ``MODELS``.
- ``isolated_session()`` cuts the session off from the user's own Claude Code setup.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from claude_agent_sdk import ClaudeAgentOptions

from .config import EFFORT, MAX_BUDGET_USD, MODEL
from .prompts import (
    AUTONOMOUS_SYSTEM_PROMPT,
    SUBRESEARCHER_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    TOOL_SYSTEM_PROMPT,
)
from .tools import RESEARCH_TOOLS, TOOL_NAMES, TOOL_NAMES_SUBRESEARCHER


def isolated_session() -> dict:
    """Options that keep the user's personal Claude Code setup out of a session.

    ``tools=[]`` only disables the *built-in* tools. The CLI also loads whatever the
    signed-in user has connected (mail, chat, documents) into an agent that spends its
    time reading untrusted web pages. They also arrive part-way through a run, which
    rewrites the prompt cache at full price.

    Shared by every session this package opens, so that none of them can be missed.
    """
    return {
        # Only the MCP servers named in these options; none of the user's connectors.
        "strict_mcp_config": True,
        # No settings files, CLAUDE.md, hooks or plugins from the user or the project.
        "setting_sources": [],
        # Auto memory loads regardless of setting_sources, so it needs its own switch.
        "env": {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"},
        # Prompts carry topics and memos built from web text. Without this, an "@path" in
        # one is expanded into that file's contents.
        "verbatim_prompts": True,
    }


@dataclass(frozen=True)
class AgentProfile:
    """One agent configuration, and how it becomes ``ClaudeAgentOptions``."""

    name: str
    system_prompt: str
    allowed_tools: tuple[str, ...] = ()
    long_horizon: bool = False

    def options(
        self,
        *,
        max_turns: int = 1,
        max_budget_usd: float = MAX_BUDGET_USD,
        model: str = MODEL,
    ) -> ClaudeAgentOptions:
        """Build a *fresh* options object. Never share one between sessions."""
        settings: dict = {
            **isolated_session(),
            "system_prompt": self.system_prompt,
            "model": model,
            "tools": [],
            "max_turns": max_turns,
        }
        if self.allowed_tools:
            # SDK MCP tools are addressed as mcp__<server>__<tool>. Renaming the server or
            # a tool means updating TOOL_NAMES too, or the tool is silently not permitted.
            settings["mcp_servers"] = {"research": RESEARCH_TOOLS}
            settings["allowed_tools"] = list(self.allowed_tools)
        if self.long_horizon:
            # Agentic work wants thinking on and effort up; "xhigh" is the documented
            # starting point if you want to spend more. The budget is enforced by the CLI
            # between model requests, so treat it as a brake rather than an exact limit.
            settings["thinking"] = {"type": "adaptive"}
            settings["effort"] = EFFORT
            settings["max_budget_usd"] = max_budget_usd
        return ClaudeAgentOptions(**settings)


#: Stages 1-2. Pure text, single-shot answers, no tools at all.
CONVERSATIONALIST = AgentProfile(
    name="conversationalist",
    system_prompt=SYSTEM_PROMPT,
)

#: Stage 3. The same health-grounded prompt, plus the research tools.
TOOL_ASSISTED = AgentProfile(
    name="tool-assisted",
    system_prompt=SYSTEM_PROMPT + TOOL_SYSTEM_PROMPT,
    allowed_tools=tuple(TOOL_NAMES),
)

#: Stage 4. The autonomous lead: domain-general, and the only role that can deliver.
LEAD = AgentProfile(
    name="lead",
    system_prompt=AUTONOMOUS_SYSTEM_PROMPT,
    allowed_tools=tuple(TOOL_NAMES),
    long_horizon=True,
)

#: Stage 6. One worker of a fanned-out run. Note the missing ``save_report``: exactly one
#: agent writes the deliverable, so N workers finishing at once cannot each overwrite the
#: report with their own partial view of it.
SUBRESEARCHER = AgentProfile(
    name="subresearcher",
    system_prompt=SUBRESEARCHER_SYSTEM_PROMPT,
    allowed_tools=tuple(TOOL_NAMES_SUBRESEARCHER),
    long_horizon=True,
)


def build_options(
    *,
    tools_enabled: bool = False,
    autonomous: bool = False,
    subresearcher: bool = False,
    max_turns: int = 1,
    max_budget_usd: float = MAX_BUDGET_USD,
) -> ClaudeAgentOptions:
    """Select a profile from the old keyword flags and build its options.

    Kept because it is the published entry point -- callers outside this package (and the
    stage 1-3 functions) still ask for options this way. New code should reach for the
    profile it wants directly.
    """
    if not tools_enabled:
        profile = CONVERSATIONALIST
    elif not autonomous:
        profile = TOOL_ASSISTED
    elif subresearcher:
        profile = SUBRESEARCHER
    else:
        profile = LEAD
    return profile.options(max_turns=max_turns, max_budget_usd=max_budget_usd)
