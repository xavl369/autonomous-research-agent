"""How a run's messages reach whoever is watching.

Every stage streams SDK messages somewhere: the CLI prints them, the web UI renders them
into a status block, a test throws them away. Rather than have the run functions call
``print`` and take a callback to opt out of it, they depend on a ``MessageSink`` -- a
plain callable taking one message.

That inversion is what lets the sub-researcher labelling be a *decorator* over whatever
sink the run already has (``SubresearcherSink``), instead of a special case threaded
through the fan-out code.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Protocol

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeSDKClient,
    ResultMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from .config import MODEL


class MessageSink(Protocol):
    """Anything that can be handed one SDK message at a time."""

    def __call__(self, message: Any) -> None: ...


def summarize_tool_input(payload: Any, limit: int = 300) -> str:
    """Keep the tool-call log readable when an argument is a whole report."""
    if isinstance(payload, dict):
        parts = []
        for key, value in payload.items():
            text = str(value)
            if len(text) > limit:
                text = f"<{len(text)} chars>"
            parts.append(f"{key}={text}")
        return "{" + ", ".join(parts) + "}"
    return str(payload)[:limit]


def print_message(message: Any) -> None:
    """Render one SDK message to stdout. The default sink, and what the CLI uses."""
    if isinstance(message, AssistantMessage):
        for block in message.content:
            if isinstance(block, TextBlock):
                print(block.text)
            elif isinstance(block, ToolUseBlock):
                print(f"\n[tool] {block.name} {summarize_tool_input(block.input)}")
    elif isinstance(message, UserMessage):
        # Tool results come back as a synthetic user message.
        for block in message.content if isinstance(message.content, list) else []:
            if isinstance(block, ToolResultBlock):
                text = block.content
                if isinstance(text, list):
                    text = "\n".join(
                        part.get("text", "") for part in text if isinstance(part, dict)
                    )
                marker = "tool error" if block.is_error else "tool result"
                print(f"[{marker}] {str(text).strip()[:600]}\n")
    elif isinstance(message, ResultMessage):
        if message.is_error:
            print(f"\n[error] subtype={message.subtype} {message.result}")
        else:
            print(
                f"\n--- cost=${message.total_cost_usd:.4f} turns={message.num_turns} "
                f"stop={message.stop_reason} session={message.session_id} ---"
            )


def say(sink: MessageSink, text: str) -> None:
    """Push a line of our own narration through a sink.

    Wrapping it as an ``AssistantMessage`` rather than printing directly is what keeps the
    sink interface to exactly one method: the CLI prints it and the web UI renders it as
    markdown, with neither needing a second entry point for our commentary.
    """
    sink(AssistantMessage(content=[TextBlock(text=text)], model=MODEL))


class SubresearcherSink:
    """Labels one sub-researcher's activity, and keeps its prose for the lead.

    A decorator over the run's own sink. Concurrent workers interleave into a single log,
    so every line has to say who produced it -- but a sink takes a message and nothing
    else, and both the CLI and the web UI depend on that, so the label is folded into the
    text rather than passed alongside.

    Only tool calls and the final tally are forwarded. A worker's prose *is* its memo,
    which the lead reads in full and which would be unreadable interleaved N ways here, so
    it is collected in ``chunks`` instead.
    """

    def __init__(self, label: str, inner: MessageSink) -> None:
        self.label = label
        self.inner = inner
        self.chunks: list[str] = []

    @property
    def memo(self) -> str:
        return "\n\n".join(c.strip() for c in self.chunks if c.strip()).strip()

    def __call__(self, message: Any) -> None:
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    if block.text.strip():
                        self.chunks.append(block.text)
                elif isinstance(block, ToolUseBlock):
                    name = block.name.rsplit("__", 1)[-1]
                    say(
                        self.inner,
                        f"`[{self.label}]` {name} "
                        f"{summarize_tool_input(block.input, limit=110)}",
                    )
        elif isinstance(message, ResultMessage):
            if message.is_error:
                say(self.inner, f"`[{self.label}]` ended with an error: {message.subtype}")
            else:
                say(
                    self.inner,
                    f"`[{self.label}]` finished — ${message.total_cost_usd or 0.0:.2f}, "
                    f"{message.num_turns} turns",
                )


async def drain(client: ClaudeSDKClient, sink: MessageSink) -> ResultMessage | None:
    """Feed every message of one turn to ``sink``; return that turn's ResultMessage."""
    final: ResultMessage | None = None
    async for message in client.receive_response():
        sink(message)
        if isinstance(message, ResultMessage):
            final = message
    return final


def session_cost(results: Iterable[ResultMessage]) -> float:
    """What one client session has spent, given the results of its turns so far.

    ``total_cost_usd`` is a *running total* for the session, so the latest figure already
    includes every earlier turn and adding them up counts the first turns twice. A crashed
    session can end on a zeroed result, hence the latest non-zero one. Costs of separate
    sessions do add up.
    """
    return next((r.total_cost_usd for r in reversed(list(results)) if r.total_cost_usd), 0.0)


def resolve_sink(on_message: Callable[[Any], None] | None) -> MessageSink:
    """A caller's sink, or stdout if they did not supply one."""
    return on_message or print_message
