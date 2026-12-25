"""Splitting a bare topic into the questions a fan-out can be divided over.

Fanning out needs questions to fan out *over*, and the common case -- a topic typed into
the CLI or the web form -- supplies none. One stateless, tool-less call buys them for a few
cents, and the report needs an explicit question list regardless.

Any failure returns no questions, and the caller falls back to a single-agent run: losing
the speed-up is a far better outcome than losing the run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    TextBlock,
    query,
)

from ..briefs import ResearchBrief
from ..config import DECOMPOSE_BUDGET_USD, DECOMPOSE_TARGET_QUESTIONS, MODEL
from ..messaging import session_cost
from ..profiles import isolated_session
from ..prompts import DECOMPOSE_SYSTEM_PROMPT


@dataclass
class TopicSplit:
    """The questions a topic was split into, and what asking for them cost."""

    questions: list[str] = field(default_factory=list)
    cost_usd: float = 0.0


def parse_questions(text: str, count: int) -> list[str]:
    """Pull a question list out of the model's reply.

    Kept separate from the call so the parsing can be tested without spending anything --
    and it is the part that actually goes wrong.
    """
    candidates: list[str] = []
    for line in text.splitlines():
        # Strip any numbering or bullet the model added despite being asked not to.
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if len(line) > 15 and not line.endswith(":"):
            candidates.append(line)

    # Prefer actual questions when the model produced any, but fall back to whatever it
    # gave rather than discarding a usable decomposition over its punctuation.
    interrogative = [q for q in candidates if q.endswith("?")]
    return (interrogative or candidates)[:count]


async def decompose_topic(
    brief: ResearchBrief, count: int = DECOMPOSE_TARGET_QUESTIONS, *, model: str = MODEL
) -> TopicSplit:
    """Invent the key questions for a brief that arrived without any."""
    prompt = (
        f"Topic: {brief.topic}\n"
        f"Goal: {brief.goal}\n"
        f"Audience: {brief.audience}\n\n"
        f"Give exactly {count} questions that together cover this goal for that audience. "
        "They must not overlap: each one goes to a different researcher who cannot see the "
        "others' work. Order them from most to least central.\n\n"
        "One question per line. No numbering, no bullets, no preamble, no commentary."
    )
    options = ClaudeAgentOptions(
        **isolated_session(),
        system_prompt=DECOMPOSE_SYSTEM_PROMPT,
        model=model,
        tools=[],
        max_turns=1,
        max_budget_usd=DECOMPOSE_BUDGET_USD,
    )

    chunks: list[str] = []
    results: list[ResultMessage] = []
    try:
        async for message in query(prompt=prompt, options=options):
            if isinstance(message, AssistantMessage):
                chunks.extend(b.text for b in message.content if isinstance(b, TextBlock))
            elif isinstance(message, ResultMessage):
                results.append(message)
    except Exception as exc:
        print(f"[parallel] could not split the topic ({type(exc).__name__}: {exc}).")
        return TopicSplit(cost_usd=session_cost(results))

    questions = parse_questions("\n".join(chunks), count)
    if not questions:
        print("[parallel] the topic split returned nothing usable.")
    return TopicSplit(questions, session_cost(results))
