"""Stages 1-3: the earlier, simpler agents.

Kept deliberately as baselines to compare the autonomous agent against -- each one
isolates a single capability, and being able to run them side by side is what makes it
obvious what statefulness and tools actually buy. They are not reachable from the CLI, but
they still work:

    asyncio.run(ask(HEALTH_RESEARCH_QUERIES[0]))
    asyncio.run(run_conversation(CONVERSATIONAL_RESEARCH_TURNS))
    asyncio.run(run_research(RESEARCH_TASK))

With no run of their own they write into the flat papers/ and reports/ pools rather than a
run folder -- see LegacyWorkspace.
"""

from claude_agent_sdk import ClaudeSDKClient, query

from .messaging import print_message
from .profiles import CONVERSATIONALIST, TOOL_ASSISTED

HEALTH_RESEARCH_QUERIES = [
    "How does our body digest protein, from the moment we swallow it to amino acids "
    "entering the bloodstream?",
    "What physiological mechanisms explain why resistance training increases muscle "
    "protein synthesis?",
    "How does chronic sleep deprivation affect the immune system?",
]

# Stage 2: a single multi-turn research conversation. Each turn deliberately builds on
# the previous answer ("that digestion process", "everything we've just discussed"), so
# the agent must retain context across the whole list for the answers to make sense.
CONVERSATIONAL_RESEARCH_TURNS = [
    "How does our body digest protein, from the moment we swallow it to amino acids "
    "entering the bloodstream?",
    "Given that digestion process, why does eating protein around a resistance-training "
    "session amplify muscle protein synthesis more than the exercise or the protein "
    "alone?",
    "Based on everything we've just discussed, what's a practical, evidence-based "
    "takeaway for meal timing relative to a workout?",
]

# Stage 3: the tool-driven research task main() runs. Edit this to change the topic.
RESEARCH_TASK = (
    "Find the most recent high-quality research on protein timing around resistance "
    "training and its effect on muscle protein synthesis. Download every PDF you find, "
    "then summarise what the evidence collectively says."
)


async def ask(prompt: str) -> None:
    """Stage 1: a one-off stateless question. No memory of any other call."""
    print("=" * 80)
    print(f"QUERY: {prompt}\n")

    async for message in query(prompt=prompt, options=CONVERSATIONALIST.options()):
        print_message(message)


async def run_conversation(turns: list[str]) -> None:
    """Stage 2: one conversational session spanning multiple turns.

    ``ClaudeSDKClient`` keeps a single session alive for the lifetime of the
    ``async with`` block, so every ``client.query()`` call sees the full prior
    history -- unlike ``query()``, which starts a fresh session every time.
    """
    print("#" * 80)
    print("CONVERSATIONAL RESEARCH SESSION (stateful, memory across turns)")
    print("#" * 80)

    async with ClaudeSDKClient(options=CONVERSATIONALIST.options()) as client:
        for turn_number, prompt in enumerate(turns, start=1):
            print("=" * 80)
            print(f"TURN {turn_number}: {prompt}\n")

            await client.query(prompt)
            async for message in client.receive_response():
                print_message(message)


async def run_research(task: str, max_turns: int = 12) -> None:
    """Stage 3: a stateful session with the web_search and download_pdfs tools.

    ``max_turns`` must be well above 1 here -- each tool call plus the model's
    follow-up counts as a turn, so a search -> download -> summarise run needs
    several.
    """
    print("#" * 80)
    print("TOOL-ENABLED RESEARCH SESSION (web search + PDF download)")
    print("#" * 80)
    print("=" * 80)
    print(f"TASK: {task}\n")

    options = TOOL_ASSISTED.options(max_turns=max_turns)
    async with ClaudeSDKClient(options=options) as client:
        await client.query(task)
        async for message in client.receive_response():
            print_message(message)
