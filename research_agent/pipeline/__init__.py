"""Running a brief: what varies (strategies) and what does not (gate, summary, runner)."""

from .gate import CompletionGate
from .runner import RunResult, choose_strategy, run_autonomous_research
from .strategies import Dossier, ParallelStrategy, ResearchStrategy, SoloStrategy
from .summary import RunSummary

__all__ = [
    "CompletionGate",
    "Dossier",
    "ParallelStrategy",
    "ResearchStrategy",
    "RunResult",
    "RunSummary",
    "SoloStrategy",
    "choose_strategy",
    "run_autonomous_research",
]
