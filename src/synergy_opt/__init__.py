"""Core package skeleton for interaction-aware code performance optimization."""

__version__ = "0.1.0"

from .sandbox_profiler import EvaluationResult, ProfileResult, evaluate_candidate, log_speedup, profile_candidate

__all__ = [
    "EvaluationResult",
    "ProfileResult",
    "evaluate_candidate",
    "log_speedup",
    "profile_candidate",
]
