"""Core package skeleton for interaction-aware code performance optimization."""

__version__ = "0.1.0"

from .sandbox_profiler import EvaluationResult, ProfileResult, evaluate_candidate, log_speedup, profile_candidate
from .patch_merger import CandidatePatch, MergeResult, canonical_tier, is_pending_upstream_patch, merge_patches
from .conservative_filters import (
    FilterResult,
    Filter_1_NoInteraction,
    Filter_2_Random,
    Filter_3_Single10,
    Filter_4_ASTSkip_2Scale,
    Filter_5_ThreeScaleMean,
    Filter_6_Ours_Conservative,
    classify_oracle_interactions,
    evaluate_filter_against_oracle,
    has_coupling_or_pending_risk,
)

__all__ = [
    "EvaluationResult",
    "ProfileResult",
    "evaluate_candidate",
    "log_speedup",
    "profile_candidate",
    "CandidatePatch",
    "MergeResult",
    "canonical_tier",
    "is_pending_upstream_patch",
    "merge_patches",
    "FilterResult",
    "Filter_1_NoInteraction",
    "Filter_2_Random",
    "Filter_3_Single10",
    "Filter_4_ASTSkip_2Scale",
    "Filter_5_ThreeScaleMean",
    "Filter_6_Ours_Conservative",
    "classify_oracle_interactions",
    "evaluate_filter_against_oracle",
    "has_coupling_or_pending_risk",
]
