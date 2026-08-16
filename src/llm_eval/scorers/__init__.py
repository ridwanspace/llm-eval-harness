"""Scorer package.

Importing this module registers every built-in scorer as a side effect, which is what
makes ``build_scorer`` able to resolve any ``type:`` string a suite uses.
"""

from __future__ import annotations

from .base import Scorer, ScoringContext, available_scorers, build_scorer, register
from .deterministic import (
    ContainsAllScorer,
    CostBudgetScorer,
    ExactMatchScorer,
    JSONSchemaScorer,
    LatencyBudgetScorer,
    RegexMatchScorer,
)
from .judges import (
    VERDICT_SCHEMA,
    BaseJudgeScorer,
    FaithfulnessScorer,
    RelevanceScorer,
    RubricJudgeScorer,
)

__all__ = [
    "VERDICT_SCHEMA",
    "BaseJudgeScorer",
    "ContainsAllScorer",
    "CostBudgetScorer",
    "ExactMatchScorer",
    "FaithfulnessScorer",
    "JSONSchemaScorer",
    "LatencyBudgetScorer",
    "RegexMatchScorer",
    "RelevanceScorer",
    "RubricJudgeScorer",
    "Scorer",
    "ScoringContext",
    "available_scorers",
    "build_scorer",
    "register",
]
