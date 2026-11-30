"""Baseline selection algorithms for StressSense benchmarking and IEEE paper comparison."""

from src.baselines.base import BaseSelectionResult, BaseSelector, BaselineDecision
from src.baselines.cnn_baseline import EdgeCNN, EdgeCnnSelector, extract_patch_cells
from src.baselines.heuristic_baselines import (
    NdviThresholdSelector,
    SingleThresholdRsdiSelector,
    UnconstrainedScoreSortSelector,
)
from src.baselines.uniform_baselines import FullUniformSelector, RandomEqualBudgetSelector

__all__ = [
    "BaseSelector",
    "BaseSelectionResult",
    "BaselineDecision",
    "FullUniformSelector",
    "RandomEqualBudgetSelector",
    "NdviThresholdSelector",
    "SingleThresholdRsdiSelector",
    "UnconstrainedScoreSortSelector",
    "EdgeCNN",
    "EdgeCnnSelector",
    "extract_patch_cells",
]

