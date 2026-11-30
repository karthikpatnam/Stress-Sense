"""Uniform and random sampling baselines for aerial crop monitoring."""

from typing import Any, Dict, List, Optional, Sequence, Set
import numpy as np

from src.adaptive.stress_scorer import RegionStressScore
from src.baselines.base import BaseSelectionResult, BaseSelector, BaselineDecision


class FullUniformSelector(BaseSelector):
    """Selects 100% of candidate valid canopy cells (Baseline 1)."""

    def __init__(self) -> None:
        super().__init__(name="full_uniform")

    def select(
        self,
        scores: Sequence[RegionStressScore],
        budget: int = 16,
        rgb: Optional[np.ndarray] = None,
        nir: Optional[np.ndarray] = None,
        validity_mask: Optional[np.ndarray] = None,
        boundary_mask: Optional[np.ndarray] = None,
        seed: int = 42,
    ) -> BaseSelectionResult:
        """Select all valid regions in the patch."""
        decisions: List[BaselineDecision] = []
        selected_ids: Set[str] = set()

        for s in scores:
            if s.is_valid:
                decisions.append(
                    BaselineDecision(
                        region_id=s.region_id,
                        row=s.row,
                        col=s.col,
                        is_selected=True,
                        selection_score=1.0,
                        is_valid=True,
                        selection_reason="full_uniform_valid",
                    )
                )
                selected_ids.add(s.region_id)
            else:
                decisions.append(
                    BaselineDecision(
                        region_id=s.region_id,
                        row=s.row,
                        col=s.col,
                        is_selected=False,
                        selection_score=0.0,
                        is_valid=False,
                        selection_reason="invalid_excluded",
                    )
                )

        valid_count = len(selected_ids)
        return BaseSelectionResult(
            algorithm_name=self.name,
            total_regions=len(scores),
            valid_regions=valid_count,
            budget=budget,
            selected_count=valid_count,
            selected_region_ids=selected_ids,
            decisions=decisions,
            metadata={"description": "Full uniform scan of all valid canopy cells."},
        )


class RandomEqualBudgetSelector(BaseSelector):
    """Selects B valid regions uniformly at random (Baseline 2)."""

    def __init__(self) -> None:
        super().__init__(name="random_equal_budget")

    def select(
        self,
        scores: Sequence[RegionStressScore],
        budget: int = 6,
        rgb: Optional[np.ndarray] = None,
        nir: Optional[np.ndarray] = None,
        validity_mask: Optional[np.ndarray] = None,
        boundary_mask: Optional[np.ndarray] = None,
        seed: int = 42,
    ) -> BaseSelectionResult:
        """Select exactly min(budget, valid_regions) at random with fixed seed."""
        valid_scores = [s for s in scores if s.is_valid]
        n_valid = len(valid_scores)
        k = min(budget, n_valid)

        rng = np.random.RandomState(seed)
        if n_valid > 0 and k > 0:
            chosen_indices = set(rng.choice(n_valid, size=k, replace=False))
        else:
            chosen_indices = set()

        chosen_ids = {valid_scores[idx].region_id for idx in chosen_indices}

        decisions: List[BaselineDecision] = []
        for s in scores:
            if not s.is_valid:
                decisions.append(
                    BaselineDecision(
                        region_id=s.region_id,
                        row=s.row,
                        col=s.col,
                        is_selected=False,
                        selection_score=0.0,
                        is_valid=False,
                        selection_reason="invalid_excluded",
                    )
                )
            elif s.region_id in chosen_ids:
                decisions.append(
                    BaselineDecision(
                        region_id=s.region_id,
                        row=s.row,
                        col=s.col,
                        is_selected=True,
                        selection_score=1.0,
                        is_valid=True,
                        selection_reason="random_selected",
                    )
                )
            else:
                decisions.append(
                    BaselineDecision(
                        region_id=s.region_id,
                        row=s.row,
                        col=s.col,
                        is_selected=False,
                        selection_score=0.0,
                        is_valid=True,
                        selection_reason="not_selected",
                    )
                )

        return BaseSelectionResult(
            algorithm_name=self.name,
            total_regions=len(scores),
            valid_regions=n_valid,
            budget=budget,
            selected_count=len(chosen_ids),
            selected_region_ids=chosen_ids,
            decisions=decisions,
            metadata={"seed": seed, "requested_budget": budget},
        )
